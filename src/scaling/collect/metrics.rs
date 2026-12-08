use std::collections::{BTreeMap, HashMap};

use crate::protocols::prometheus_text::split_series_value;

use super::{EngineTelemetry, IntervalStatus, NativeHistogram, TokenDeltas};

/// Integer counters are often exported as decimal floats. Avoid rounding large
/// counts through f64 when their integer text still encodes the exact value.
fn count(value: &str) -> Result<u64, ()> {
    if let Ok(n) = value.parse::<u64>() {
        return Ok(n);
    }
    let n: f64 = value.parse().map_err(|_| ())?;
    if (0.0..=9_007_199_254_740_991.0).contains(&n) && n.fract() == 0.0 {
        Ok(n as u64)
    } else {
        Err(())
    }
}

fn put<T>(slot: &mut Option<T>, value: T) -> Result<(), ()> {
    if slot.replace(value).is_some() {
        Err(())
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
struct Counters {
    prompt: Option<u64>,
    cached: Option<u64>,
    compute: Option<u64>,
    local_cache: Option<u64>,
    external: Option<u64>,
    unknown_source: bool,
    generation: Option<u64>,
    finished: BTreeMap<String, u64>,
    hits: Option<u64>,
    queries: Option<u64>,
}

fn diff(now: Option<u64>, before: Option<u64>) -> Result<Option<u64>, ()> {
    match (now, before) {
        (Some(a), Some(b)) => Ok(Some(a.checked_sub(b).ok_or(())?)),
        _ => Ok(None),
    }
}

fn consistent(a: Option<u64>, b: Option<u64>) -> Result<Option<u64>, ()> {
    match (a, b) {
        (Some(x), Some(y)) if x != y => Err(()),
        _ => Ok(a.or(b)),
    }
}

impl Counters {
    fn deltas(&self, before: &Self) -> Result<TokenDeltas, ()> {
        let compute = diff(self.compute, before.compute)?;
        let local = diff(self.local_cache, before.local_cache)?;
        let external = diff(self.external, before.external)?;
        let mut cached_by_source = None;
        let mut total_by_source = None;
        if !self.unknown_source && !before.unknown_source {
            if let (Some(l), Some(e)) = (local, external) {
                let cached = l.checked_add(e).ok_or(())?;
                cached_by_source = Some(cached);
                if let Some(c) = compute {
                    total_by_source = Some(cached.checked_add(c).ok_or(())?);
                }
            }
        }
        let cached = consistent(diff(self.cached, before.cached)?, cached_by_source)?;
        let total = consistent(diff(self.prompt, before.prompt)?, total_by_source)?;
        if cached.zip(total).is_some_and(|(c, t)| c > t)
            || external
                .zip(cached.or(total))
                .is_some_and(|(e, bound)| e > bound)
        {
            return Err(());
        }

        let local_compute = consistent(compute, total.zip(cached).map(|(t, c)| t - c))?;
        if local_compute.zip(total).is_some_and(|(c, t)| c > t) {
            return Err(());
        }
        let hits = diff(self.hits, before.hits)?;
        let queries = diff(self.queries, before.queries)?;
        if hits.zip(queries).is_some_and(|(h, q)| h > q) {
            return Err(());
        }

        // A growing finish-reason series must never mask a reset in a sibling.
        let mut finished = 0_u64;
        for (reason, value) in &self.finished {
            if let Some(prev) = before.finished.get(reason) {
                finished = finished
                    .checked_add(value.checked_sub(*prev).ok_or(())?)
                    .ok_or(())?;
            }
        }
        let complete = !self.finished.is_empty() && self.finished.keys().eq(before.finished.keys());
        Ok(TokenDeltas {
            prompt_total_delta: total,
            prompt_cached_delta: cached,
            prompt_local_compute_delta: local_compute,
            prefix_hits_delta: hits,
            prefix_queries_delta: queries,
            generation_delta: diff(self.generation, before.generation)?,
            finished_requests_delta: complete.then_some(finished),
        })
    }
}

#[derive(Clone, Debug, Default)]
struct Buckets(Vec<(f64, u64)>);

impl Buckets {
    fn insert(&mut self, labels: &HashMap<&str, String>, value: &str) -> Result<(), ()> {
        let limit: f64 = labels.get("le").ok_or(())?.parse().map_err(|_| ())?;
        if limit.is_nan() || limit < 0.0 {
            return Err(());
        }
        self.0.push((limit, count(value)?));
        Ok(())
    }

    fn validate(&mut self) -> Result<(), ()> {
        self.0.sort_by(|a, b| a.0.total_cmp(&b.0));
        if self
            .0
            .windows(2)
            .any(|w| w[0].0 >= w[1].0 || w[0].1 > w[1].1)
            || self.0.last().is_some_and(|point| point.0 != f64::INFINITY)
        {
            return Err(());
        }
        Ok(())
    }

    fn delta(&self, previous: &Self) -> Result<Option<NativeHistogram>, ()> {
        if self.0.is_empty()
            || self.0.len() != previous.0.len()
            || self.0.iter().zip(&previous.0).any(|(a, b)| a.0 != b.0)
        {
            return Ok(None);
        }
        let mut counts = Vec::with_capacity(self.0.len());
        let mut lower = 0;
        for ((_, end), (_, start)) in self.0.iter().zip(&previous.0) {
            let cumulative = end.checked_sub(*start).ok_or(())?;
            counts.push(cumulative.checked_sub(lower).ok_or(())?);
            lower = cumulative;
        }
        Ok(Some(NativeHistogram {
            upper_bounds_seconds: self.0[..self.0.len() - 1].iter().map(|p| p.0).collect(),
            counts,
        }))
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Sample {
    pub running: Option<u64>,
    pub waiting: Option<u64>,
    pub capacity: Option<u64>,
    pub kv_usage: Option<f64>,
    counters: Counters,
    itl: Buckets,
}

impl Sample {
    fn record(
        &mut self,
        name: &str,
        labels: &HashMap<&str, String>,
        value: &str,
    ) -> Result<(), ()> {
        let c = &mut self.counters;
        match name {
            "vllm:num_requests_running" => put(&mut self.running, count(value)?),
            "vllm:num_requests_waiting" => put(&mut self.waiting, count(value)?),
            "vllm:num_requests_waiting_by_reason"
                if labels.get("reason").map(String::as_str) == Some("capacity") =>
            {
                put(&mut self.capacity, count(value)?)
            }
            "vllm:kv_cache_usage_perc" => {
                let fraction = value.parse::<f64>().map_err(|_| ())?;
                if !(0.0..=1.0).contains(&fraction) {
                    return Err(());
                }
                put(&mut self.kv_usage, fraction)
            }
            "vllm:prompt_tokens_total" => put(&mut c.prompt, count(value)?),
            "vllm:prompt_tokens_cached_total" => put(&mut c.cached, count(value)?),
            "vllm:prompt_tokens_by_source_total" => {
                match labels.get("source").map(String::as_str) {
                    Some("local_compute") => put(&mut c.compute, count(value)?),
                    Some("local_cache_hit") => put(&mut c.local_cache, count(value)?),
                    Some("external_kv_transfer") => put(&mut c.external, count(value)?),
                    Some(_) => {
                        c.unknown_source = true;
                        Ok(())
                    }
                    None => Err(()),
                }
            }
            "vllm:generation_tokens_total" => put(&mut c.generation, count(value)?),
            "vllm:request_success_total" => {
                let reason = labels.get("finished_reason").ok_or(())?;
                if c.finished.insert(reason.clone(), count(value)?).is_some() {
                    Err(())
                } else {
                    Ok(())
                }
            }
            "vllm:prefix_cache_hits_total" => put(&mut c.hits, count(value)?),
            "vllm:prefix_cache_queries_total" => put(&mut c.queries, count(value)?),
            "vllm:inter_token_latency_seconds_bucket" => self.itl.insert(labels, value),
            _ => Ok(()),
        }
    }

    fn validate(&mut self) -> Result<(), ()> {
        if let Some(capacity) = self.capacity {
            self.waiting
                .and_then(|n| n.checked_sub(capacity))
                .ok_or(())?;
        }
        self.itl.validate()
    }

    pub(super) fn interval(
        &self,
        prev: &Self,
        telemetry: &mut EngineTelemetry,
        start: u64,
    ) -> Result<(), ()> {
        let deltas = self.counters.deltas(&prev.counters)?;
        let itl = self.itl.delta(&prev.itl)?;
        if deltas == TokenDeltas::default() && itl.is_none() {
            return Ok(());
        }
        telemetry.interval_status = IntervalStatus::Observed;
        telemetry.interval_start_ms = Some(start);
        telemetry.token_deltas = (deltas != TokenDeltas::default()).then_some(deltas);
        telemetry.native_itl = itl;
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Scrape {
    pub samples: BTreeMap<usize, BTreeMap<String, Result<Sample, ()>>>,
    pub process_started: Option<f64>,
}

pub(super) fn parse(text: &str) -> Scrape {
    let mut result = Scrape::default();
    let mut process_starts = 0;
    for line in text.lines().map(str::trim) {
        let Some((series, value)) = split_series_value(line) else {
            continue;
        };
        if series == "process_start_time_seconds" || series == "process_start_time_seconds{}" {
            process_starts += 1;
            result.process_started = value
                .parse::<f64>()
                .ok()
                .filter(|v| process_starts == 1 && v.is_finite() && *v > 0.0);
            continue;
        }
        let Some((name, fields)) = series.split_once('{') else {
            continue;
        };
        if !matches!(
            name,
            "vllm:num_requests_running"
                | "vllm:num_requests_waiting"
                | "vllm:num_requests_waiting_by_reason"
                | "vllm:kv_cache_usage_perc"
                | "vllm:prompt_tokens_total"
                | "vllm:prompt_tokens_cached_total"
                | "vllm:prompt_tokens_by_source_total"
                | "vllm:generation_tokens_total"
                | "vllm:request_success_total"
                | "vllm:prefix_cache_hits_total"
                | "vllm:prefix_cache_queries_total"
                | "vllm:inter_token_latency_seconds_bucket"
        ) {
            continue;
        }
        let Some(labels) = parse_labels(fields) else {
            continue;
        };
        let Some(rank) = labels
            .get("engine")
            .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|r| r.parse::<usize>().ok())
        else {
            continue;
        };
        let Some(model) = labels.get("model_name").filter(|s| !s.is_empty()) else {
            continue;
        };
        let slot = result
            .samples
            .entry(rank)
            .or_default()
            .entry(model.clone())
            .or_insert_with(|| Ok(Sample::default()));
        if let Ok(sample) = slot {
            if sample.record(name, &labels, value).is_err() {
                *slot = Err(());
            }
        }
    }
    for slot in result
        .samples
        .values_mut()
        .flat_map(|models| models.values_mut())
    {
        if let Ok(sample) = slot {
            if sample.validate().is_err() {
                *slot = Err(());
            }
        }
    }
    result
}

/// Decode quoted Prometheus labels once, rejecting duplicate keys before attribution.
fn parse_labels(fields: &str) -> Option<HashMap<&str, String>> {
    let mut fields = fields.strip_suffix('}')?.trim();
    let mut labels = HashMap::new();
    while !fields.is_empty() {
        let (key, tail) = fields.split_once('=')?;
        let key = key.trim();
        let mut chars = tail.trim_start().strip_prefix('"')?.chars();
        let mut value = String::new();
        loop {
            match chars.next()? {
                '"' => break,
                '\\' => value.push(match chars.next()? {
                    'n' => '\n',
                    '"' => '"',
                    '\\' => '\\',
                    _ => return None,
                }),
                c => value.push(c),
            }
        }
        if key.is_empty() || labels.insert(key, value).is_some() {
            return None;
        }
        let rest = chars.as_str().trim_start();
        if rest.is_empty() {
            break;
        }
        fields = rest.strip_prefix(',')?.trim_start();
    }
    Some(labels)
}
