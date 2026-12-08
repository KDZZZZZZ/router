//! Background observation of worker endpoints. A failed or absent sample
//! breaks its counter interval. The next valid scrape establishes a baseline.
mod metrics;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use futures_util::stream::{self, StreamExt};

use super::contract::Clock;
pub use super::contract::{
    EngineTelemetry, IntervalStatus, MetricsStatus, NativeHistogram, TokenDeltas,
};
use metrics::{Sample, Scrape};

const MAX_METRICS_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONCURRENT_ENDPOINTS: usize = 8;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct EngineTarget {
    /// Worker address without its Router `@rank` suffix.
    pub base_url: String,
    pub rank: usize,
    pub model: String,
    /// Membership-provided identity, including a Pod's UID and restart count.
    pub incarnation: String,
}

struct Baseline {
    received_ms: u64,
    metrics_base: String,
    process_started: Option<f64>,
    sample: Sample,
}

pub struct WorkerCollector {
    client: reqwest::Client,
    api_key: Option<String>,
    clock: Arc<dyn Clock>,
    previous: BTreeMap<EngineTarget, Baseline>,
}

pub(super) fn metrics_base(worker: &str, mappings: &BTreeMap<String, String>) -> Option<String> {
    let address = mappings
        .get(worker)
        .or_else(|| mappings.get(&format!("{worker}/")))
        .map_or(worker, String::as_str);
    let base = url::Url::parse(address).ok()?;
    matches!(base.scheme(), "http" | "https")
        .then(|| base.as_str().trim_end_matches('/').to_owned())
}

impl WorkerCollector {
    pub fn new(client: reqwest::Client, api_key: Option<String>, clock: Arc<dyn Clock>) -> Self {
        Self {
            client,
            api_key,
            clock,
            previous: BTreeMap::new(),
        }
    }

    /// The membership owner changed while these HTTP requests were in flight.
    pub(in crate::scaling) fn invalidate<'a>(
        &mut self,
        targets: impl Iterator<Item = &'a EngineTarget>,
    ) {
        for target in targets {
            self.previous.remove(target);
        }
    }

    async fn scrape(&self, endpoint: &str) -> Result<(Scrape, u64), MetricsStatus> {
        let mut request = self
            .client
            .get(format!("{endpoint}/metrics"))
            .timeout(Duration::from_secs(2));
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let mut response = request
            .send()
            .await
            .map_err(|_| MetricsStatus::Unavailable)?;
        if !response.status().is_success() {
            return Err(MetricsStatus::Unavailable);
        }
        if response
            .content_length()
            .is_some_and(|n| n > MAX_METRICS_BYTES as u64)
        {
            return Err(MetricsStatus::InvalidSample);
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| MetricsStatus::Unavailable)?
        {
            if chunk.len() > MAX_METRICS_BYTES - bytes.len() {
                return Err(MetricsStatus::InvalidSample);
            }
            bytes.extend_from_slice(&chunk);
        }
        let receipt = self.clock.now_ms();
        let text = std::str::from_utf8(&bytes).map_err(|_| MetricsStatus::InvalidSample)?;
        Ok((metrics::parse(text), receipt))
    }

    /// Fetch each HTTP origin once, then join its engine/model series to the
    /// unique incarnation owning each slot. Input order is preserved.
    pub async fn collect(
        &mut self,
        targets: &[EngineTarget],
        metrics_bases: &BTreeMap<String, String>,
    ) -> Vec<EngineTelemetry> {
        let mut origins = BTreeMap::new();
        for target in targets {
            let worker = target.base_url.trim_end_matches('/');
            origins
                .entry(worker.to_owned())
                .or_insert_with(|| metrics_base(worker, metrics_bases));
        }
        let endpoints: BTreeSet<_> = origins.values().flatten().cloned().collect();
        let collector = &*self;
        let scrapes = stream::iter(endpoints)
            .map(|endpoint| async move {
                let reading = collector.scrape(&endpoint).await;
                (endpoint, reading)
            })
            .buffer_unordered(MAX_CONCURRENT_ENDPOINTS)
            .collect::<BTreeMap<_, _>>()
            .await;
        // An exporter can represent multiple ranks. One labeled series cannot
        // stand for two different workers or incarnations, even if both
        // mappings point at that exporter.
        let mut owners = BTreeMap::new();
        for target in targets {
            let worker = target.base_url.trim_end_matches('/');
            if let Some(endpoint) = origins[worker].as_deref() {
                let key = (endpoint, target.rank, target.model.as_str());
                let owner = Some((worker, target.incarnation.as_str()));
                let prior = owners.entry(key).or_insert(owner);
                if *prior != owner {
                    *prior = None;
                }
            }
        }
        let previous = std::mem::take(&mut self.previous);
        let mut observe = |target: &EngineTarget| {
            let worker = target.base_url.trim_end_matches('/');
            let ep = origins[worker]
                .as_deref()
                .ok_or(MetricsStatus::NoMetricsMapping)?;
            if owners[&(ep, target.rank, target.model.as_str())].is_none() {
                return Err(MetricsStatus::AmbiguousTarget);
            }
            let (scrape, ms) = scrapes[ep].as_ref().map_err(|status| *status)?;
            // The same physical exporter reporting multiple model pools cannot
            // establish an exclusive deployment owner for any of them.
            if scrape
                .samples
                .values()
                .flat_map(|models| models.keys())
                .any(|m| m != &target.model)
                && scrape
                    .samples
                    .values()
                    .any(|models| models.contains_key(&target.model))
            {
                return Err(MetricsStatus::AmbiguousTarget);
            }
            let sample = scrape
                .samples
                .get(&target.rank)
                .and_then(|r| r.get(&target.model))
                .ok_or(MetricsStatus::MissingRankOrModel)?
                .as_ref()
                .map_err(|_| MetricsStatus::InvalidSample)?;
            let mut facts = EngineTelemetry {
                observed_at_ms: Some(*ms),
                process_started: scrape.process_started,
                metrics_status: MetricsStatus::Observed,
                interval_status: IntervalStatus::Baseline,
                running: sample.running,
                waiting_total: sample.waiting,
                waiting_capacity: sample.capacity,
                kv_used_fraction: sample.kv_usage,
                ..Default::default()
            };
            if let Some(prev) = previous.get(target).filter(|prev| {
                prev.received_ms < *ms
                    && prev.metrics_base == ep
                    && prev.process_started == scrape.process_started
            }) {
                if sample
                    .interval(&prev.sample, &mut facts, prev.received_ms)
                    .is_err()
                {
                    facts.interval_status = IntervalStatus::ResetOrInconsistent;
                }
            }
            self.previous.insert(
                target.clone(),
                Baseline {
                    received_ms: *ms,
                    metrics_base: ep.to_owned(),
                    process_started: scrape.process_started,
                    sample: sample.clone(),
                },
            );
            Ok(facts)
        };
        targets
            .iter()
            .map(|target| {
                observe(target).unwrap_or_else(|metrics_status| EngineTelemetry {
                    metrics_status,
                    ..Default::default()
                })
            })
            .collect()
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
