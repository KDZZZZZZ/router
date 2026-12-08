//! Calibrated throughput and latency objectives for homogeneous physical units.
use std::collections::VecDeque;

use parking_lot::Mutex;

use super::{
    contract::*,
    harness::evidence::{idle, ingress_fresh, Pool},
};

const DEMAND_MS: u64 = 60_000;
const PREFILL_GROWTH_MS: u64 = 10_000;
const DECODE_GROWTH_MS: u64 = 15_000;
const ITL_MS: u64 = 120_000;
const RECENT_OUTPUT_LENGTH_MS: u64 = 20_000;
const OUTPUT_LENGTH_MS: u64 = 300_000;
const PREFILL_GROWTH_THRESHOLD: f64 = 1.10;
const PREFILL_REMOVAL_THRESHOLD: f64 = 0.80;
const DECODE_GROWTH_THRESHOLD: f64 = 0.85;
const DECODE_REMOVAL_THRESHOLD: f64 = 0.80 * DECODE_GROWTH_THRESHOLD;
const KV_REMOVAL_THRESHOLD: f64 = 0.75;
const LIVE_ITL_REMOVAL_THRESHOLD: f64 = 0.70;

pub struct ReactiveStrategy {
    config: ReactiveConfig,
    history: Mutex<History>,
}

impl ReactiveStrategy {
    pub fn new(config: ReactiveConfig) -> Self {
        Self {
            config,
            history: Mutex::default(),
        }
    }
}

// Each cut retains pool totals. Gauges always come from the current cut.
struct Slice {
    start_ms: u64,
    end_ms: u64,
    offer_requests: u64,
    offers: Option<Offers>,
    prompt_rate: Option<f64>,
    compute_rate: Option<f64>,
    arrivals: u64,
    ttft_within: u64,
    ttft_total: u64,
    generation_rate: Option<f64>,
    output_length_counts: Option<(u64, u64)>,
    itl: Option<NativeHistogram>,
}

impl Slice {
    fn seconds(&self) -> f64 {
        (self.end_ms - self.start_ms) as f64 / 1000.0
    }

    fn read(view: &Snapshot, pools: &ByRole<Pool<'_>>) -> Self {
        let p = &pools.prefill;
        let d = &pools.decode;
        let ttft = &view.ingress.first_output;
        Self {
            start_ms: view.start_ms,
            end_ms: view.end_ms,
            offer_requests: view.ingress.prefill_offers.requests(),
            offers: Offers::read(view, p),
            prompt_rate: p.rate(|t| t.prompt_total_delta),
            compute_rate: p.rate(TokenDeltas::local_compute),
            arrivals: view.ingress.arrivals,
            ttft_within: ttft.within(),
            ttft_total: ttft.sample_count(),
            generation_rate: d.rate(|t| t.generation_delta),
            output_length_counts: completed_work(d, |t| t.generation_delta),
            itl: pooled_itl(d),
        }
    }
}

fn completed_work(
    pool: &Pool<'_>,
    tokens: impl Fn(&TokenDeltas) -> Option<u64>,
) -> Option<(u64, u64)> {
    if pool.slots == 0 || pool.samples.len() != pool.slots {
        return None;
    }
    pool.samples
        .iter()
        .try_fold((0_u64, 0_u64), |(work, finished), t| {
            pool.interval_start(t)?;
            let delta = t.token_deltas.as_ref()?;
            Some((
                work.checked_add(tokens(delta)?)?,
                finished.checked_add(delta.finished_requests_delta?)?,
            ))
        })
}

fn pooled_itl(pool: &Pool<'_>) -> Option<NativeHistogram> {
    if pool.samples.len() != pool.slots {
        return None;
    }
    let mut histograms = pool.samples.iter().map(|t| {
        pool.interval_start(t)?;
        t.native_itl.as_ref()
    });
    let mut total = histograms.next()??.clone();
    for histogram in histograms {
        let h = histogram?;
        if h.upper_bounds_seconds != total.upper_bounds_seconds
            || h.counts.len() != total.counts.len()
        {
            return None;
        }
        for (sum, count) in total.counts.iter_mut().zip(&h.counts) {
            *sum = sum.checked_add(*count)?;
        }
    }
    Some(total)
}

#[derive(Clone, Copy)]
enum Offers {
    Exact(u64),
    Text {
        live_start: u64,
        requests: u64,
        tokens: u64,
        finished: u64,
    },
}

impl Offers {
    fn read(view: &Snapshot, pool: &Pool<'_>) -> Option<Self> {
        let offers = &view.ingress.prefill_offers;
        if offers.unknown_requests > 0 {
            return None;
        }
        if offers.exact_requests > 0 {
            return (offers.pure_text_requests == 0)
                .then_some(Self::Exact(offers.exact_prompt_tokens));
        }
        let live_start = view.ingress.live_start;
        let requests = offers.pure_text_requests;
        if offers.non_text_carry || view.unattributed_capacity_pressure {
            return (requests == 0).then_some(Self::Exact(0));
        }
        // A pure-text cohort can complete in a later cut with no new offers.
        match completed_work(pool, |t| t.prompt_total_delta) {
            Some((tokens, finished)) if finished <= live_start.saturating_add(requests) => {
                Some(Self::Text {
                    live_start,
                    requests,
                    tokens,
                    finished,
                })
            }
            _ if requests == 0 => Some(Self::Exact(0)),
            _ => None,
        }
    }
}

#[derive(Default)]
struct History {
    last: Option<SnapshotKey>,
    slices: VecDeque<Slice>,
}

impl History {
    fn record(&mut self, view: &Snapshot, slice: Slice) {
        if self.last.as_ref().is_some_and(|key| {
            key.scope != view.key.scope
                || key.router_epoch != view.key.router_epoch
                || key.sequence.checked_add(1) != Some(view.key.sequence)
                || self.slices.back().is_none_or(|s| s.end_ms != view.start_ms)
        }) {
            self.slices.clear();
        }
        let cutoff = view.end_ms.saturating_sub(OUTPUT_LENGTH_MS);
        while self.slices.front().is_some_and(|s| s.start_ms < cutoff) {
            self.slices.pop_front();
        }
        self.last = Some(view.key.clone());
        self.slices.push_back(slice);
    }

    // Counters and buckets describe whole cuts. Always include the current cut,
    // even when the collection interval itself exceeds this signal's horizon.
    fn recent(&self, horizon: u64) -> impl Iterator<Item = &Slice> + Clone {
        let end = self.slices.back().map_or(0, |s| s.end_ms);
        self.slices
            .iter()
            .rev()
            .take_while(move |s| s.start_ms >= end.saturating_sub(horizon) || s.end_ms == end)
    }

    fn rate_over(&self, horizon: u64, value: impl Fn(&Slice) -> Option<f64>) -> Option<f64> {
        value(self.slices.back()?)?;
        let (mut work, mut seconds) = (0.0, 0.0);
        for s in self.recent(horizon) {
            if let Some(rate) = value(s) {
                work += rate * s.seconds();
                seconds += s.seconds();
            }
        }
        Some(work / seconds)
    }

    fn rate(&self, value: impl Fn(&Slice) -> Option<f64>) -> Option<f64> {
        self.rate_over(DEMAND_MS, value)
    }

    fn output_length(&self, min_samples: u64) -> Option<f64> {
        self.slices.back()?.output_length_counts?;
        let min_finished = min_samples.max(5) as f64;
        for horizon in [RECENT_OUTPUT_LENGTH_MS, DEMAND_MS, OUTPUT_LENGTH_MS] {
            let (tokens, finished) = self
                .recent(horizon)
                .filter_map(|s| s.output_length_counts)
                .fold((0.0, 0.0), |(t, f), (gen, count)| {
                    (t + gen as f64, f + count as f64)
                });
            if finished >= min_finished {
                return Some(tokens / finished);
            }
        }
        None
    }

    fn offered_rate(&self, horizon: u64) -> Option<f64> {
        let mut exact = None;
        let (mut text, mut tokens, mut completed) = (0.0, 0.0, 0.0);
        let mut cohort_live_start = 0;
        let mut seconds = 0.0;
        for s in self.recent(horizon) {
            match s.offers {
                Some(Offers::Exact(n)) if text == 0.0 => *exact.get_or_insert(0.0) += n as f64,
                Some(Offers::Text {
                    live_start,
                    requests,
                    tokens: prompt,
                    finished,
                }) if exact.is_none() || requests == 0 => {
                    cohort_live_start = live_start;
                    text += requests as f64;
                    tokens += prompt as f64;
                    completed += finished as f64;
                }
                _ => break,
            }
            seconds += s.seconds();
        }
        if seconds == 0.0 {
            None
        } else if text == 0.0 {
            Some(exact.unwrap_or_default() / seconds)
        } else {
            (tokens > 0.0 && completed > 0.0 && completed <= cohort_live_start as f64 + text)
                .then(|| text / seconds * tokens / completed)
        }
    }

    fn itl(&self, min_samples: u64, observed_idle: bool) -> Option<f64> {
        let current = self.slices.back()?.itl.as_ref()?;
        let mut histograms = self
            .recent(ITL_MS)
            .filter_map(|s| s.itl.as_ref())
            .take_while(|h| h.upper_bounds_seconds == current.upper_bounds_seconds);
        NativeHistogram::pooled_quantile(histograms.clone(), 0.9, min_samples).or_else(|| {
            (observed_idle && histograms.all(|h| h.counts.iter().all(|&n| n == 0))).then_some(0.0)
        })
    }

    fn prefill(
        &self,
        view: &Snapshot,
        pool: &Pool<'_>,
        policy: &ScopePolicy,
        cap: &CapacityProfile,
    ) -> RoleRecommendation {
        let n = f64::from(pool.routable);
        let min_burst = policy.observations.min_samples.max(5);
        let recent_offers: u64 = self
            .recent(PREFILL_GROWTH_MS)
            .map(|s| s.offer_requests)
            .sum();
        let growth_horizon = if recent_offers >= min_burst {
            PREFILL_GROWTH_MS
        } else {
            DEMAND_MS
        };
        let comp_growth = self.rate_over(growth_horizon, |s| s.compute_rate);
        let uncached_growth = self
            .offered_rate(growth_horizon)
            .zip(self.uncached_share(growth_horizon))
            .map(|(offer, share)| offer * share);
        let comp = self.rate(|s| s.compute_rate);
        let uncached = self
            .offered_rate(DEMAND_MS)
            .zip(self.uncached_share(DEMAND_MS))
            .map(|(offer, share)| offer * share);
        let demand = [comp_growth, uncached_growth, comp, uncached]
            .into_iter()
            .flatten()
            .reduce(f64::max)
            .map(|r| r / cap.prefill_tps_capacity);
        let headroom = uncached.zip(comp).map(|(offer, work)| {
            offer.max(work) <= PREFILL_REMOVAL_THRESHOLD * (n - 1.0) * cap.prefill_tps_capacity
        });
        let queue = pool.samples.iter().any(|t| {
            t.observed_at_ms.is_some_and(|at| at > view.start_ms)
                && t.waiting_capacity.unwrap_or(0) > 0
        }) || view.ingress.outcomes.capacity_prefill > 0;
        let (within, total) = self.recent(DEMAND_MS).fold((0.0, 0.0), |(w, n), s| {
            (w + s.ttft_within as f64, n + s.ttft_total as f64)
        });
        let burn = view.ingress.first_output.sample_count() > 0
            && total >= policy.observations.min_samples as f64
            && within / total < policy.observations.quantile;
        let pressure = if burn
            && (queue || comp.is_some_and(|r| n > 0.0 && r >= n * cap.prefill_tps_capacity))
        {
            Some(Reason::TtftBurn)
        } else {
            queue.then_some(Reason::CapacityPressure)
        };
        recommend(
            pool.routable,
            demand.filter(|u| *u > PREFILL_GROWTH_THRESHOLD * n),
            None,
            pressure,
            headroom,
        )
    }

    fn uncached_share(&self, horizon: u64) -> Option<f64> {
        let current = self.slices.back()?;
        let prompt = current.prompt_rate?;
        if current.compute_rate.is_none() {
            return (prompt == 0.0).then_some(1.0);
        }
        // Match both counters to the same cuts when a cache series was unavailable.
        let (mut compute, mut processed) = (0.0, 0.0);
        for s in self.recent(horizon) {
            if let (Some(c), Some(p)) = (s.compute_rate, s.prompt_rate) {
                compute += c * s.seconds();
                processed += p * s.seconds();
            }
        }
        Some(if processed > 0.0 {
            compute / processed
        } else {
            1.0
        })
    }

    fn decode(
        &self,
        view: &Snapshot,
        pool: &Pool<'_>,
        policy: &ScopePolicy,
        cap: &CapacityProfile,
        observed_idle: bool,
    ) -> RoleRecommendation {
        let n = f64::from(pool.routable);
        let pending = view
            .reservations
            .iter()
            .filter(|r| r.role == Role::Decode)
            .map(|r| r.load.pending_decode_requests as f64)
            .sum::<f64>();
        let conc = pool
            .sum(|t| Some(t.running? as f64 + t.waiting_total? as f64))
            .map(|c| c + pending);
        let kv_mean = pool
            .sum(|t| t.kv_used_fraction)
            .map(|sum| sum / pool.slots as f64);
        let kv_max = pool
            .samples
            .len()
            .eq(&pool.slots)
            .then(|| {
                pool.samples
                    .iter()
                    .try_fold(0.0_f64, |acc, t| Some(acc.max(t.kv_used_fraction?)))
            })
            .flatten();
        let itl = self.itl(policy.observations.min_samples, observed_idle);
        let itl_slo = policy.slo.itl_ms as f64 / 1000.0;

        let min_burst = policy.observations.min_samples.max(5);
        let recent_arrivals: u64 = self.recent(DECODE_GROWTH_MS).map(|s| s.arrivals).sum();
        let arrivals_removal = self
            .rate(|s| Some(s.arrivals as f64 / s.seconds()))
            .unwrap_or_default();
        let arrivals_growth = if recent_arrivals >= min_burst {
            self.rate_over(DECODE_GROWTH_MS, |s| Some(s.arrivals as f64 / s.seconds()))
                .unwrap_or_default()
        } else {
            arrivals_removal
        };
        let generation_growth = self.rate_over(DECODE_GROWTH_MS, |s| s.generation_rate);
        let generation_removal = self.rate(|s| s.generation_rate);
        // A single early completion cannot identify the length of still-streaming requests.
        let mean_output_len = self.output_length(policy.observations.min_samples);
        let output_growth = generation_growth
            .map(|rate| mean_output_len.map_or(rate, |len| rate.max(arrivals_growth * len)));
        let output_removal = generation_removal
            .map(|rate| mean_output_len.map_or(rate, |len| rate.max(arrivals_removal * len)));
        let demand = conc
            .map(|c| c / (DECODE_GROWTH_THRESHOLD * cap.decode_conc_capacity))
            .into_iter()
            .chain(output_growth.map(|o| o / (DECODE_GROWTH_THRESHOLD * cap.decode_tps_capacity)))
            .reduce(f64::max)
            .filter(|u| *u > n);
        let limits = kv_mean
            .map(|u| n * u / cap.target_kv_util)
            .into_iter()
            .chain(itl.filter(|&i| i > itl_slo).map(|i| n * i / itl_slo))
            .reduce(f64::max);
        let queue = pool.samples.iter().any(|t| {
            t.observed_at_ms.is_some_and(|at| at > view.start_ms)
                && t.waiting_capacity.unwrap_or(0) > 0
        }) || view.ingress.outcomes.capacity_decode > 0;
        let pressure = queue.then_some(Reason::CapacityPressure);
        let remaining = n - 1.0;
        let kv_removal_limit = KV_REMOVAL_THRESHOLD * cap.target_kv_util;
        let headroom = match (conc, kv_mean, kv_max, output_removal, itl) {
            (Some(c), Some(u), Some(max_u), Some(o), Some(i))
                if mean_output_len.is_some() || arrivals_removal == 0.0 =>
            {
                Some(
                    remaining > 0.0
                        && n * u / remaining <= kv_removal_limit
                        && max_u <= kv_removal_limit
                        && c <= DECODE_REMOVAL_THRESHOLD * remaining * cap.decode_conc_capacity
                        && o <= DECODE_REMOVAL_THRESHOLD * remaining * cap.decode_tps_capacity
                        && i <= if observed_idle {
                            itl_slo
                        } else {
                            LIVE_ITL_REMOVAL_THRESHOLD * itl_slo
                        },
                )
            }
            _ => None,
        };
        recommend(pool.routable, demand, limits, pressure, headroom)
    }
}

fn recommend(
    n: u32,
    demand: Option<f64>,
    limits: Option<f64>,
    pressure: Option<Reason>,
    headroom: Option<bool>,
) -> RoleRecommendation {
    let growth = demand
        .filter(|u| *u > f64::from(n))
        .into_iter()
        .chain(limits.filter(|u| *u > f64::from(n)))
        .reduce(f64::max);
    let (target_units, reason) = if let Some(units) = growth {
        (Some(units.ceil() as u32), Reason::Demand)
    } else if let Some(reason) = pressure {
        (n.checked_add(1), reason)
    } else {
        match headroom {
            Some(true) => (n.checked_sub(1), Reason::Headroom),
            Some(false) => (None, Reason::Hold),
            None => (None, Reason::Blocked(BlockReason::InsufficientEvidence)),
        }
    };
    RoleRecommendation {
        target_units,
        reason,
    }
}

impl ScalingStrategy for ReactiveStrategy {
    fn propose(&self, view: &Snapshot, policy: &ScopePolicy) -> ByRole<RoleRecommendation> {
        let insufficient = RoleRecommendation {
            target_units: None,
            reason: Reason::Blocked(BlockReason::InsufficientEvidence),
        };
        if view.start_ms == view.end_ms {
            return ByRole::from_fn(|_| insufficient);
        }
        if !ingress_fresh(view, view.end_ms, policy.observations.max_source_age_ms) {
            *self.history.lock() = History::default();
            return ByRole::from_fn(|_| RoleRecommendation {
                reason: Reason::Blocked(BlockReason::StaleIngress),
                target_units: None,
            });
        }
        let pools = Pool::both(view, policy);
        let slice = Slice::read(view, &pools);
        let mut history = self.history.lock();
        history.record(view, slice);
        let cap = &self.config.capacity;
        ByRole::from_fn(|role| {
            let pool = pools.get(role);
            if !pool.homogeneous {
                return insufficient;
            }
            match role {
                Role::Prefill => history.prefill(view, pool, policy, cap),
                Role::Decode => history.decode(view, pool, policy, cap, idle(view, &pools)),
            }
        })
    }
}
