//! Calibrated throughput and latency objectives for homogeneous physical units.
use super::{
    contract::*,
    harness::evidence::{idle, Pool},
};

pub struct ReactiveStrategy(ReactiveConfig);

impl ReactiveStrategy {
    pub fn new(config: ReactiveConfig) -> Self {
        Self(config)
    }
}

impl ScalingStrategy for ReactiveStrategy {
    fn propose(&self, view: &Snapshot, policy: &ScopePolicy) -> ByRole<RoleRecommendation> {
        let pools = Pool::both(view, policy);
        let observed_idle = idle(view, &pools);
        ByRole::from_fn(|role| {
            let pool = pools.get(role);
            let demand = Demand::read(view, policy, &self.0.capacity, role, pool, observed_idle);
            demand.recommend(pool.routable)
        })
    }
}

struct Demand {
    // Independent lower bounds can justify growth. Removal needs every upper bound.
    units: Option<f64>,
    complete: bool,
    can_remove: bool,
    pressure: Option<Reason>,
}

impl Demand {
    fn read(
        view: &Snapshot,
        policy: &ScopePolicy,
        cap: &CapacityProfile,
        role: Role,
        pool: &Pool<'_>,
        observed_idle: bool,
    ) -> Self {
        let seconds = view.end_ms.saturating_sub(view.start_ms) as f64 / 1000.0;
        if seconds == 0.0 || !pool.homogeneous {
            return Self {
                units: None,
                complete: false,
                can_remove: false,
                pressure: None,
            };
        }
        let n = f64::from(pool.routable);
        match role {
            Role::Prefill => {
                let done = pool.rate(|d| d.prompt_total_delta);
                let comp = pool.rate(TokenDeltas::local_compute);
                let offers = &view.ingress.prefill_offers;
                let offered = if offers.unknown_requests == 0 && offers.pure_text_requests == 0 {
                    Some(offers.exact_prompt_tokens as f64 / seconds)
                } else if !view.unattributed_capacity_pressure
                    && !offers.non_text_carry
                    && offers.unknown_requests == 0
                    && offers.exact_requests == 0
                {
                    // Pure-text arrivals share their completed cohort's mean token length.
                    let eligible = view
                        .ingress
                        .live_start
                        .saturating_add(offers.pure_text_requests);
                    let completed = pool
                        .sum(|t| Some(t.token_deltas.as_ref()?.finished_requests_delta? as f64));
                    done.zip(pool.rate(|d| d.finished_requests_delta))
                        .filter(|_| completed.is_some_and(|count| count <= eligible as f64))
                        .filter(|(tokens, f)| *tokens > 0.0 && *f > 0.0)
                        .map(|(tokens, f)| offers.pure_text_requests as f64 / seconds * tokens / f)
                } else {
                    None
                };
                let uncached = offered.zip(done).and_then(|(offered, processed)| {
                    if processed > 0.0 {
                        comp.map(|compute| offered * compute / processed)
                    } else {
                        Some(offered) // Exact waiting work with zero completed tokens.
                    }
                });
                let units = comp
                    .into_iter()
                    .chain(uncached)
                    .reduce(f64::max)
                    .map(|rate| rate / cap.prefill_tps_capacity);
                let queue = pool.samples.iter().any(|t| {
                    t.observed_at_ms.is_some_and(|at| at > view.start_ms)
                        && t.waiting_capacity.unwrap_or(0) > 0
                }) || view.ingress.outcomes.capacity_prefill > 0;
                let ttft = &view.ingress.first_output;
                let burn = ttft.sample_count() >= policy.observations.min_samples
                    && (ttft.within() as f64 / ttft.sample_count() as f64)
                        < policy.observations.quantile;
                let pressure = if burn
                    && (queue
                        || comp.is_some_and(|rate| n > 0.0 && rate >= n * cap.prefill_tps_capacity))
                {
                    Some(Reason::TtftBurn)
                } else {
                    queue.then_some(Reason::CapacityPressure)
                };
                let can_remove = uncached.zip(comp).is_some_and(|(offer, work)| {
                    offer.max(work) <= (n - 1.0) * cap.prefill_tps_capacity
                });
                Self {
                    units,
                    can_remove,
                    complete: uncached.is_some() && comp.is_some(),
                    pressure,
                }
            }
            Role::Decode => {
                let conc = pool.sum(|t| Some(t.running? as f64 + t.waiting_total? as f64));
                let kv = pool
                    .sum(|t| t.kv_used_fraction)
                    .map(|sum| sum / pool.slots as f64);
                let output = pool
                    .rate(|d| d.generation_delta)
                    .zip(pool.rate(|d| d.finished_requests_delta))
                    .and_then(|(tokens, finished)| {
                        if finished > 0.0 {
                            Some(view.ingress.arrivals as f64 / seconds * tokens / finished)
                        } else {
                            (observed_idle && tokens == 0.0).then_some(0.0)
                        }
                    });
                let itl = pool.itl(0.9, policy.observations.min_samples).or_else(|| {
                    // An observed empty histogram has no quantile while fully idle.
                    (observed_idle
                        && pool.samples.iter().all(|t| {
                            t.native_itl
                                .as_ref()
                                .is_some_and(|hist| hist.counts.iter().all(|&count| count == 0))
                        }))
                    .then_some(0.0)
                });
                let itl_slo = policy.slo.itl_ms as f64 / 1000.0;
                let units = [
                    conc.map(|c| c / cap.decode_conc_capacity),
                    output.map(|d| d / cap.decode_tps_capacity),
                    kv.map(|u| n * u / cap.target_kv_util),
                    itl.map(|i| n * i / itl_slo),
                ]
                .into_iter()
                .flatten()
                .reduce(f64::max);
                let remaining = n - 1.0;
                let can_remove = remaining > 0.0
                    && kv.is_some_and(|u| n * u / remaining <= cap.target_kv_util)
                    && conc.is_some_and(|c| c <= remaining * cap.decode_conc_capacity)
                    && output.is_some_and(|d| d <= remaining * cap.decode_tps_capacity)
                    && itl.is_some_and(|i| i <= itl_slo);
                Self {
                    units,
                    can_remove,
                    complete: conc.is_some() && output.is_some() && kv.is_some() && itl.is_some(),
                    pressure: None,
                }
            }
        }
    }

    fn recommend(&self, n: u32) -> RoleRecommendation {
        let target = self.units.map(|x| x.ceil() as u32);
        let (target_units, reason) = if target.is_some_and(|t| t > n) {
            (target, Reason::Demand)
        } else if let Some(reason) = self.pressure {
            (n.checked_add(1), reason)
        } else if self.can_remove && target.is_some_and(|t| t < n) {
            (n.checked_sub(1), Reason::Headroom)
        } else if !self.complete {
            (None, Reason::Blocked(BlockReason::InsufficientEvidence))
        } else {
            (None, Reason::Hold)
        };
        RoleRecommendation {
            target_units,
            reason,
        }
    }
}
