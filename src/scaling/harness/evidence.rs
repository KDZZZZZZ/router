use crate::scaling::contract::*;

pub(super) fn fresh(stamp: u64, end: u64, max_age: u64) -> bool {
    stamp <= end && end < stamp.saturating_add(max_age)
}

pub(crate) fn ingress_fresh(view: &Snapshot, now: u64, max_age: u64) -> bool {
    let ingress = &view.ingress;
    view.ingress_observed_at_ms
        .is_some_and(|at| view.start_ms < at && at <= view.end_ms)
        && fresh(view.start_ms, now, max_age)
        && ingress
            .live_start
            .checked_add(ingress.arrivals)
            .is_some_and(|live| live >= ingress.outcomes.total())
}

impl Snapshot {
    pub(crate) fn membership_stamp(&self, policy: &ScopePolicy, now: u64) -> Option<u64> {
        let valid = |at| at <= self.end_ms && fresh(at, now, policy.observations.max_source_age_ms);
        let router = self.membership_observed_at_ms.filter(|at| valid(*at))?;
        if !self.pod_source.configured {
            return Some(router);
        }
        self.pod_source
            .observed_at_ms
            .filter(|at| self.pod_source.synced && valid(*at))
            .map(|pod| pod.min(router))
    }
}

/// The membership join emits every expected rank, including missing slots.
#[derive(Default)]
pub(crate) struct Pool<'a> {
    pub inventory: u32,
    pub routable: u32,
    pub slots: usize,
    pub samples: Vec<&'a EngineTelemetry>,
    pub homogeneous: bool,
    pub fenced: bool,
    pub oldest_ms: u64,
    positive_activity: bool,
    start_ms: u64,
    end_ms: u64,
    max_age_ms: u64,
}

impl<'a> Pool<'a> {
    pub(crate) fn both(view: &'a Snapshot, policy: &ScopePolicy) -> ByRole<Self> {
        ByRole::from_fn(|role| Self::read(view, policy, role))
    }

    fn read(view: &'a Snapshot, policy: &ScopePolicy, role: Role) -> Self {
        let mut pool = Self {
            start_ms: view.start_ms,
            homogeneous: true,
            fenced: true,
            oldest_ms: view.end_ms,
            end_ms: view.end_ms,
            max_age_ms: policy.observations.max_source_age_ms,
            ..Default::default()
        };
        let min_width = policy.binding.dp_size.get(role).get() as usize;
        let mut first_width = None;
        for unit in view.units.iter().filter(|u| u.role == role) {
            pool.inventory += 1;
            let width = unit.engines.len();
            pool.homogeneous &= *first_width.get_or_insert(width) == width;
            pool.slots += width.max(min_width);
            pool.routable += u32::from(
                width >= min_width
                    && unit
                        .engines
                        .iter()
                        .enumerate()
                        .all(|(rank, e)| e.rank == rank && e.lifecycle == Lifecycle::Routable),
            );
            for engine in &unit.engines {
                let t = &engine.telemetry;
                let Some(at) = t
                    .observed_at_ms
                    .filter(|&ms| fresh(ms, view.end_ms, pool.max_age_ms))
                else {
                    continue;
                };
                if engine.lifecycle != Lifecycle::Routable
                    || t.metrics_status != MetricsStatus::Observed
                {
                    continue;
                }
                pool.fenced &= t.process_started.is_some()
                    || (view.pod_source.synced && view.pod_source.configured);
                pool.oldest_ms = pool.oldest_ms.min(at);
                if let Some(start) = pool.interval_start(t) {
                    pool.oldest_ms = pool.oldest_ms.min(start);
                    let measured_tokens = t.token_deltas.as_ref().and_then(|d| match role {
                        Role::Prefill => d.local_compute(),
                        Role::Decode => d.generation_delta,
                    });
                    let timed_outputs = role == Role::Decode
                        && t.native_itl
                            .as_ref()
                            .is_some_and(|h| h.counts.iter().any(|&count| count > 0));
                    pool.positive_activity |= measured_tokens.unwrap_or(0) > 0 || timed_outputs;
                }
                pool.positive_activity |= [t.running, t.waiting_total, t.waiting_capacity]
                    .into_iter()
                    .flatten()
                    .any(|n| n > 0)
                    || t.kv_used_fraction.unwrap_or(0.0) > 0.0;
                pool.samples.push(t);
            }
        }
        pool
    }

    pub(crate) fn interval_start(&self, t: &EngineTelemetry) -> Option<u64> {
        let end = t.observed_at_ms?;
        t.interval_start_ms.filter(|&start| {
            t.interval_status == IntervalStatus::Observed
                && start <= self.start_ms
                && self.start_ms < end
                && fresh(start, self.end_ms, self.max_age_ms)
        })
    }

    pub(crate) fn sum(&self, value: impl Fn(&EngineTelemetry) -> Option<f64>) -> Option<f64> {
        if self.slots == 0 || self.samples.len() != self.slots {
            return None;
        }
        self.samples.iter().map(|t| value(t)).sum()
    }

    pub(crate) fn rate(&self, counter: impl Fn(&TokenDeltas) -> Option<u64>) -> Option<f64> {
        self.sum(|t| {
            let elapsed_ms = t.observed_at_ms? - self.interval_start(t)?;
            Some(counter(t.token_deltas.as_ref()?)? as f64 * 1000.0 / elapsed_ms as f64)
        })
    }

    pub(crate) fn itl(&self, quantile: f64, min_samples: u64) -> Option<f64> {
        if self.samples.len() != self.slots {
            return None;
        }
        let histograms = self
            .samples
            .iter()
            .map(|t| {
                self.interval_start(t)?;
                t.native_itl.as_ref()
            })
            .collect::<Option<Vec<_>>>()?;
        NativeHistogram::pooled_quantile(histograms, quantile, min_samples)
    }

    pub(crate) fn clear_queues(&self) -> bool {
        self.sum(|t| {
            t.running?;
            Some(t.waiting_capacity.unwrap_or(t.waiting_total?) as f64)
        }) == Some(0.0)
    }

    pub(crate) fn idle(&self, role: Role) -> bool {
        self.inventory == self.routable
            && self.clear_queues()
            && self.sum(|t| Some(t.running? as f64 + t.waiting_total? as f64)) == Some(0.0)
            && self.rate(|d| match role {
                Role::Prefill => d.prompt_total_delta,
                Role::Decode => d.generation_delta,
            }) == Some(0.0)
    }

    pub(super) fn growth_evidence(
        &self,
        view: &Snapshot,
        policy: &ScopePolicy,
        role: Role,
    ) -> bool {
        let ingress = &view.ingress;
        let attributed = match role {
            Role::Prefill => {
                ingress.prefill_offers.requests() > 0 || ingress.outcomes.capacity_prefill > 0
            }
            Role::Decode => {
                ingress.outcomes.capacity_decode > 0
                    || view
                        .reservations
                        .iter()
                        .any(|r| r.role == role && r.load.pending_decode_requests > 0)
            }
        };
        attributed
            || (self.positive_activity
                && self.samples.len() as f64 / self.slots as f64
                    >= policy.observations.min_coverage)
    }
}
pub(crate) fn idle(view: &Snapshot, pools: &ByRole<Pool<'_>>) -> bool {
    let ingress = &view.ingress;
    ingress.live_start == 0
        && ingress.arrivals == 0
        && ingress.outcomes.total() == 0
        && ingress.queued_now == 0
        && ingress.overdue_first_output_now == 0
        && ingress.overdue_output_gap_now == 0
        && ingress.stage_reservations_now == ByRole::default()
        && attributed_reservations(view) == ByRole::default()
        && pools.prefill.idle(Role::Prefill)
        && pools.decode.idle(Role::Decode)
}

fn attributed_reservations(view: &Snapshot) -> ByRole<u64> {
    let mut attributed = ByRole::<u64>::default();
    for row in &view.reservations {
        match row.role {
            Role::Prefill => attributed.prefill += row.load.prefill_requests as u64,
            Role::Decode => {
                attributed.decode += row.load.pending_decode_requests as u64
                    + row.load.active_decode_requests as u64;
            }
        }
    }
    attributed
}

pub(super) fn can_drain(view: &Snapshot, role: Role, pool: &Pool<'_>) -> bool {
    let ingress = &view.ingress;
    // A drain can finish work assigned to an endpoint, including a pending handoff.
    let attributed = attributed_reservations(view);
    !view.unattributed_capacity_pressure
        && ingress.queued_now == 0
        && ingress.outcomes.capacity_unattributed == 0
        && ingress.stage_reservations_now.prefill <= attributed.prefill
        && ingress.stage_reservations_now.decode <= attributed.decode
        && pool.inventory == pool.routable
        && pool.clear_queues()
        && match role {
            Role::Prefill => {
                ingress.overdue_first_output_now == 0 && ingress.outcomes.capacity_prefill == 0
            }
            Role::Decode => {
                ingress.overdue_output_gap_now == 0 && ingress.outcomes.capacity_decode == 0
            }
        }
}
