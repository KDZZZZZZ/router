use crate::scaling::contract::{
    BlockReason, ByRole, EngineTelemetry, IntervalStatus, Lifecycle, LimitSource, MetricsStatus,
    Role, ScopePolicy, Snapshot, UnitWindow,
};

#[derive(Default, Clone, Copy)]
struct Pool {
    observed: u32,
    ready: u32,
    partial: bool,
    rollout: bool,
    slots: usize,
    positive_work_until: u64,
    growth_until: u64,
    gauges: Receipts,
    kv: Receipts,
    busy: bool,
    capacity_wait: bool,
    full_kv: bool,
    capacity_denied: bool,
    reserved: bool,
}

// All-rank evidence expires with the first required receipt. A positive worker signal
// for growth has a different lifetime from its minimum-coverage quorum.
#[derive(Default, Clone, Copy)]
struct Receipts {
    count: usize,
    earliest_expiry: Option<u64>,
}

impl Receipts {
    fn add(&mut self, expiry: u64) {
        self.count += 1;
        self.earliest_expiry = Some(self.earliest_expiry.unwrap_or(expiry).min(expiry));
    }

    fn complete_until(&self, expected: usize) -> u64 {
        if self.count == expected {
            self.earliest_expiry.unwrap_or(0)
        } else {
            0
        }
    }
}

impl Pool {
    fn account_unit(
        &mut self,
        unit: &UnitWindow,
        min_width: usize,
        until: impl Fn(Option<u64>) -> Option<u64>,
        demand_receipts: &mut Vec<u64>,
    ) {
        self.observed += 1;
        // Reconciliation emits one ordered slot for every expected rank, including missing ones.
        let width = min_width.max(unit.engines.len());
        self.slots += width;
        let complete_layout = unit.engines.len() == width
            && unit.engines.iter().enumerate().all(|(i, e)| i == e.rank);
        if !complete_layout {
            self.partial = true;
            return;
        }
        let mut routable = 0;
        for engine in &unit.engines {
            match engine.lifecycle {
                Lifecycle::Routable if engine.telemetry.model_eligible != Some(false) => {
                    routable += 1;
                    let t = &engine.telemetry;
                    if let Some(expiry) = until(t.observed_at_ms)
                        .filter(|_| t.metrics_status == MetricsStatus::Observed)
                    {
                        self.account_sample(t, unit.role, expiry, &until, demand_receipts);
                    }
                }
                Lifecycle::Pending | Lifecycle::Starting | Lifecycle::Draining => {
                    self.rollout = true
                }
                _ => self.partial = true,
            }
        }
        if routable == width {
            self.ready += 1;
        } else if routable > 0 {
            self.partial = true;
        }
    }

    fn account_sample(
        &mut self,
        t: &EngineTelemetry,
        role: Role,
        expiry: u64,
        until: &impl Fn(Option<u64>) -> Option<u64>,
        demand_receipts: &mut Vec<u64>,
    ) {
        let work = t
            .token_deltas
            .as_ref()
            .and_then(|d| match role {
                Role::Prefill => d.prompt_total_delta,
                Role::Decode => d.generation_delta,
            })
            .filter(|_| t.interval_status == IntervalStatus::Observed)
            .zip(until(t.interval_start_ms));
        if t.running.is_some() || t.waiting_total.is_some() || t.waiting_capacity.is_some() {
            demand_receipts.push(expiry);
        } else if let Some((_, work_expiry)) = work {
            demand_receipts.push(work_expiry.min(expiry));
        }
        let busy = t.running.unwrap_or(0) > 0 || t.waiting_total.unwrap_or(0) > 0;
        self.busy |= busy;
        if busy || t.waiting_capacity.unwrap_or(0) > 0 {
            self.positive_work_until = self.positive_work_until.max(expiry);
        } else if let Some((_, work_expiry)) = work.filter(|(tokens, _)| *tokens > 0) {
            self.positive_work_until = self.positive_work_until.max(work_expiry.min(expiry));
        }
        if t.running.is_some() && t.waiting_total.is_some() {
            self.gauges.add(expiry);
        }
        self.capacity_wait |= t.waiting_capacity.or(t.waiting_total).unwrap_or(0) > 0;

        let usage = t
            .kv_used_fraction
            .filter(|fraction| (0.0..=1.0).contains(fraction));
        if let Some((fraction, limit)) = usage.zip(t.limits.max_kv_tokens) {
            let limit_expiry = match limit.source {
                LimitSource::Profile => Some(expiry),
                _ => until(limit.observed_at_ms),
            };
            if let Some(limit_expiry) = limit_expiry {
                self.kv.add(expiry.min(limit_expiry));
                self.full_kv |= fraction == 1.0;
            }
        }
    }

    fn worker_demand_until(&self, min_coverage: f64, receipts: &mut [u64]) -> u64 {
        if self.slots == 0 || self.positive_work_until == 0 {
            return 0;
        }
        // Compare the actual fraction at the integer boundary: e.g. 0.07 * 100
        // rounds above seven although 7 / 100 satisfies a 7% coverage policy.
        let floor = (min_coverage * self.slots as f64) as usize;
        let required = floor + usize::from((floor as f64 / self.slots as f64) < min_coverage);
        if required == 0 || required > receipts.len() {
            return 0;
        }
        let (_, quorum_expiry, _) = receipts.select_nth_unstable_by(required - 1, |a, b| b.cmp(a));
        self.positive_work_until.min(*quorum_expiry)
    }

    fn idle(&self) -> bool {
        self.observed != 0
            && self.ready == self.observed
            && self.gauges.complete_until(self.slots) != 0
            && !self.busy
            && !self.capacity_wait
            && !self.reserved
    }
}

#[derive(Clone, Copy)]
pub(super) struct Evidence {
    now: u64,
    pools: ByRole<Pool>,
    membership_until: u64,
    ingress_until: u64,
    activity_until: u64,
    router_empty: bool,
}

impl Evidence {
    pub(super) fn from_snapshot(snapshot: &Snapshot, policy: &ScopePolicy, now: u64) -> Self {
        let observations = &policy.observations;
        let until = |receipt: Option<u64>| {
            let stamp = receipt?;
            let expiry = stamp
                .saturating_add(observations.max_source_age_ms)
                .saturating_add(1);
            (stamp <= snapshot.end_ms && snapshot.end_ms <= now && now < expiry).then_some(expiry)
        };
        let pods = &snapshot.pod_source;
        let mut membership_until = until(snapshot.membership_observed_at_ms).unwrap_or(0);
        if pods.configured || pods.observed_at_ms.is_some() {
            let pod_until = until(pods.observed_at_ms)
                .filter(|_| pods.synced)
                .unwrap_or(0);
            membership_until = membership_until.min(pod_until);
        }
        let ingress = &snapshot.ingress;
        let ended = ingress.outcomes.total();
        let live = ingress
            .live_start
            .checked_add(ingress.arrivals)
            .and_then(|n| n.checked_sub(ended));
        let ingress_until = until(
            snapshot
                .ingress_observed_at_ms
                .filter(|&stamp| stamp > snapshot.start_ms),
        )
        .filter(|_| live.is_some())
        .unwrap_or(0);
        // A queue gauge is sampled at the cut. A historical arrival/rejection could have
        // happened anywhere in its window, including just after its left edge.
        let history_until = ingress_until.min(until(Some(snapshot.start_ms)).unwrap_or(0));
        let activity_until = if live.is_some_and(|n| n > 0) {
            ingress_until
        } else if ingress.arrivals > 0 || ended > 0 {
            history_until
        } else {
            0
        };
        let router_empty = live == Some(0)
            && ingress.queued_now == 0
            && ingress.overdue_first_output_now == 0
            && ingress.overdue_output_gap_now == 0
            && ingress.stage_reservations_now == ByRole::default();
        let mut pools = ByRole::<Pool>::default();
        let mut receipts = ByRole::<Vec<u64>>::default();
        for unit in &snapshot.units {
            pools.get_mut(unit.role).account_unit(
                unit,
                policy.binding.dp_size.get(unit.role).get() as usize,
                until,
                receipts.get_mut(unit.role),
            );
        }
        for role in [Role::Prefill, Role::Decode] {
            let pool = pools.get_mut(role);
            pool.reserved = *ingress.stage_reservations_now.get(role) > 0;
            pool.capacity_denied = match role {
                Role::Prefill => ingress.outcomes.capacity_prefill > 0,
                Role::Decode => ingress.outcomes.capacity_decode > 0,
            };
            let mut router_until = activity_until;
            let (bins, overdue) = match role {
                Role::Prefill => (&ingress.first_output, ingress.overdue_first_output_now),
                Role::Decode => (&ingress.output_gap, ingress.overdue_output_gap_now),
            };
            if pool.reserved || ingress.queued_now > 0 || overdue > 0 {
                router_until = ingress_until;
            } else if pool.capacity_denied
                || ingress.outcomes.capacity_unattributed > 0
                || (bins.sample_count() >= observations.min_samples && bins.over() > 0)
            {
                router_until = router_until.max(history_until);
            }
            pool.growth_until = router_until
                .max(pool.worker_demand_until(observations.min_coverage, receipts.get_mut(role)));
        }
        Self {
            now,
            pools,
            membership_until,
            ingress_until,
            activity_until,
            router_empty,
        }
    }

    /// All worker quorums and coverage deadlines are fixed by this immutable window.
    pub(super) fn at(mut self, now: u64) -> Self {
        self.now = now;
        self
    }

    pub(super) fn membership_fresh(&self) -> bool {
        self.now < self.membership_until
    }

    pub(super) fn ready(&self) -> ByRole<u32> {
        ByRole {
            prefill: self.pools.prefill.ready,
            decode: self.pools.decode.ready,
        }
    }

    pub(super) fn observed(&self) -> ByRole<u32> {
        ByRole {
            prefill: self.pools.prefill.observed,
            decode: self.pools.decode.observed,
        }
    }

    pub(super) fn unsettled(&self, role: Role) -> bool {
        self.pools.get(role).rollout
    }

    pub(super) fn gate(&self, role: Role, growing: bool) -> Result<(), BlockReason> {
        self.action_expiry(role, growing).map(|_| ())
    }

    /// Half-open expiry of all receipts backing a passing action. A lease cannot
    /// outlive its evidence even when the next collector tick never arrives.
    pub(super) fn valid_until(&self, role: Role, growing: bool) -> u64 {
        self.action_expiry(role, growing).unwrap_or(0)
    }

    fn action_expiry(&self, role: Role, growing: bool) -> Result<u64, BlockReason> {
        use BlockReason::*;
        if !self.membership_fresh() {
            return Err(StaleMembership);
        }
        let pool = self.pools.get(role);
        if growing {
            if self.now < pool.growth_until {
                return Ok(self.membership_until.min(pool.growth_until));
            }
            return Err(if self.now >= self.ingress_until {
                StaleIngress
            } else {
                InsufficientDemand(role)
            });
        }
        if pool.partial {
            return Err(PartialUnit(role));
        }
        if pool.rollout {
            return Err(RolloutInFlight(role));
        }
        if self.now >= self.ingress_until {
            return Err(StaleIngress);
        }
        let gauges_until = pool.gauges.complete_until(pool.slots);
        if pool.ready == 0 || self.now >= gauges_until {
            return Err(IncompleteTelemetry(role));
        }
        let mut expiry = self
            .membership_until
            .min(self.ingress_until)
            .min(gauges_until);
        if self.now >= self.activity_until {
            if self.router_empty && self.pools.prefill.idle() && self.pools.decode.idle() {
                for peer in [&self.pools.prefill, &self.pools.decode] {
                    expiry = expiry.min(peer.gauges.complete_until(peer.slots));
                }
                return (self.now < expiry).then_some(expiry).ok_or(IdleUnconfirmed);
            }
            return Err(IdleUnconfirmed);
        }
        if pool.capacity_wait || pool.capacity_denied {
            return Err(InsufficientHeadroom(role));
        }
        if role == Role::Decode && (pool.busy || pool.reserved) {
            let kv_until = pool.kv.complete_until(pool.slots);
            if self.now >= kv_until {
                return Err(IncompleteTelemetry(role));
            }
            if pool.full_kv {
                return Err(InsufficientHeadroom(role));
            }
            expiry = expiry.min(kv_until);
        }
        Ok(expiry.min(self.activity_until))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
