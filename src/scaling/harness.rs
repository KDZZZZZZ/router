//! Shared rollout, stabilization and expiry gates for every strategy.
use std::sync::Arc;

use super::contract::*;
pub(crate) mod evidence;
use evidence::{can_drain, idle, ingress_fresh, Pool};

#[derive(Clone, Copy)]
struct Run {
    target: u32,
    pressure: bool,
    since_ms: u64,
    until_ms: u64,
}

#[derive(Default)]
struct History {
    observed: UnitObservation,
    stable_since_ms: u64,
    run: Option<Run>,
}

impl History {
    fn observe(&mut self, pool: &Pool<'_>, at: u64) {
        let o = &mut self.observed;
        if o.observed_at_ms.is_none() {
            self.stable_since_ms = at;
        } else if (o.inventory_units, o.routable_units) != (pool.inventory, pool.routable) {
            o.last_change = Some(ReplicaChange {
                previous_inventory_units: o.inventory_units,
                previous_routable_units: o.routable_units,
                observed_at_ms: at,
            });
            self.stable_since_ms = at;
            self.run = None;
        }
        o.inventory_units = pool.inventory;
        o.routable_units = pool.routable;
        o.observed_at_ms = Some(at);
    }

    fn decide(&mut self, w: &Window<'_>, role: Role, proposal: RoleRecommendation) -> RoleDecision {
        if let Some(stamp) = w.membership_ms.and(w.view.membership_observed_at_ms) {
            self.observe(w.pools.get(role), stamp);
        }
        let prior = self.run.take(); // A missing decision breaks the qualifying run.
        let Some(desired) = proposal.target_units else {
            return RoleDecision::hold(proposal.reason);
        };
        let base = w.pools.get(role).routable;
        if desired == base {
            return RoleDecision::hold(Reason::Hold);
        }
        let (target, until_ms) = match w.bound(role, desired) {
            Ok(approved) => approved,
            Err(reason) => return RoleDecision::blocked(reason),
        };
        let bounds = &w.policy.bounds;
        let growing = target > base;
        let timing = bounds.timing.get(role);
        let timing = if growing { timing.up } else { timing.down };
        if w.now - self.stable_since_ms < timing.cooldown_ms {
            return RoleDecision::blocked(BlockReason::Cooldown);
        }
        let pressure = proposal.reason == Reason::CapacityPressure;
        let prior = prior
            .filter(|run| run.target == target && run.pressure == pressure && w.now < run.until_ms);
        let since_ms = prior.map_or(w.now, |run| run.since_ms);
        self.run = Some(Run {
            target,
            pressure,
            since_ms,
            until_ms,
        });
        let stabilization =
            timing
                .stabilization_ms
                .unwrap_or(if growing { 0 } else { bounds.settle_ms });
        if (prior.is_none() && (!growing || pressure))
            || w.now.saturating_sub(since_ms) < stabilization
        {
            return RoleDecision::blocked(BlockReason::Stabilizing);
        }
        RoleDecision {
            recommendation: RoleRecommendation {
                target_units: Some(target),
                ..proposal
            },
            base_routable: Some(base),
            valid_until_ms: Some(until_ms.min(w.now.saturating_add(bounds.intent_ttl_ms))),
        }
    }
}

struct Window<'a> {
    view: &'a Snapshot,
    policy: &'a ScopePolicy,
    now: u64,
    pools: ByRole<Pool<'a>>,
    membership_ms: Option<u64>,
    ingress_fresh: bool,
}

impl<'a> Window<'a> {
    fn new(view: &'a Snapshot, policy: &'a ScopePolicy, now: u64) -> Self {
        let max_age = policy.observations.max_source_age_ms;
        let membership_ms = view.membership_stamp(policy, now);
        Self {
            view,
            policy,
            now,
            pools: Pool::both(view, policy),
            membership_ms,
            ingress_fresh: ingress_fresh(view, now, max_age),
        }
    }

    /// Bound the absolute target and the lifetime of the evidence permitting it.
    fn bound(&self, role: Role, desired: u32) -> Result<(u32, u64), BlockReason> {
        use BlockReason::*;
        let view = self.view;
        let pool = self.pools.get(role);
        let base = pool.routable;
        let bounds = &self.policy.bounds;
        let mut oldest = self
            .membership_ms
            .ok_or(StaleMembership)?
            .min(view.start_ms)
            .min(pool.oldest_ms);
        if !self.ingress_fresh {
            return Err(StaleIngress);
        }
        if view.static_pairs_configured {
            return Err(PairReachabilityUnknown);
        }
        if !view.exclusive || view.unattributed_capacity_pressure {
            return Err(AmbiguousOwnership);
        }
        if pool.inventory != base || !pool.homogeneous {
            return Err(PartialUnit);
        }
        let min = *bounds.min_units.get(role);
        let max = *bounds.max_units.get(role);
        let target = if desired > base {
            if !pool.growth_evidence(view, self.policy, role) {
                return Err(InsufficientEvidence);
            }
            desired
                .min(base.saturating_add(bounds.max_step_up))
                .min(max)
        } else {
            if pool.slots == 0
                || pool.samples.len() != pool.slots
                || pool
                    .samples
                    .iter()
                    .any(|t| pool.interval_start(t).is_none())
            {
                return Err(InsufficientEvidence);
            }
            if !pool.fenced || !can_drain(view, role, pool) {
                return Err(InsufficientHeadroom);
            }
            if !bounds.drain_supported {
                if !idle(view, &self.pools) {
                    return Err(DrainUnsupported);
                }
                oldest = oldest
                    .min(self.pools.prefill.oldest_ms)
                    .min(self.pools.decode.oldest_ms);
            }
            desired
                .max(base.saturating_sub(bounds.max_step_down))
                .max(min)
        };
        if target == base || (target > base) != (desired > base) || !(min..=max).contains(&target) {
            return Err(UnitBounds);
        }
        let until = oldest.saturating_add(self.policy.observations.max_source_age_ms);
        if self.now >= until {
            return Err(InsufficientEvidence);
        }
        Ok((target, until))
    }
}

pub struct ControllerHarness {
    policy: Arc<ScopePolicy>,
    epoch: uuid::Uuid,
    strategy: Arc<dyn ScalingStrategy>,
    history: ByRole<History>,
    // Membership emits ordered slots with identities fenced on Pod or registry incarnation.
    incarnations: ByRole<Vec<(String, Option<u64>)>>,
    last: Option<(u64, u64, Evaluation)>,
}

impl ControllerHarness {
    pub fn new(
        policy: Arc<ScopePolicy>,
        epoch: uuid::Uuid,
        strategy: Arc<dyn ScalingStrategy>,
    ) -> Self {
        Self {
            policy,
            epoch,
            strategy,
            history: ByRole::default(),
            incarnations: ByRole::default(),
            last: None,
        }
    }

    pub fn evaluate(&mut self, view: &Snapshot, now: u64) -> Evaluation {
        let key = &view.key;
        if key.scope != self.policy.id
            || key.router_epoch != self.epoch
            || view.start_ms > view.end_ms
            || view.end_ms > now
            || self.last.is_some_and(|(seq, end, _)| {
                seq > key.sequence
                    || end > view.end_ms
                    || (seq == key.sequence && end != view.end_ms)
            })
        {
            self.history.prefill.run = None;
            self.history.decode.run = None;
            return Evaluation {
                observed: ByRole::from_fn(|r| self.history.get(r).observed),
                recommendation: ByRole::from_fn(|_| {
                    RoleDecision::blocked(BlockReason::InvalidSnapshot)
                }),
            };
        }
        if let Some((_, _, last)) = self.last.filter(|(seq, _, _)| *seq == key.sequence) {
            return Evaluation {
                recommendation: ByRole::from_fn(|r| last.recommendation.get(r).at(now)),
                ..last
            };
        }
        let ids = ByRole::from_fn(|role| {
            view.units
                .iter()
                .filter(|u| u.role == role)
                .flat_map(|u| &u.engines)
                .map(|e| {
                    (
                        e.incarnation.clone(),
                        e.telemetry.process_started.map(f64::to_bits),
                    )
                })
                .collect()
        });
        let gap = self.last.is_none_or(|(seq, end, _)| {
            seq.checked_add(1) != Some(key.sequence) || end != view.start_ms
        });
        if gap || self.incarnations != ids {
            for role in [Role::Prefill, Role::Decode] {
                let history = self.history.get_mut(role);
                let live_shrink = self.policy.bounds.drain_supported
                    && history
                        .run
                        .is_some_and(|run| run.target < history.observed.routable_units);
                if gap || !live_shrink || self.incarnations.get(role) != ids.get(role) {
                    history.run = None;
                }
            }
        }
        self.incarnations = ids;
        let window = Window::new(view, &self.policy, now);
        let proposals = self.strategy.propose(view, &self.policy);
        let recommendation = ByRole::from_fn(|r| {
            self.history
                .get_mut(r)
                .decide(&window, r, *proposals.get(r))
        });
        let result = Evaluation {
            recommendation,
            observed: ByRole::from_fn(|r| self.history.get(r).observed),
        };
        self.last = Some((key.sequence, view.end_ms, result));
        result
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod replay;
