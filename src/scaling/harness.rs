//! Per-scope recommendation state. Strategies suggest unit counts. This layer
//! owns the observations, rollout fences, bounds and lifetime of every lease.
use std::{borrow::Cow, sync::Arc};

use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::contract::{
    ActuatorStatus, BlockReason, ByRole, Clock, ControlInput, ControllerBounds, Decision, Intent,
    PlatformObservation, Proposal, Role, RoleProposal, RolloutStatus, ScalingStrategy, ScopePolicy,
    Snapshot, Topology,
};

mod evidence;
mod fit;
mod platform;
use evidence::Evidence;
use platform::PlatformState;

const ROLES: [Role; 2] = [Role::Prefill, Role::Decode];

#[derive(Clone, Copy)]
struct QualifyingRun {
    base: u32,
    target: u32,
    since_ms: u64,
    evidence_until_ms: u64,
}

struct Tick<'a> {
    snapshot: &'a Snapshot,
    evidence: Evidence,
    proposal: Proposal,
    now: u64,
    new_window: bool,
    platform_deadline: Option<u64>,
}

struct LastEvaluation {
    sequence: u64,
    end_ms: u64,
    at_ms: u64,
    input: ControlInput,
    decision: Decision,
    diagnostics: Vec<BlockReason>,
    evidence: Evidence,
    proposal: Proposal,
}

pub struct ControllerHarness {
    policy: Arc<ScopePolicy>,
    epoch: Uuid,
    clock: Arc<dyn Clock>,
    strategy: Arc<dyn ScalingStrategy>,
    sequence: u64,
    active: Option<Intent>,
    qualifying: ByRole<Option<QualifyingRun>>,
    last_change_ms: ByRole<Option<u64>>,
    backoff_until_ms: u64,
    last: Option<LastEvaluation>,
    diagnostics: Vec<BlockReason>,
    rollout: RolloutStatus,
    platform: PlatformState,
}

impl ControllerHarness {
    pub fn new(
        policy: Arc<ScopePolicy>,
        epoch: Uuid,
        clock: Arc<dyn Clock>,
        strategy: Arc<dyn ScalingStrategy>,
    ) -> Self {
        Self {
            policy,
            epoch,
            clock,
            strategy,
            sequence: 0,
            active: None,
            qualifying: ByRole::default(),
            last_change_ms: ByRole::default(),
            backoff_until_ms: 0,
            last: None,
            diagnostics: Vec::new(),
            rollout: RolloutStatus::default(),
            platform: PlatformState::default(),
        }
    }

    /// The internal rollout fence can outlive a withdrawn publication.
    /// Only the decision of the current evaluation can authorize a lease.
    pub fn active_intent(&self) -> Option<&Intent> {
        self.active.as_ref()
    }

    pub fn diagnostics(&self) -> &[BlockReason] {
        &self.diagnostics
    }

    pub fn rollout(&self) -> RolloutStatus {
        self.rollout
    }

    pub(super) fn accepts_platform(&self, report: &PlatformObservation, now: u64) -> bool {
        let mut preview = self.platform;
        preview.update(Some(report), now).is_ok()
    }

    pub(super) fn apply_writer_platform(&mut self, report: &PlatformObservation, now: u64) -> bool {
        self.platform.apply(report, now, true).is_ok()
    }

    pub fn evaluate(&mut self, snapshot: &Snapshot, input: &ControlInput) -> Decision {
        let now = self.clock.now_ms();
        self.evaluate_at(snapshot, input, now)
    }

    pub(super) fn evaluate_at(
        &mut self,
        snapshot: &Snapshot,
        input: &ControlInput,
        now: u64,
    ) -> Decision {
        let key = &snapshot.key;
        self.diagnostics.clear();
        if key.scope != self.policy.id
            || key.router_epoch != self.epoch
            || snapshot.start_ms > snapshot.end_ms
            || snapshot.end_ms > now
            || self.last.as_ref().is_some_and(|last| {
                key.sequence < last.sequence
                    || now < last.at_ms
                    || snapshot.end_ms < last.end_ms
                    || (key.sequence == last.sequence && snapshot.end_ms != last.end_ms)
            })
        {
            return self.block(BlockReason::InvalidSnapshot);
        }
        let mut new_window = true;
        if let Some(last) = &self.last {
            new_window = key.sequence != last.sequence;
            if !new_window && now == last.at_ms && input == &last.input {
                self.diagnostics.clone_from(&last.diagnostics);
                return last.decision.clone();
            }
            // Unobserved intervals cannot count toward a sustained recommendation.
            if new_window
                && (snapshot.start_ms != last.end_ms
                    || key.sequence != last.sequence.saturating_add(1)
                    || now - last.at_ms > self.policy.observations.max_source_age_ms)
            {
                self.qualifying = ByRole::default();
            }
            new_window &= snapshot.end_ms > last.end_ms;
        }
        if let Err(reason) = self.platform.update(input.platform.as_ref(), now) {
            return self.block(reason);
        }
        // A control receipt changes neither the rank samples nor the strategy's
        // proposal. Recheck their deadlines without walking the fleet again.
        let (evidence, proposal) = match self
            .last
            .as_ref()
            .filter(|last| key.sequence == last.sequence)
        {
            Some(last) => (last.evidence.at(now), last.proposal),
            None => (
                Evidence::from_snapshot(snapshot, &self.policy, now),
                self.strategy.propose(snapshot, &self.policy),
            ),
        };
        let observed = evidence.observed();
        let desired = self.platform.desired();
        self.rollout = RolloutStatus {
            ready_units: evidence.ready(),
            observed_units: observed,
            desired_units: desired,
            effective_units: ByRole {
                prefill: desired.prefill.unwrap_or(observed.prefill),
                decode: desired.decode.unwrap_or(observed.decode),
            },
        };
        let max_age = self.policy.observations.max_source_age_ms;
        let tick = Tick {
            snapshot,
            evidence,
            proposal,
            now,
            new_window,
            platform_deadline: ROLES
                .iter()
                .filter_map(|&role| self.platform.deadline(role, max_age))
                .min(),
        };
        let decision = self.decide(&tick, input);
        if let Some(active) = self.active.as_ref().filter(|i| i.is_valid_at(now)) {
            for role in ROLES {
                if active.base_units.get(role) != active.target_units.get(role)
                    && desired.get(role).is_none_or(|v| {
                        v == *active.base_units.get(role) || v == *active.target_units.get(role)
                    })
                {
                    *self.rollout.effective_units.get_mut(role) = *active.target_units.get(role);
                }
            }
        }
        self.last = Some(LastEvaluation {
            sequence: key.sequence,
            end_ms: snapshot.end_ms,
            at_ms: now,
            input: input.clone(),
            decision: decision.clone(),
            diagnostics: self.diagnostics.clone(),
            evidence,
            proposal,
        });
        decision
    }

    fn decide(&mut self, tick: &Tick<'_>, input: &ControlInput) -> Decision {
        if let Some(decision) = self.reconcile_intent(tick, input) {
            return decision;
        }
        // Interpret deltas from the original issue base until the lease settles.
        let base = self
            .active
            .as_ref()
            .map_or(self.rollout.effective_units, |i| i.base_units);
        let (requested, exact) = self.requested_units(tick.proposal, base);
        if requested == base {
            self.qualifying = ByRole::default();
            return self.hold_or_block();
        }
        // An absolute target asserts both platform counts, including a held leg.
        if let Some(role) = ROLES.into_iter().find(|&r| {
            !self
                .platform
                .fresh(r, tick.now, self.policy.observations.max_source_age_ms)
        }) {
            self.qualifying = ByRole::default();
            return self.block(BlockReason::StalePlatform(role));
        }
        if let Some(edges) = &tick.snapshot.allowed_pairs {
            // Current endpoint edges describe existing workers. A constrained
            // pool also needs a deployment rule for future unit counts.
            if edges.is_empty() || matches!(self.policy.bounds.topology, Topology::Unrestricted) {
                self.qualifying = ByRole::default();
                return self.block(BlockReason::Topology);
            }
        }
        let wanted = self.qualified_units(tick, base, requested);
        if wanted == base || (exact && wanted != requested) {
            return self.hold_or_block();
        }
        // An unchanged leg of an old intent must not undo a new platform target.
        for role in ROLES {
            if wanted.get(role) == base.get(role)
                && self.rollout.effective_units.get(role) != base.get(role)
            {
                return self.block(BlockReason::RolloutInFlight(role));
            }
        }
        let fitted = budget_during_rollout(&self.policy.bounds, self.rollout.observed_units, base)
            .and_then(|bounds| fit::fit(base, wanted, exact, &bounds));
        match fitted {
            Ok(target) if target == base => self.hold_or_block(),
            Ok(target) => self.grant(tick, base, target),
            Err(reason) => {
                self.qualifying = ByRole::default();
                self.block(reason)
            }
        }
    }

    fn reconcile_intent(&mut self, tick: &Tick<'_>, input: &ControlInput) -> Option<Decision> {
        let now = tick.now;
        if now < self.backoff_until_ms {
            return Some(self.block(BlockReason::ActuatorBackoff));
        }
        let active = self.active.as_ref()?;
        if let Some(report) = input.feedback.as_ref().filter(|report| {
            report.router_epoch == self.epoch
                && report.intent_id == active.intent_id
                && report.sequence == active.sequence
                && report.observed_at_ms <= now
                && active.is_valid_at(report.observed_at_ms)
                && active.is_valid_at(now)
                && matches!(
                    report.status,
                    ActuatorStatus::Failed | ActuatorStatus::Conflict
                )
        }) {
            self.backoff_until_ms = report
                .observed_at_ms
                .saturating_add(self.policy.bounds.error_backoff_ms);
            self.active = None;
            self.qualifying = ByRole::default();
            return Some(self.block(BlockReason::ActuatorBackoff));
        }
        if tick.evidence.membership_fresh()
            && self.rollout.ready_units == active.target_units
            && self.rollout.observed_units == active.target_units
            && self.rollout.effective_units == active.target_units
            && tick.platform_deadline.is_none_or(|until| now < until)
        {
            self.mark_change(active.base_units, active.target_units, now);
            self.active = None;
            self.qualifying = ByRole::default();
            return Some(Decision::Hold);
        }
        if !active.is_valid_at(now) {
            self.active = None;
            self.qualifying = ByRole::default();
        }
        None
    }

    fn requested_units(&mut self, proposal: Proposal, base: ByRole<u32>) -> (ByRole<u32>, bool) {
        match proposal {
            Proposal::JointExact(target) => (target, true),
            Proposal::Independent(legs) => {
                let mut target = base;
                for role in ROLES {
                    match *legs.get(role) {
                        RoleProposal::Delta(delta) => {
                            *target.get_mut(role) = base.get(role).saturating_add_signed(delta)
                        }
                        RoleProposal::Insufficient => self
                            .diagnostics
                            .push(BlockReason::InsufficientEvidence(role)),
                        RoleProposal::Hold => {}
                    }
                }
                (target, false)
            }
        }
    }

    fn qualified_units(
        &mut self,
        tick: &Tick<'_>,
        base: ByRole<u32>,
        requested: ByRole<u32>,
    ) -> ByRole<u32> {
        let mut wanted = requested;
        for role in ROLES {
            let from = *base.get(role);
            let to = *requested.get(role);
            if from == to {
                *self.qualifying.get_mut(role) = None;
            } else if let Err(reason) = self.action_gate(tick, role, from, to) {
                self.diagnostics.push(reason);
                *self.qualifying.get_mut(role) = None;
                *wanted.get_mut(role) = from;
            } else if let Err(reason) = self.timing_gate(tick, role, from, to) {
                self.diagnostics.push(reason);
                *wanted.get_mut(role) = from;
            }
        }
        // A paired request cannot become donor-only removal if its receiver failed a gate.
        for (receiver, donor) in [(Role::Prefill, Role::Decode), (Role::Decode, Role::Prefill)] {
            if requested.get(receiver) > base.get(receiver)
                && wanted.get(receiver) == base.get(receiver)
                && requested.get(donor) < base.get(donor)
            {
                *wanted.get_mut(donor) = *base.get(donor);
            }
        }
        wanted
    }

    fn action_gate(
        &self,
        tick: &Tick<'_>,
        role: Role,
        from: u32,
        to: u32,
    ) -> Result<(), BlockReason> {
        tick.evidence.gate(role, to > from)?;
        let pool = &self.rollout;
        if *pool.observed_units.get(role) != from
            || *pool.effective_units.get(role) != from
            || tick.evidence.unsettled(role)
            || pool
                .desired_units
                .get(role)
                .is_some_and(|d| d != *pool.ready_units.get(role))
        {
            return Err(BlockReason::RolloutInFlight(role));
        }
        if to < from {
            // A donor cannot subsidize a second change while a platform
            // adjustment is unmaterialized, even in an otherwise idle window.
            for peer in ROLES {
                if tick.evidence.unsettled(peer)
                    || pool
                        .desired_units
                        .get(peer)
                        .is_some_and(|d| d != *pool.ready_units.get(peer))
                {
                    return Err(BlockReason::RolloutInFlight(peer));
                }
            }
            if !self.policy.bounds.drain_supported {
                return Err(BlockReason::DrainUnsupported(role));
            }
        }
        Ok(())
    }

    fn timing_gate(
        &mut self,
        tick: &Tick<'_>,
        role: Role,
        from: u32,
        to: u32,
    ) -> Result<(), BlockReason> {
        let timing = self.policy.bounds.timing.get(role);
        let timing = if to > from { timing.up } else { timing.down };
        let stabilization = timing.stabilization_ms.unwrap_or(if to > from {
            0
        } else {
            self.policy.bounds.settle_ms
        });
        if self.active.is_none()
            && self
                .last_change_ms
                .get(role)
                .is_some_and(|at| tick.now - at < timing.cooldown_ms)
        {
            *self.qualifying.get_mut(role) = None;
            return Err(BlockReason::Cooldown(role));
        }
        let run = self.qualifying.get_mut(role);
        let until = tick
            .evidence
            .valid_until(role, to > from)
            .min(tick.platform_deadline.unwrap_or(u64::MAX));
        if tick.new_window {
            let since_ms = run
                .filter(|r| r.base == from && r.target == to && tick.now < r.evidence_until_ms)
                .map_or(tick.now, |r| r.since_ms);
            *run = Some(QualifyingRun {
                base: from,
                target: to,
                since_ms,
                evidence_until_ms: until,
            });
        }
        if stabilization > 0
            && !run.is_some_and(|r| {
                r.base == from
                    && r.target == to
                    && tick.now < r.evidence_until_ms
                    && tick.now - r.since_ms >= stabilization
                    && (tick.new_window
                        || self
                            .last
                            .as_ref()
                            .is_some_and(|last| matches!(last.decision, Decision::Recommend(_))))
            })
        {
            return Err(BlockReason::Stabilizing(role));
        }
        Ok(())
    }

    fn grant(&mut self, tick: &Tick<'_>, base: ByRole<u32>, target: ByRole<u32>) -> Decision {
        let mut until = tick
            .now
            .saturating_add(self.policy.bounds.intent_ttl_ms)
            .min(tick.platform_deadline.unwrap_or(u64::MAX));
        for role in ROLES {
            if target.get(role) != base.get(role) {
                until = until.min(
                    tick.evidence
                        .valid_until(role, target.get(role) > base.get(role)),
                );
            }
        }
        if until <= tick.now {
            return self.block(BlockReason::AwaitingObservation);
        }
        if let Some(active) = &mut self.active {
            if active.target_units != target {
                return self.block(BlockReason::ActiveIntent);
            }
            if tick.new_window {
                active.valid_until_ms = until;
                active.basis = tick.snapshot.key.clone();
            } else {
                active.valid_until_ms = active.valid_until_ms.min(until);
            }
            return Decision::Recommend(active.clone());
        }
        if !tick.new_window {
            return self.block(BlockReason::AwaitingObservation);
        }
        let Some(sequence) = self.sequence.checked_add(1) else {
            return self.block(BlockReason::InvalidSnapshot);
        };
        self.sequence = sequence;
        let intent = Intent {
            intent_id: intent_id(self.epoch, &self.policy.id, sequence),
            sequence,
            basis: tick.snapshot.key.clone(),
            base_units: base,
            target_units: target,
            issued_at_ms: tick.now,
            valid_until_ms: until,
        };
        self.mark_change(base, target, tick.now);
        self.active = Some(intent.clone());
        Decision::Recommend(intent)
    }

    fn mark_change(&mut self, base: ByRole<u32>, target: ByRole<u32>, now: u64) {
        for role in ROLES {
            if base.get(role) != target.get(role) {
                *self.last_change_ms.get_mut(role) = Some(now);
            }
        }
    }

    fn hold_or_block(&self) -> Decision {
        self.diagnostics
            .first()
            .copied()
            .map_or(Decision::Hold, Decision::Blocked)
    }

    fn block(&mut self, reason: BlockReason) -> Decision {
        self.diagnostics.push(reason);
        Decision::Blocked(reason)
    }
}

/// During platform scale-down the desired pair understates paid occupancy.
/// Charge those GPUs until the donor actually disappears.
fn budget_during_rollout(
    bounds: &ControllerBounds,
    observed: ByRole<u32>,
    base: ByRole<u32>,
) -> Result<Cow<'_, ControllerBounds>, BlockReason> {
    let Some(gpu) = &bounds.gpu_budget else {
        return Ok(Cow::Borrowed(bounds));
    };
    let occupied: u128 = ROLES
        .iter()
        .map(|&r| {
            u128::from(observed.get(r).saturating_sub(*base.get(r)))
                * u128::from(gpu.gpus_per_unit.get(r).get())
        })
        .sum();
    if occupied == 0 {
        return Ok(Cow::Borrowed(bounds));
    }
    let mut adjusted = bounds.clone();
    let adjusted_gpu = adjusted.gpu_budget.as_mut().expect("configured GPU budget");
    adjusted_gpu.max_total_gpus = u128::from(gpu.max_total_gpus)
        .checked_sub(occupied)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or(BlockReason::GpuBudget)?;
    Ok(Cow::Owned(adjusted))
}

fn intent_id(epoch: Uuid, scope: &str, sequence: u64) -> Uuid {
    let digest = Sha256::new()
        .chain_update(epoch.as_bytes())
        .chain_update(scope.as_bytes())
        .chain_update(sequence.to_be_bytes())
        .finalize();
    let mut bytes = [0; 16];
    bytes.copy_from_slice(&digest[..16]);
    uuid::Builder::from_bytes(bytes)
        .with_version(uuid::Version::Custom)
        .with_variant(uuid::Variant::RFC4122)
        .into_uuid()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod replay;
