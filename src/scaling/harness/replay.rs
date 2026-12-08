use std::{num::NonZeroU32, sync::Arc};

use parking_lot::RwLock;
use uuid::Uuid;

use super::ControllerHarness;
use crate::scaling::contract::*;

fn pair<T>(prefill: T, decode: T) -> ByRole<T> {
    ByRole { prefill, decode }
}

fn independent(prefill: i32, decode: i32) -> Proposal {
    let leg = |d| {
        if d == 0 {
            RoleProposal::Hold
        } else {
            RoleProposal::Delta(d)
        }
    };
    Proposal::Independent(pair(leg(prefill), leg(decode)))
}

fn recommended(decision: Decision) -> Intent {
    match decision {
        Decision::Recommend(intent) => intent,
        other => panic!("expected a recommendation, got {other:?}"),
    }
}

struct Scripted(RwLock<Proposal>);

impl ScalingStrategy for Scripted {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> Proposal {
        *self.0.read()
    }
}

struct Replay {
    clock: Arc<FakeClock>,
    policy: Arc<ScopePolicy>,
    script: Arc<Scripted>,
    harness: ControllerHarness,
    snapshot: Snapshot,
    input: ControlInput,
}

impl Replay {
    fn new(proposal: Proposal, configure: impl FnOnce(&mut ScopePolicy)) -> Self {
        let mut policy: ScopePolicy = serde_json::from_value(serde_json::json!({
            "id":"replay", "binding":{"model":"model"},
            "observations":{"max_source_age_ms":100},
            "bounds":{"drain_supported":true,"settle_ms":0}
        }))
        .unwrap();
        configure(&mut policy);
        policy.validate().unwrap();
        let clock = Arc::new(FakeClock::default());
        clock.advance(100);
        let policy = Arc::new(policy);
        let script = Arc::new(Scripted(RwLock::new(proposal)));
        let epoch = Uuid::from_u128(431);
        let harness = ControllerHarness::new(policy.clone(), epoch, clock.clone(), script.clone());
        let mut ingress = IngressWindow::empty(policy.slo);
        ingress.arrivals = 1;
        ingress.outcomes.met = 1;
        let snapshot = Snapshot {
            key: SnapshotKey {
                scope: policy.id.clone(),
                router_epoch: epoch,
                sequence: 1,
            },
            start_ms: 90,
            end_ms: 100,
            ingress,
            ingress_observed_at_ms: Some(100),
            membership_observed_at_ms: Some(100),
            units: Vec::new(),
            reservations: Vec::new(),
            pod_source: Default::default(),
            allowed_pairs: None,
        };
        let mut run = Self {
            clock,
            policy,
            script,
            harness,
            snapshot,
            input: ControlInput::default(),
        };
        run.set_ready(4, 4);
        run
    }

    fn set_proposal(&self, proposal: Proposal) {
        *self.script.0.write() = proposal;
    }

    fn evaluate(&mut self) -> Decision {
        self.harness.evaluate(&self.snapshot, &self.input)
    }

    /// Start the next observed window, preserving the workload and inventory.
    /// Platform reports and feedback retain their independent receipt times.
    fn advance(&mut self, ms: u64) {
        self.clock.advance(ms);
        let view = &mut self.snapshot;
        view.key.sequence += 1;
        view.start_ms = view.end_ms;
        view.end_ms = self.clock.now_ms();
        let now = view.end_ms;
        let refresh = |stamp: &mut Option<u64>| {
            if stamp.is_some() {
                *stamp = Some(now);
            }
        };
        refresh(&mut view.ingress_observed_at_ms);
        refresh(&mut view.membership_observed_at_ms);
        refresh(&mut view.pod_source.observed_at_ms);
        for unit in &mut view.units {
            for engine in &mut unit.engines {
                refresh(&mut engine.telemetry.observed_at_ms);
            }
        }
    }

    fn set_ready(&mut self, prefill: u32, decode: u32) {
        self.snapshot.units.clear();
        for (role, count) in [(Role::Prefill, prefill), (Role::Decode, decode)] {
            let width = self.policy.binding.dp_size.get(role).get() as usize;
            for i in 0..count {
                let id = format!("{role:?}-{i}");
                let engines = (0..width)
                    .map(|rank| EngineWindow {
                        rank,
                        incarnation: format!("{id}/{rank}"),
                        lifecycle: Lifecycle::Routable,
                        telemetry: EngineTelemetry {
                            metrics_status: MetricsStatus::Observed,
                            observed_at_ms: Some(self.clock.now_ms()),
                            running: Some(0),
                            waiting_total: Some(0),
                            waiting_capacity: Some(0),
                            ..Default::default()
                        },
                    })
                    .collect();
                self.snapshot.units.push(UnitWindow { id, role, engines });
            }
        }
    }

    fn units(&mut self, role: Role) -> impl DoubleEndedIterator<Item = &mut UnitWindow> {
        self.snapshot
            .units
            .iter_mut()
            .filter(move |unit| unit.role == role)
    }

    fn platform(&mut self, prefill: u32, decode: u32) {
        self.input.platform = Some(PlatformObservation {
            desired_units: pair(Some(prefill), Some(decode)),
            observed_at_ms: self.clock.now_ms(),
        });
    }

    fn idle(&mut self) {
        self.snapshot.ingress = IngressWindow::empty(self.policy.slo);
    }
}

fn gpu(prefill: u32, decode: u32, min: u64, max: u64) -> GpuBudgetBounds {
    GpuBudgetBounds {
        gpus_per_unit: pair(prefill.try_into().unwrap(), decode.try_into().unwrap()),
        min_total_gpus: min,
        max_total_gpus: max,
    }
}

#[test]
fn scripted_transitions_from_four_by_four_use_absolute_complete_units() {
    for (p, d) in [
        (1, 0),
        (0, 1),
        (1, 1),
        (-1, 0),
        (0, -1),
        (-1, -1),
        (1, -1),
        (-1, 1),
    ] {
        let mut r = Replay::new(independent(p, d), |_| {});
        if (p, d) == (-1, -1) {
            r.idle();
        }
        let intent = recommended(r.evaluate());
        assert_eq!(intent.base_units, pair(4, 4));
        assert_eq!(
            intent.target_units,
            pair(4u32.saturating_add_signed(p), 4u32.saturating_add_signed(d))
        );
        assert_eq!(intent.basis, r.snapshot.key);
        assert!(intent.is_valid_at(r.clock.now_ms()));
    }
}

#[test]
fn insufficient_exposes_the_missing_role_and_does_not_veto_an_independent_action() {
    use RoleProposal::{Delta, Hold, Insufficient};
    let mut r = Replay::new(Proposal::Independent(pair(Hold, Hold)), |_| {});
    assert_eq!(r.evaluate(), Decision::Hold);
    assert!(r.harness.diagnostics().is_empty());
    r.advance(10);
    r.set_proposal(Proposal::Independent(pair(Insufficient, Hold)));
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::InsufficientEvidence(Role::Prefill))
    );
    r.advance(10);
    r.set_proposal(Proposal::Independent(pair(Insufficient, Delta(1))));
    assert_eq!(recommended(r.evaluate()).target_units, pair(4, 5));
    assert!(r
        .harness
        .diagnostics()
        .contains(&BlockReason::InsufficientEvidence(Role::Prefill)));
}

#[test]
fn router_overload_survives_stale_worker_scrapes_but_shrinking_the_donor_does_not() {
    for (receiver, donor, proposal, expected) in [
        (Role::Prefill, Role::Decode, independent(1, -1), pair(5, 4)),
        (Role::Decode, Role::Prefill, independent(-1, 1), pair(4, 5)),
    ] {
        let mut r = Replay::new(proposal, |p| {
            p.observations.min_coverage = 0.5;
        });
        r.advance(110);
        r.advance(1);
        for unit in &mut r.snapshot.units {
            for engine in &mut unit.engines {
                engine.telemetry.observed_at_ms = Some(100);
            }
        }
        // A fresh per-role rejection is sufficient even with zero worker receipts.
        r.snapshot.ingress.outcomes.met = 0;
        match receiver {
            Role::Prefill => r.snapshot.ingress.outcomes.capacity_prefill = 1,
            Role::Decode => r.snapshot.ingress.outcomes.capacity_decode = 1,
        }
        assert_eq!(recommended(r.evaluate()).target_units, expected);
        assert!(r
            .harness
            .diagnostics()
            .contains(&BlockReason::IncompleteTelemetry(donor)));
    }
}

#[test]
fn fresh_worker_demand_can_grow_its_role_at_the_coverage_boundary() {
    for role in [Role::Prefill, Role::Decode] {
        for count in [2usize, 3] {
            let mut r = Replay::new(
                if role == Role::Prefill {
                    independent(1, 0)
                } else {
                    independent(0, 1)
                },
                |p| p.observations.min_coverage = 0.75,
            );
            r.idle();
            r.snapshot.ingress_observed_at_ms = None;
            for (i, unit) in r.units(role).enumerate() {
                let t = &mut unit.engines[0].telemetry;
                t.observed_at_ms = (i < count).then_some(100);
                t.running = Some(u64::from(i == 0));
            }
            if count == 3 {
                assert_eq!(*recommended(r.evaluate()).target_units.get(role), 5);
            } else {
                assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::StaleIngress));
            }
        }
    }
}

#[test]
fn a_missing_dp_rank_blocks_its_role_even_with_high_aggregate_coverage() {
    let mut r = Replay::new(independent(-1, 1), |p| {
        p.binding.dp_size.prefill = NonZeroU32::new(4).unwrap();
        p.observations.min_coverage = 0.75;
    });
    r.units(Role::Prefill).next().unwrap().engines[3].lifecycle = Lifecycle::Missing;
    let summary = r.snapshot.summary(&r.policy.observations);
    assert_eq!(
        (
            summary.units.prefill.complete_units,
            summary.units.prefill.partial_units
        ),
        (3, 1)
    );
    assert_eq!(recommended(r.evaluate()).target_units, pair(4, 5));
    assert!(r
        .harness
        .diagnostics()
        .contains(&BlockReason::PartialUnit(Role::Prefill)));
}

#[test]
fn healthy_membership_alone_cannot_substitute_for_complete_shrink_measurements() {
    let mut r = Replay::new(independent(0, -1), |p| p.observations.min_coverage = 0.5);
    r.units(Role::Decode).next().unwrap().engines[0]
        .telemetry
        .running = None;
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IncompleteTelemetry(Role::Decode))
    );
    r.advance(10);
    let t = &mut r.units(Role::Decode).next().unwrap().engines[0].telemetry;
    t.running = Some(1);
    assert!(t.limits.max_kv_tokens.is_none());
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IncompleteTelemetry(Role::Decode))
    );
    r.advance(10);
    r.set_proposal(independent(1, 0));
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 4));
}

#[test]
fn confirmed_idle_requires_both_pools_and_the_full_router_path() {
    fn idle_fixture() -> Replay {
        let mut r = Replay::new(independent(-1, -1), |p| p.bounds.min_units = pair(3, 3));
        r.idle();
        r
    }
    let mut r = idle_fixture();
    assert_eq!(recommended(r.evaluate()).target_units, pair(3, 3));
    let mut r = idle_fixture();
    r.snapshot.ingress_observed_at_ms = None;
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::StaleIngress));
    let mut r = idle_fixture();
    r.snapshot.ingress.queued_now = 1;
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IdleUnconfirmed)
    );
    let mut r = idle_fixture();
    r.snapshot.ingress.stage_reservations_now.decode = 1;
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IdleUnconfirmed)
    );
    let mut r = idle_fixture();
    r.units(Role::Decode).next().unwrap().engines[0]
        .telemetry
        .running = Some(1);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IdleUnconfirmed)
    );
    let mut r = idle_fixture();
    r.units(Role::Prefill).next().unwrap().engines[0]
        .telemetry
        .waiting_total = Some(1);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IdleUnconfirmed)
    );
    let mut r = idle_fixture();
    r.set_proposal(independent(-1, 0));
    r.units(Role::Decode).next().unwrap().engines[0]
        .telemetry
        .observed_at_ms = None;
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IdleUnconfirmed)
    );
    let mut r = idle_fixture();
    r.set_proposal(independent(1, 0));
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::InsufficientDemand(Role::Prefill))
    );
}

fn add_inflight_prefill(r: &mut Replay) {
    r.set_ready(6, 4);
    for (unit, lifecycle) in r
        .units(Role::Prefill)
        .skip(4)
        .zip([Lifecycle::Pending, Lifecycle::Starting])
    {
        for engine in &mut unit.engines {
            engine.lifecycle = lifecycle;
        }
    }
}

#[test]
fn four_ready_six_desired_fences_reverse_and_duplicate_growth() {
    for proposal in [
        independent(-1, 0),
        independent(2, 0),
        Proposal::JointExact(pair(5, 4)),
    ] {
        let mut r = Replay::new(proposal, |p| p.bounds.max_step_up = 2);
        add_inflight_prefill(&mut r);
        r.platform(6, 4);
        assert_eq!(
            r.evaluate(),
            Decision::Blocked(BlockReason::RolloutInFlight(Role::Prefill))
        );
        assert!(r.harness.active_intent().is_none());
        r.advance(5);
        r.set_proposal(independent(0, 1));
        let intent = recommended(r.evaluate());
        assert_eq!(intent.base_units, pair(6, 4));
        assert_eq!(intent.target_units, pair(6, 5));
    }
}

#[test]
fn an_unexpired_intent_also_fences_an_incomplete_rollout_without_platform_feedback() {
    let mut r = Replay::new(independent(2, 0), |p| p.bounds.max_step_up = 2);
    let first = recommended(r.evaluate());
    assert_eq!(first.target_units, pair(6, 4));
    add_inflight_prefill(&mut r);
    for proposal in [independent(2, 0), independent(-1, 0)] {
        r.set_proposal(proposal);
        r.advance(5);
        assert_eq!(
            r.evaluate(),
            Decision::Blocked(BlockReason::RolloutInFlight(Role::Prefill))
        );
        assert_eq!(r.harness.active_intent(), Some(&first));
    }
    r.set_ready(6, 4);
    r.advance(5);
    assert_eq!(r.evaluate(), Decision::Hold);
    assert!(r.harness.active_intent().is_none());
}

#[test]
fn elastic_budget_publishes_both_independently_qualified_legs() {
    for (proposal, target) in [
        (independent(1, -1), pair(5, 3)),
        (independent(-1, 1), pair(3, 5)),
    ] {
        let mut r = Replay::new(proposal, |p| p.bounds.gpu_budget = Some(gpu(4, 4, 8, 64)));
        let intent = recommended(r.evaluate());
        assert_eq!(intent.base_units, pair(4, 4));
        assert_eq!(intent.target_units, target);
    }
}

#[test]
fn asymmetric_budget_never_releases_a_donor_for_zero_integer_growth() {
    let configure = |p: &mut ScopePolicy| {
        p.bounds.max_step_down = 3;
        p.bounds.gpu_budget = Some(gpu(4, 2, 12, 24));
    };
    let mut r = Replay::new(independent(1, -1), configure);
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::GpuBudget));
    assert!(r.harness.active_intent().is_none());
    r.advance(5);
    r.set_proposal(independent(1, -3));
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 1));
    let mut r = Replay::new(Proposal::JointExact(pair(5, 1)), configure);
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 1));
}

#[test]
fn fixed_gpu_pool_retains_two_decode_units_to_meet_the_floor() {
    let mut r = Replay::new(independent(1, -3), |p| {
        p.bounds.max_step_down = 3;
        p.bounds.gpu_budget = Some(gpu(4, 2, 24, 24));
    });
    let intent = recommended(r.evaluate());
    assert_eq!(intent.base_units, pair(4, 4));
    assert_eq!(intent.target_units, pair(5, 2));
}

#[test]
fn unsupported_drain_blocks_exact_rebalance_but_independent_growth_uses_free_gpus() {
    let configure = |p: &mut ScopePolicy| {
        p.bounds.drain_supported = false;
        p.bounds.gpu_budget = Some(gpu(4, 2, 8, 28));
    };
    let mut r = Replay::new(independent(1, -1), configure);
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 4));
    assert!(r
        .harness
        .diagnostics()
        .contains(&BlockReason::DrainUnsupported(Role::Decode)));
    let mut r = Replay::new(Proposal::JointExact(pair(5, 3)), configure);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::DrainUnsupported(Role::Decode))
    );
    assert!(r.harness.active_intent().is_none());
    r.advance(5);
    r.set_proposal(independent(1, 0));
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 4));
    let mut r = Replay::new(independent(1, -1), |p| {
        configure(p);
        p.bounds.gpu_budget.as_mut().unwrap().max_total_gpus = 24;
    });
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::GpuBudget));
    assert!(r
        .harness
        .diagnostics()
        .contains(&BlockReason::DrainUnsupported(Role::Decode)));
}

#[test]
fn physical_donor_in_flight_still_occupies_gpu_budget_after_platform_reduces_desired() {
    let fixture = |cap| {
        let mut r = Replay::new(independent(1, 0), |p| {
            p.bounds.gpu_budget = Some(gpu(2, 1, 1, cap))
        });
        r.platform(4, 3);
        r.units(Role::Decode).next_back().unwrap().engines[0].lifecycle = Lifecycle::Draining;
        r
    };
    // Desired 4P+3D costs 11 GPUs. The draining fourth D still uses the 12th.
    let mut tight = fixture(13);
    assert_eq!(tight.evaluate(), Decision::Blocked(BlockReason::GpuBudget));
    tight.set_ready(4, 3);
    tight.advance(5);
    assert_eq!(recommended(tight.evaluate()).target_units, pair(5, 3));
    let mut headroom = fixture(14);
    let intent = recommended(headroom.evaluate());
    assert_eq!(intent.base_units, pair(4, 3));
    assert_eq!(intent.target_units, pair(5, 3));
}

#[test]
fn paired_topology_exact_step_and_empty_router_pairs_are_hard_guards() {
    let ratio = |p: &mut ScopePolicy| {
        p.bounds.topology = Topology::FixedRatio {
            ratio: pair(NonZeroU32::MIN, NonZeroU32::MIN),
        };
    };
    let mut r = Replay::new(independent(1, -1), ratio);
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::Topology));
    r.advance(1);
    r.set_proposal(Proposal::JointExact(pair(6, 6)));
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::StepLimit));
    r.advance(1);
    r.set_proposal(independent(2, 2));
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 5));
    let mut r = Replay::new(independent(1, 1), ratio);
    r.snapshot.allowed_pairs = Some(Vec::new());
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::Topology));
}

#[path = "lifecycle_tests.rs"]
mod lifecycle_tests;
