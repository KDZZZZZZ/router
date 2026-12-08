use super::*;
use crate::scaling::contract::{ActuatorFeedback, ActuatorStatus, DirectionTiming};

#[test]
fn a_lease_renews_in_place_only_on_a_new_warranted_observation() {
    let mut r = Replay::new(independent(1, 0), |p| p.bounds.intent_ttl_ms = 20);
    let original = recommended(r.evaluate());
    assert_eq!(original.sequence, 1);
    assert_eq!(original.base_units, pair(4, 4));
    assert_eq!(original.target_units, pair(5, 4));
    assert_eq!(original.valid_until_ms - original.issued_at_ms, 20);
    assert_eq!(recommended(r.evaluate()), original);
    r.clock.advance(5);
    assert_eq!(recommended(r.evaluate()), original);

    r.advance(4);
    let renewed = recommended(r.evaluate());
    assert_eq!(renewed.intent_id, original.intent_id);
    assert_eq!(renewed.sequence, original.sequence);
    assert_eq!(renewed.issued_at_ms, original.issued_at_ms);
    assert_eq!(renewed.valid_until_ms, r.clock.now_ms() + 20);
    assert_eq!(renewed.basis, r.snapshot.key);
    assert!(renewed.is_valid_at(renewed.valid_until_ms - 1));
    assert!(!renewed.is_valid_at(renewed.valid_until_ms));

    // Both leaf sources can fail while the inventory still reports four units.
    r.advance(2);
    r.snapshot.ingress_observed_at_ms = None;
    for u in &mut r.snapshot.units {
        for e in &mut u.engines {
            e.telemetry.observed_at_ms = None;
        }
    }
    assert!(matches!(r.evaluate(), Decision::Blocked(_)));
    assert_eq!(
        r.harness.active_intent().unwrap().valid_until_ms,
        renewed.valid_until_ms
    );
    r.clock.advance(20);
    assert!(matches!(r.evaluate(), Decision::Blocked(_)));
    assert!(r.harness.active_intent().is_none());
}

#[test]
fn an_active_pair_fences_reversal_and_clears_at_observed_settlement() {
    let mut r = Replay::new(independent(1, 0), |_| {});
    let original = recommended(r.evaluate());
    r.advance(5);
    r.set_proposal(independent(0, 0));
    assert_eq!(r.evaluate(), Decision::Hold);
    assert_eq!(
        r.harness.active_intent().unwrap().intent_id,
        original.intent_id
    );
    r.advance(5);
    r.set_proposal(independent(-1, 0));
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::ActiveIntent));
    r.advance(5);
    r.set_ready(5, 4);
    assert_eq!(r.evaluate(), Decision::Hold);
    assert!(r.harness.active_intent().is_none());
    r.advance(5);
    let reverse = recommended(r.evaluate());
    assert_eq!(reverse.base_units, pair(5, 4));
    assert_eq!(reverse.target_units, pair(4, 4));
    assert_eq!(reverse.sequence, original.sequence + 1);
    assert_ne!(reverse.intent_id, original.intent_id);
}

#[test]
fn stabilization_needs_consecutive_qualified_windows_and_cooldowns_are_directional() {
    let mut r = Replay::new(independent(1, 0), |p| {
        p.bounds.timing.prefill.up.stabilization_ms = Some(20);
        p.bounds.timing.prefill.down = DirectionTiming {
            stabilization_ms: Some(10),
            cooldown_ms: 30,
        };
    });
    let stabilizing = Decision::Blocked(BlockReason::Stabilizing(Role::Prefill));
    assert_eq!(r.evaluate(), stabilizing);
    r.advance(12);
    r.set_proposal(independent(0, 0));
    assert_eq!(r.evaluate(), Decision::Hold);
    r.advance(1);
    r.set_proposal(independent(1, 0));
    assert_eq!(r.evaluate(), stabilizing);
    r.advance(19);
    assert_eq!(r.evaluate(), stabilizing);
    r.advance(1);
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 4));
    r.advance(1);
    r.set_ready(5, 4);
    assert_eq!(r.evaluate(), Decision::Hold);
    r.set_proposal(independent(-1, 0));
    r.advance(29);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::Cooldown(Role::Prefill))
    );
    r.advance(1);
    assert_eq!(r.evaluate(), stabilizing);
    r.advance(10);
    assert_eq!(recommended(r.evaluate()).target_units, pair(4, 4));
}

#[test]
fn missing_windows_do_not_accrue_stabilization_and_one_snapshot_cannot_issue_twice() {
    let mut r = Replay::new(independent(0, 1), |p| {
        p.bounds.timing.decode.up.stabilization_ms = Some(10);
        p.bounds.intent_ttl_ms = 5;
    });
    let waiting = Decision::Blocked(BlockReason::Stabilizing(Role::Decode));
    assert_eq!(r.evaluate(), waiting);
    r.clock.advance(11);
    assert_eq!(r.evaluate(), waiting);
    r.advance(1);
    r.snapshot.key.sequence += 1; // skipped an observation
    assert_eq!(r.evaluate(), waiting);
    r.advance(10);
    let intent = recommended(r.evaluate());
    r.clock.advance(5);
    assert!(!intent.is_valid_at(r.clock.now_ms()));
    assert!(matches!(r.evaluate(), Decision::Blocked(_)));
    assert!(r.harness.active_intent().is_none());
}

#[test]
fn actuator_failure_and_conflict_are_idempotent_and_fenced_by_epoch_and_intent() {
    for status in [ActuatorStatus::Failed, ActuatorStatus::Conflict] {
        let mut r = Replay::new(independent(1, 0), |p| p.bounds.error_backoff_ms = 20);
        let original = recommended(r.evaluate());
        r.advance(5);
        let report = ActuatorFeedback {
            router_epoch: original.basis.router_epoch,
            intent_id: original.intent_id,
            sequence: original.sequence,
            observed_at_ms: r.clock.now_ms(),
            status,
        };
        let mut foreign = report.clone();
        foreign.router_epoch = Uuid::from_u128(report.router_epoch.as_u128() ^ 1);
        r.input.feedback = Some(foreign);
        assert_eq!(recommended(r.evaluate()).intent_id, original.intent_id);
        r.input.feedback = Some(ActuatorFeedback {
            sequence: original.sequence + 1,
            ..report.clone()
        });
        assert_eq!(recommended(r.evaluate()).intent_id, original.intent_id);
        r.input.feedback = Some(report);
        assert_eq!(
            r.evaluate(),
            Decision::Blocked(BlockReason::ActuatorBackoff)
        );
        assert!(r.harness.active_intent().is_none());
        r.advance(19);
        assert_eq!(
            r.evaluate(),
            Decision::Blocked(BlockReason::ActuatorBackoff)
        );
        r.advance(1);
        let next = recommended(r.evaluate());
        assert_eq!(next.sequence, original.sequence + 1);
        r.advance(1);
        // A retained failure receipt for the preceding intent is inert.
        assert_eq!(recommended(r.evaluate()).intent_id, next.intent_id);
    }
}

#[test]
fn future_regressed_or_foreign_snapshots_cannot_replace_an_epoch_lease() {
    let mut r = Replay::new(independent(0, 1), |_| {});
    let original = recommended(r.evaluate());
    let basis = original.basis.clone();
    r.snapshot.key.router_epoch = Uuid::from_u128(basis.router_epoch.as_u128() ^ 1);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::InvalidSnapshot)
    );
    r.snapshot.key = basis.clone();
    r.snapshot.key.scope.push('x');
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::InvalidSnapshot)
    );
    r.snapshot.key = basis.clone();
    r.snapshot.key.sequence -= 1;
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::InvalidSnapshot)
    );
    r.snapshot.key = basis;
    r.snapshot.end_ms += 1;
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::InvalidSnapshot)
    );
    r.snapshot.end_ms -= 1;
    assert_eq!(recommended(r.evaluate()), original);
}

#[test]
fn expiring_required_receipts_cannot_bridge_a_down_stabilization_window() {
    let mut r = Replay::new(independent(-1, 0), |p| p.bounds.settle_ms = 60);
    r.idle();
    for u in r.units(Role::Prefill) {
        for e in &mut u.engines {
            e.telemetry.observed_at_ms = Some(1);
        }
    }
    let stabilizing = Decision::Blocked(BlockReason::Stabilizing(Role::Prefill));
    assert_eq!(r.evaluate(), stabilizing);
    r.advance(65); // Previous telemetry expired at 102, before this fresh scrape.
    assert_eq!(r.evaluate(), stabilizing);
    r.advance(60);
    assert_eq!(recommended(r.evaluate()).target_units, pair(3, 4));
}

#[test]
fn a_withdrawn_shrink_must_stabilize_again_before_renewal() {
    let mut r = Replay::new(independent(-1, 0), |p| {
        p.bounds.settle_ms = 20;
        p.bounds.intent_ttl_ms = 95;
    });
    r.idle();
    let waiting = Decision::Blocked(BlockReason::Stabilizing(Role::Prefill));
    assert_eq!(r.evaluate(), waiting);
    r.advance(20);
    let initial = recommended(r.evaluate());
    r.advance(1);
    r.units(Role::Decode).next().unwrap().engines[0]
        .telemetry
        .running = Some(1);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::IdleUnconfirmed)
    );
    r.advance(1);
    r.units(Role::Decode).next().unwrap().engines[0]
        .telemetry
        .running = Some(0);
    assert_eq!(r.evaluate(), waiting);
    assert_eq!(
        r.harness.active_intent().unwrap().valid_until_ms,
        initial.valid_until_ms
    );
    r.clock.advance(20);
    assert_eq!(r.evaluate(), waiting);
    r.advance(1);
    let renewed = recommended(r.evaluate());
    assert_eq!(renewed.intent_id, initial.intent_id);
    assert!(renewed.valid_until_ms > initial.valid_until_ms);
}

#[test]
fn absolute_targets_preserve_the_other_roles_independently_timestamped_desire() {
    let mut r = Replay::new(independent(0, 0), |_| {});
    r.input.platform = Some(PlatformObservation {
        desired_units: pair(None, Some(6)),
        observed_at_ms: 100,
    });
    assert_eq!(r.evaluate(), Decision::Hold);
    r.advance(30);
    r.input.platform = Some(PlatformObservation {
        desired_units: pair(Some(4), None),
        observed_at_ms: 130,
    });
    r.set_proposal(independent(1, 0));
    let intent = recommended(r.evaluate());
    assert_eq!(intent.base_units, pair(4, 6));
    assert_eq!(intent.target_units, pair(5, 6));
    assert_eq!(r.harness.rollout().effective_units, pair(5, 6));
    assert!(intent.valid_until_ms <= 201);
    r.advance(71);
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::StalePlatform(Role::Decode))
    );
    assert_eq!(r.harness.rollout().desired_units, pair(Some(4), Some(6)));
}

#[test]
fn late_failure_cannot_back_off_a_new_intent() {
    let mut r = Replay::new(independent(1, 0), |p| p.bounds.intent_ttl_ms = 10);
    let previous = recommended(r.evaluate());
    r.advance(11);
    r.input.feedback = Some(ActuatorFeedback {
        router_epoch: previous.basis.router_epoch,
        sequence: previous.sequence,
        intent_id: previous.intent_id,
        observed_at_ms: r.clock.now_ms(),
        status: ActuatorStatus::Failed,
    });
    let next = recommended(r.evaluate());
    assert_eq!(next.sequence, previous.sequence + 1);
}

#[test]
fn observed_impaired_capacity_is_charged_once_for_growth_without_a_rollout() {
    let mut r = Replay::new(independent(1, 0), |_| {});
    r.units(Role::Prefill).next().unwrap().engines[0].lifecycle = Lifecycle::Unhealthy;
    let intent = recommended(r.evaluate());
    assert_eq!(r.harness.rollout().ready_units.prefill, 3);
    assert_eq!(r.harness.rollout().observed_units.prefill, 4);
    assert_eq!(intent.base_units, pair(4, 4));
    assert_eq!(intent.target_units, pair(5, 4));
}

#[test]
fn explicit_endpoint_edges_require_a_rule_for_future_counts() {
    use crate::routers::http::pd_types::PdEndpoint;
    let edge = |url: &str| PdEndpoint {
        http_url: url.to_owned(),
        dp_rank: None,
    };
    let pairs = vec![(edge("http://p"), edge("http://d"))];
    let mut r = Replay::new(independent(1, 1), |_| {});
    r.snapshot.allowed_pairs = Some(pairs.clone());
    assert_eq!(r.evaluate(), Decision::Blocked(BlockReason::Topology));
    let mut r = Replay::new(independent(1, 1), |p| {
        p.bounds.topology = Topology::AllowedPairs {
            pairs: vec![pair(4, 4), pair(5, 5)],
        };
    });
    r.snapshot.allowed_pairs = Some(pairs);
    assert_eq!(recommended(r.evaluate()).target_units, pair(5, 5));
}

#[test]
fn replay_identity_is_deterministic_within_an_epoch_and_fenced_across_boots() {
    let mut one = Replay::new(independent(1, 1), |_| {});
    let mut two = Replay::new(independent(1, 1), |_| {});
    let first = recommended(one.evaluate());
    assert_eq!(first, recommended(two.evaluate()));
    let epoch = Uuid::from_u128(first.basis.router_epoch.as_u128() ^ 1);
    two.snapshot.key.router_epoch = epoch;
    two.harness = ControllerHarness::new(
        two.policy.clone(),
        epoch,
        two.clock.clone(),
        two.script.clone(),
    );
    let reboot = recommended(two.evaluate());
    assert_eq!(reboot.sequence, first.sequence);
    assert_ne!(reboot.intent_id, first.intent_id);
    assert_eq!(reboot.basis.router_epoch, epoch);
}

#[test]
fn an_applied_receipt_does_not_prove_that_platform_capacity_is_routable() {
    let mut r = Replay::new(independent(2, 0), |p| p.bounds.max_step_up = 2);
    let intent = recommended(r.evaluate());
    r.advance(10);
    r.platform(6, 4);
    r.input.feedback = Some(ActuatorFeedback {
        router_epoch: intent.basis.router_epoch,
        intent_id: intent.intent_id,
        sequence: intent.sequence,
        status: ActuatorStatus::Applied,
        observed_at_ms: r.clock.now_ms(),
    });
    assert_eq!(
        r.evaluate(),
        Decision::Blocked(BlockReason::RolloutInFlight(Role::Prefill))
    );
    assert_eq!(r.harness.rollout().effective_units, pair(6, 4));
    assert_eq!(r.harness.rollout().ready_units, pair(4, 4));
    assert_eq!(r.harness.active_intent(), Some(&intent));
}
