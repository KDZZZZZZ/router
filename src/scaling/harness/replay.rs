use std::sync::Arc;

use super::*;
use crate::scaling::strategy::ReactiveStrategy;

struct Replay {
    harness: ControllerHarness,
    view: Snapshot,
}

impl Replay {
    fn new() -> Self {
        let config = ReactiveConfig {
            capacity: CapacityProfile {
                prefill_tps_capacity: 100.0,
                decode_tps_capacity: 50.0,
                decode_conc_capacity: 10.0,
                target_kv_util: 0.8,
            },
        };
        Self::with_strategy(
            2,
            StrategySpec::Reactive(config),
            Arc::new(ReactiveStrategy::new(config)),
        )
    }

    fn with_strategy(units: usize, spec: StrategySpec, strategy: Arc<dyn ScalingStrategy>) -> Self {
        let mut policy: ScopePolicy = serde_json::from_value(serde_json::json!({
            "id":"chat", "binding":{"model":"org/chat"},
            "bounds":{"drain_supported":true, "settle_ms":1000},
            "observations":{"max_source_age_ms":4000}
        }))
        .unwrap();
        policy.strategy = spec;
        let epoch = uuid::Uuid::from_u128(431);
        let mut view = Snapshot::empty(&policy, epoch, 1000);
        view.key.sequence = 1;
        view.end_ms = 2000;
        view.ingress_observed_at_ms = Some(2000);
        view.membership_observed_at_ms = Some(2000);
        view.ingress.arrivals = 10;
        view.ingress.outcomes.met = 10;
        view.ingress.prefill_offers.exact_requests = 10;
        view.ingress.prefill_offers.exact_prompt_tokens = 150;
        for role in [Role::Prefill, Role::Decode] {
            for i in 0..units {
                let id = format!("{role:?}/{i}");
                let engine = EngineWindow {
                    rank: 0,
                    incarnation: id.clone(),
                    lifecycle: Lifecycle::Routable,
                    telemetry: EngineTelemetry {
                        observed_at_ms: Some(2000),
                        interval_start_ms: Some(1000),
                        metrics_status: MetricsStatus::Observed,
                        interval_status: IntervalStatus::Observed,
                        process_started: Some(10.0),
                        running: Some(7),
                        waiting_total: Some(0),
                        waiting_capacity: Some(0),
                        kv_used_fraction: Some(0.5),
                        token_deltas: Some(TokenDeltas {
                            prompt_total_delta: Some(75),
                            prompt_cached_delta: Some(0),
                            generation_delta: Some(15),
                            finished_requests_delta: Some(5),
                            ..Default::default()
                        }),
                        native_itl: Some(NativeHistogram {
                            upper_bounds_seconds: vec![0.02],
                            counts: vec![10, 0],
                        }),
                    },
                };
                view.units.push(UnitWindow {
                    id,
                    role,
                    engines: vec![engine],
                });
            }
        }
        Self {
            harness: ControllerHarness::new(Arc::new(policy), epoch, strategy),
            view,
        }
    }

    fn signals(&mut self, role: Role) -> impl Iterator<Item = &mut EngineTelemetry> {
        self.view
            .units
            .iter_mut()
            .filter(move |u| u.role == role)
            .map(|u| &mut u.engines[0].telemetry)
    }

    fn prefill_deltas(&mut self) -> impl Iterator<Item = &mut TokenDeltas> {
        self.signals(Role::Prefill)
            .map(|sample| sample.token_deltas.as_mut().unwrap())
    }

    fn evaluate(&mut self) -> Evaluation {
        self.harness.evaluate(&self.view, self.view.end_ms)
    }

    fn targets(&mut self) -> (Option<u32>, Option<u32>) {
        let roles = self.evaluate().recommendation;
        (
            roles.prefill.recommendation.target_units,
            roles.decode.recommendation.target_units,
        )
    }

    fn advance(&mut self) {
        self.view.start_ms = self.view.end_ms;
        self.view.end_ms += 1000;
        self.view.key.sequence += 1;
        self.view.membership_observed_at_ms = Some(self.view.end_ms);
        self.view.ingress_observed_at_ms = Some(self.view.end_ms);
        for unit in &mut self.view.units {
            let t = &mut unit.engines[0].telemetry;
            t.observed_at_ms = Some(self.view.end_ms);
            t.interval_start_ms = Some(self.view.start_ms);
        }
    }
}

#[test]
fn uncached_prefill_surge_grows_only_prefill_and_unapplied_target_does_not_ratchet() {
    let mut r = Replay::new();
    r.view.ingress.prefill_offers.exact_prompt_tokens = 800;
    for delta in r.prefill_deltas() {
        delta.prompt_cached_delta = Some(74);
    }
    assert_eq!(r.targets().0, None);
    r.advance();
    for delta in r.prefill_deltas() {
        delta.prompt_cached_delta = Some(0);
    }
    for _ in 0..2 {
        assert_eq!(r.targets(), (Some(3), None));
        r.advance();
    }
}

#[test]
fn pure_text_offers_use_completed_prefill_lengths_but_mixed_cohorts_cannot() {
    let mut r = Replay::new();
    let offers = &mut r.view.ingress.prefill_offers;
    offers.exact_requests = 0;
    offers.exact_prompt_tokens = 0;
    offers.pure_text_requests = 30;
    r.view.ingress.arrivals = 30;
    assert_eq!(r.targets().0, Some(3));
    r.advance();
    r.view.unattributed_capacity_pressure = true;
    assert_eq!(r.targets().0, None);
    r.advance();
    r.view.unattributed_capacity_pressure = false;
    for delta in r.prefill_deltas() {
        delta.finished_requests_delta = Some(20);
    }
    assert_eq!(r.targets().0, None); // More worker completions than this known cohort supplied.
    r.advance();
    for delta in r.prefill_deltas() {
        delta.finished_requests_delta = Some(5);
    }
    r.view.ingress.prefill_offers.non_text_carry = true;
    assert_eq!(r.targets().0, None);
    r.advance();
    r.view.ingress.prefill_offers.non_text_carry = false;
    r.view.ingress.prefill_offers.unknown_requests = 1;
    assert_eq!(r.targets().0, None);
}

#[test]
fn independent_decode_pressure_from_concurrency_kv_itl_or_output_demand() {
    for input in ["concurrency", "kv", "itl", "output"] {
        let mut r = Replay::new();
        for sample in r.signals(Role::Decode) {
            match input {
                "concurrency" => sample.running = Some(15),
                "kv" => sample.kv_used_fraction = Some(0.95),
                "itl" => {
                    sample.running = None;
                    sample.waiting_total = None;
                    sample.kv_used_fraction = None;
                    sample.token_deltas = None;
                    sample.native_itl.as_mut().unwrap().upper_bounds_seconds = vec![0.25];
                }
                _ => sample.token_deltas.as_mut().unwrap().generation_delta = Some(100),
            }
        }
        assert_eq!(r.targets(), (None, Some(3)), "{input}");
    }
}

fn low_decode(r: &mut Replay, kv: f64) {
    for t in r.signals(Role::Decode) {
        t.running = Some(1);
        t.kv_used_fraction = Some(kv);
    }
}

#[test]
fn decode_shrink_requires_projected_kv_headroom_and_consecutive_fresh_windows() {
    let mut r = Replay::new();
    low_decode(&mut r, 0.5); // 0.5 * 2 / 1 exceeds the calibrated 0.8.
    for _ in 0..2 {
        assert_eq!(r.targets().1, None);
        r.advance();
    }
    low_decode(&mut r, 0.2);
    assert_eq!(r.targets().1, None);
    r.advance();
    let decision = r.evaluate().recommendation.decode;
    assert_eq!(decision.recommendation.target_units, Some(1));
    let expiry = decision.valid_until_ms.unwrap();
    assert_eq!(decision.at(expiry).recommendation.target_units, None);
    r.advance();
    r.view.ingress.stage_reservations_now.decode = 1;
    assert_eq!(r.targets().1, None);
}

struct FixedTargets;

impl ScalingStrategy for FixedTargets {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> ByRole<RoleRecommendation> {
        ByRole {
            prefill: RoleRecommendation {
                target_units: Some(8),
                reason: Reason::Demand,
            },
            decode: RoleRecommendation {
                target_units: Some(1),
                reason: Reason::Headroom,
            },
        }
    }
}

#[test]
fn injected_strategy_grows_and_shrinks_with_observe_only_policy() {
    let mut r = Replay::with_strategy(4, StrategySpec::default(), Arc::new(FixedTargets));
    assert_eq!(r.targets(), (Some(5), None));
    r.advance();
    assert_eq!(r.targets(), (Some(5), Some(3)));

    Arc::make_mut(&mut r.harness.policy).bounds.max_step_down = 2;
    r.advance();
    assert_eq!(r.targets().1, None);
    r.advance();
    assert_eq!(r.targets().1, Some(2));
}

#[test]
fn static_pairs_and_failed_rank_samples_fence_injected_strategies() {
    let mut r = Replay::with_strategy(2, StrategySpec::default(), Arc::new(FixedTargets));
    r.view.static_pairs_configured = true;
    assert_eq!(
        r.evaluate().recommendation.decode.recommendation.reason,
        Reason::Blocked(BlockReason::PairReachabilityUnknown)
    );
    r.advance();
    r.view.static_pairs_configured = false;
    r.signals(Role::Decode).next().unwrap().interval_start_ms = None;
    assert_eq!(
        r.evaluate().recommendation.decode.recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
    r.advance();
    r.signals(Role::Decode).next().unwrap().observed_at_ms = None;
    assert_eq!(
        r.evaluate().recommendation.decode.recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
    r.advance();
    r.signals(Role::Decode).next().unwrap().process_started = None;
    assert_eq!(
        r.evaluate().recommendation.decode.recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientHeadroom)
    );
}

#[test]
fn pressure_must_persist_and_slow_ttft_alone_cannot_grow_prefill() {
    let mut r = Replay::new();
    r.view.ingress.first_output.record(1500);
    assert_eq!(r.targets().0, None);
    r.advance();
    r.view.ingress.first_output = HistogramBins::new(1000);
    r.signals(Role::Prefill).next().unwrap().waiting_capacity = Some(1);
    assert_eq!(r.targets().0, None);
    // Re-reading the same measurement is not a second pressure window.
    assert_eq!(r.targets().0, None);
    r.advance();
    assert_eq!(r.targets().0, Some(3));
    r.advance();
    r.view.ingress.first_output.record(1500);
    assert_eq!(
        r.evaluate().recommendation.prefill.recommendation.reason,
        Reason::TtftBurn
    );
}

#[test]
fn restart_resets_the_shrink_streak_and_missing_itl_withdraws_a_target() {
    let mut r = Replay::new();
    low_decode(&mut r, 0.2);
    assert_eq!(r.targets().1, None);
    r.advance();
    r.signals(Role::Decode).next().unwrap().process_started = Some(11.0);
    assert_eq!(r.targets().1, None);
    r.advance();
    assert_eq!(r.targets().1, Some(1));
    r.advance();
    let cut = r.view.start_ms;
    let older = r.signals(Role::Decode).next().unwrap();
    older.interval_start_ms = Some(cut - 1000);
    older.observed_at_ms = Some(cut);
    assert_eq!(r.targets().1, None); // A previous interval cannot sustain this window's headroom.
    r.advance();
    r.signals(Role::Decode).next().unwrap().native_itl = None;
    assert_eq!(r.targets().1, None);
}

#[test]
fn expiry_uses_the_oldest_required_receipt_and_observation_tracks_actual_changes() {
    let mut r = Replay::new();
    r.view.ingress.prefill_offers.exact_prompt_tokens = 800;
    r.view.pod_source.configured = true;
    r.view.pod_source.synced = true;
    r.view.pod_source.observed_at_ms = Some(500);
    let result = r.evaluate();
    assert!(result.observed.prefill.last_change.is_none());
    assert_eq!(result.recommendation.prefill.valid_until_ms, Some(4500));
    let expired = result.recommendation.prefill.at(4500);
    assert_eq!(
        expired.recommendation.reason,
        Reason::Blocked(BlockReason::Expired)
    );
    r.advance();
    r.view.units.remove(0);
    let seen = r.evaluate().observed.prefill;
    assert_eq!((seen.inventory_units, seen.routable_units), (1, 1));
    assert_eq!(seen.last_change.unwrap().previous_inventory_units, 2);
    assert_eq!(seen.last_change.unwrap().observed_at_ms, r.view.end_ms);
}

#[test]
fn only_confirmed_idle_can_shrink_without_a_drain() {
    let mut r = Replay::new();
    Arc::make_mut(&mut r.harness.policy).bounds.drain_supported = false;
    low_decode(&mut r, 0.2);
    assert_eq!(
        r.evaluate().recommendation.decode.recommendation.reason,
        Reason::Blocked(BlockReason::DrainUnsupported)
    );
    r.view.ingress = IngressWindow::empty(r.harness.policy.slo);
    for unit in &mut r.view.units {
        let t = &mut unit.engines[0].telemetry;
        t.running = Some(0);
        t.native_itl.as_mut().unwrap().counts.fill(0);
        t.token_deltas = Some(TokenDeltas {
            prompt_total_delta: Some(0),
            prompt_cached_delta: Some(0),
            generation_delta: Some(0),
            finished_requests_delta: Some(0),
            ..Default::default()
        });
    }
    r.advance();
    assert_eq!(r.targets(), (None, None));
    r.advance();
    assert_eq!(r.targets(), (Some(1), Some(1)));
}
