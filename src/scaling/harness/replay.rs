use std::sync::Arc;

use super::*;
use crate::{
    routers::http::pd_types::{PdEndpoint, PdLoadSample},
    scaling::{membership::ReservationEntry, strategy::ReactiveStrategy},
};

struct Replay {
    harness: ControllerHarness,
    view: Snapshot,
}

impl Replay {
    fn new() -> Self {
        Self::reactive(2)
    }

    fn reactive(units: usize) -> Self {
        let config = ReactiveConfig {
            capacity: CapacityProfile {
                prefill_tps_capacity: 100.0,
                decode_tps_capacity: 50.0,
                decode_conc_capacity: 10.0,
                target_kv_util: 0.8,
            },
        };
        Self::with_strategy(
            units,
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
        view.exclusive = true;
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

    fn reserve(&mut self, role: Role, load: PdLoadSample) {
        *self.view.ingress.stage_reservations_now.get_mut(role) = match role {
            Role::Prefill => load.prefill_requests,
            Role::Decode => load.pending_decode_requests + load.active_decode_requests,
        } as u64;
        self.view.reservations.push(ReservationEntry {
            role,
            endpoint: PdEndpoint {
                http_url: format!("http://{role:?}-0"),
                dp_rank: Some(0),
            },
            load,
        });
    }

    fn evaluate(&mut self) -> Evaluation {
        self.harness.evaluate(&self.view, self.view.end_ms)
    }

    fn decision(&mut self, role: Role) -> RoleDecision {
        *self.evaluate().recommendation.get(role)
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
fn pure_text_offers_use_their_first_completions_in_a_later_window() {
    let mut r = Replay::new();
    r.view.ingress.arrivals = 40;
    r.view.ingress.outcomes.met = 0;
    r.view.ingress.prefill_offers = PrefillOfferWindow {
        pure_text_requests: 40,
        ..Default::default()
    };
    for d in r.prefill_deltas() {
        d.prompt_total_delta = Some(0);
        d.finished_requests_delta = Some(0);
    }
    assert_eq!(
        r.decision(Role::Prefill).recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
    r.advance();
    r.view.ingress.live_start = 40;
    r.view.ingress.arrivals = 0;
    r.view.ingress.prefill_offers = Default::default();
    assert_eq!(
        r.decision(Role::Prefill).recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
    r.advance();
    r.view.ingress.outcomes.met = 2;
    for d in r.prefill_deltas() {
        d.prompt_total_delta = Some(20);
        d.finished_requests_delta = Some(1);
    }
    // The empty middle cut is part of this cohort: 40 * 20 / 3 = 267 tokens/s.
    assert_eq!(r.targets().0, Some(3));
}

#[test]
fn cache_miss_share_uses_only_windows_with_both_prompt_and_compute_counters() {
    let mut r = Replay::new();
    r.view.ingress.prefill_offers.exact_prompt_tokens = 300;
    for d in r.prefill_deltas() {
        d.prompt_total_delta = Some(1000);
        d.prompt_cached_delta = None;
    }
    assert_eq!(
        r.decision(Role::Prefill).recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
    r.advance();
    for d in r.prefill_deltas() {
        d.prompt_total_delta = Some(25);
        d.prompt_cached_delta = Some(0);
    }
    // All 50 measured prompt tokens were cache misses.
    assert_eq!(r.targets().0, Some(3));
}

#[test]
fn prefill_demand_smooths_short_bursts_and_starts_over_after_mixed_offers() {
    let mut r = Replay::new();
    r.view.ingress.prefill_offers.exact_prompt_tokens = 202; // 1.01 times capacity.
    assert_eq!(r.targets().0, None);
    r.view.ingress.prefill_offers.non_text_carry = true;
    for second in 1..=70 {
        r.advance();
        r.view.ingress.prefill_offers.exact_prompt_tokens =
            if second % 10 == 0 { 1000 } else { 100 };
        assert_eq!(
            r.decision(Role::Prefill).recommendation.reason,
            Reason::Hold,
            "second {second}"
        );
    }
    r.advance();
    r.view.ingress.prefill_offers.exact_requests = 9;
    r.view.ingress.prefill_offers.pure_text_requests = 1;
    assert_eq!(
        r.decision(Role::Prefill).recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
    r.advance();
    r.view.ingress.prefill_offers.exact_requests = 10;
    r.view.ingress.prefill_offers.pure_text_requests = 0;
    r.view.ingress.prefill_offers.exact_prompt_tokens = 300;
    assert_eq!(r.targets().0, Some(3));
    r.advance();
    r.view.unattributed_capacity_pressure = true;
    let proposal = r.harness.strategy.propose(&r.view, &r.harness.policy);
    assert_eq!(proposal.prefill.target_units, Some(3));
}

#[test]
fn sparse_bursts_use_sixty_second_growth_while_dense_surges_use_fast_windows() {
    let mut r = Replay::reactive(1);
    r.view.ingress.live_start = 10;
    for t in r.signals(Role::Decode) {
        t.running = Some(1);
        t.kv_used_fraction = Some(0.1);
    }
    // Establish 60s of quiet traffic with 5 completions averaging 360 output tokens each.
    for second in 0..60 {
        r.view.ingress.arrivals = 0;
        r.view.ingress.outcomes.met = u64::from(second < 5);
        r.view.ingress.prefill_offers.exact_requests = 0;
        r.view.ingress.prefill_offers.exact_prompt_tokens = 0;
        for t in r.signals(Role::Prefill) {
            t.token_deltas.as_mut().unwrap().prompt_total_delta = Some(0);
        }
        for t in r.signals(Role::Decode) {
            let d = t.token_deltas.as_mut().unwrap();
            d.generation_delta = Some(30);
            d.finished_requests_delta = Some(u64::from(second < 5));
        }
        assert_eq!(r.targets(), (None, None), "warmup second {second}");
        r.advance();
    }
    // Two sparse requests in 10s/15s (< 5) exceed the short-window thresholds (300 > 110 and
    // 48 > 42.5) but fall back to 60s, avoiding false growth on both roles.
    for burst in 0..2 {
        r.view.ingress.arrivals = 1;
        r.view.ingress.outcomes.met = 0;
        r.view.ingress.prefill_offers.exact_requests = 1;
        r.view.ingress.prefill_offers.exact_prompt_tokens = 1_500;
        for t in r.signals(Role::Prefill) {
            t.token_deltas.as_mut().unwrap().prompt_total_delta = Some(100);
        }
        for t in r.signals(Role::Decode) {
            let d = t.token_deltas.as_mut().unwrap();
            d.generation_delta = Some(10);
            d.finished_requests_delta = Some(0);
        }
        assert_eq!(r.targets(), (None, None), "sparse burst {burst}");
        r.advance();
    }
    // Reaching >= 5 requests inside 10s/15s activates fast growth on both roles.
    r.view.ingress.arrivals = 5;
    r.view.ingress.prefill_offers.exact_requests = 5;
    r.view.ingress.prefill_offers.exact_prompt_tokens = 1_500;
    assert_eq!(r.targets(), (Some(2), Some(2)));
}

#[test]
fn stale_ingress_cannot_lend_demand_to_a_fresh_window() {
    let mut r = Replay::new();
    r.view.ingress.prefill_offers.exact_prompt_tokens = 1000;
    r.view.ingress_observed_at_ms = None;
    assert_eq!(
        r.decision(Role::Prefill).recommendation.reason,
        Reason::Blocked(BlockReason::StaleIngress)
    );
    r.advance();
    r.view.ingress.prefill_offers.exact_prompt_tokens = 150;
    assert_eq!(
        r.decision(Role::Prefill).recommendation.reason,
        Reason::Hold
    );
}

#[test]
fn rolling_demand_resets_across_snapshot_and_identity_gaps() {
    for gap in ["sequence", "time", "rewind", "epoch", "scope"] {
        let mut r = Replay::new();
        r.view.ingress.prefill_offers.exact_prompt_tokens = 100;
        assert_eq!(r.targets().0, None);
        r.advance();
        match gap {
            "sequence" => r.view.key.sequence += 1,
            "time" => r.view.start_ms += 1,
            "rewind" => r.view.key.sequence = 0,
            "epoch" => r.view.key.router_epoch = uuid::Uuid::from_u128(432),
            _ => {
                r.view.key.scope.push_str("-new");
                Arc::make_mut(&mut r.harness.policy).id = r.view.key.scope.clone();
            }
        }
        r.view.ingress.prefill_offers.exact_prompt_tokens = 280;
        let proposal = r.harness.strategy.propose(&r.view, &r.harness.policy);
        assert_eq!(proposal.prefill.target_units, Some(3), "{gap}");
    }
}

#[test]
fn independent_decode_pressure_from_concurrency_kv_itl_or_output_demand() {
    for input in ["concurrency", "kv", "itl", "output", "streaming"] {
        let mut r = Replay::new();
        if input == "output" {
            r.view.ingress.arrivals = 29; // 29 arrivals * 3 tokens exceed the 85 tokens/s knee.
        }
        for sample in r.signals(Role::Decode) {
            match input {
                "concurrency" => sample.running = Some(9), // 18 running on 20 slots.
                "kv" => sample.kv_used_fraction = Some(0.95),
                "itl" => {
                    sample.running = None;
                    sample.waiting_total = None;
                    sample.kv_used_fraction = None;
                    sample.token_deltas = None;
                    sample.native_itl.as_mut().unwrap().upper_bounds_seconds = vec![0.25];
                }
                "streaming" => {
                    let d = sample.token_deltas.as_mut().unwrap();
                    d.generation_delta = Some(43);
                    d.finished_requests_delta = Some(0);
                }
                _ => {}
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

fn decode_phase(
    r: &mut Replay,
    seconds: u32,
    arrivals: u64,
    tokens_per_engine: u64,
    finished_per_engine: u64,
) -> Option<u32> {
    let mut finished = 0;
    for t in r.signals(Role::Decode) {
        let d = t.token_deltas.as_mut().unwrap();
        d.generation_delta = Some(tokens_per_engine);
        d.finished_requests_delta = Some(finished_per_engine);
        finished += finished_per_engine;
    }
    r.view.ingress.arrivals = arrivals;
    r.view.ingress.prefill_offers.exact_requests = arrivals;
    r.view.ingress.outcomes.met = finished;
    let mut target = None;
    for _ in 0..seconds {
        target = r.decision(Role::Decode).recommendation.target_units;
        let live_end = r.view.ingress.live_end();
        r.advance();
        r.view.ingress.live_start = live_end;
    }
    target
}

#[test]
fn decode_demand_uses_shorter_rates_for_growth_than_removal() {
    for (signal, quiet, busy) in [
        ("arrivals", (2, 10, 1), (16, 10, 1)),
        ("generation", (0, 0, 0), (0, 80, 0)),
    ] {
        let mut r = Replay::new();
        low_decode(&mut r, 0.2);
        r.view.ingress.live_start = 2;
        // Each 15-second spike reaches 160 tokens/s. Its 60-second average
        // stays below the two-worker growth threshold and above one worker's removal limit.
        for (seconds, (arrivals, tokens, finished), target) in [
            (45, quiet, Some(1)),
            (15, busy, Some(3)),
            (15, quiet, None),
            (60, quiet, Some(1)),
        ] {
            assert_eq!(
                decode_phase(&mut r, seconds, arrivals, tokens, finished),
                target,
                "{signal}, {seconds}s, {arrivals} arrivals and {tokens} tokens per engine"
            );
        }
    }
}

#[test]
fn decode_output_length_tracks_a_completed_mix_shift_after_twenty_seconds() {
    let mut r = Replay::new();
    low_decode(&mut r, 0.2);
    assert_eq!(decode_phase(&mut r, 40, 10, 10, 5), Some(1)); // Two tokens per completion.
    assert_eq!(decode_phase(&mut r, 19, 5, 20, 1), None);
    // Five arrivals/s averaging 20 tokens demand 100 tokens/s, with only 40 generated/s.
    assert_eq!(decode_phase(&mut r, 1, 5, 20, 1), Some(3));
}

#[test]
fn sustained_decode_capacity_waits_or_rejections_add_one_worker() {
    for rejected in [false, true] {
        let mut r = Replay::new();
        if rejected {
            r.view.ingress.outcomes.met -= 1;
            r.view.ingress.outcomes.capacity_decode = 1;
        } else {
            let t = r.signals(Role::Decode).next().unwrap();
            t.waiting_total = Some(1);
            t.waiting_capacity = Some(1);
        }
        assert_eq!(
            r.decision(Role::Decode).recommendation.reason,
            Reason::Blocked(BlockReason::Stabilizing)
        );
        r.advance();
        let rec = r.decision(Role::Decode).recommendation;
        assert_eq!(
            (rec.target_units, rec.reason),
            (Some(3), Reason::CapacityPressure)
        );
    }
}

#[test]
fn live_drain_stays_stable_through_the_other_roles_rollout_and_pressure() {
    for (target, other) in [(Role::Decode, Role::Prefill), (Role::Prefill, Role::Decode)] {
        let mut r = Replay::new();
        low_decode(&mut r, 0.2);
        for d in r.prefill_deltas() {
            d.prompt_total_delta = Some(30);
        }
        r.view.ingress.prefill_offers.exact_prompt_tokens = 60;
        r.reserve(
            Role::Prefill,
            PdLoadSample {
                prefill_requests: 1,
                ..Default::default()
            },
        );
        r.reserve(
            Role::Decode,
            PdLoadSample {
                pending_decode_requests: 1,
                active_decode_requests: 1,
                ..Default::default()
            },
        );
        assert_eq!(
            r.decision(target).recommendation.reason,
            Reason::Blocked(BlockReason::Stabilizing)
        );

        r.advance();
        let mut starting = r
            .view
            .units
            .iter()
            .find(|u| u.role == other)
            .unwrap()
            .clone();
        starting.id = format!("{other:?}/new");
        starting.engines[0].incarnation = starting.id.clone();
        starting.engines[0].lifecycle = Lifecycle::Starting;
        r.view.units.push(starting);
        let older_start = r.view.start_ms - 1000;
        let peer = r.signals(other).next().unwrap();
        peer.waiting_capacity = Some(1);
        peer.interval_start_ms = Some(older_start);
        let ingress = &mut r.view.ingress;
        ingress.outcomes.met -= 1;
        match other {
            Role::Prefill => {
                ingress.outcomes.capacity_prefill = 1;
                ingress.overdue_first_output_now = 1;
            }
            Role::Decode => {
                ingress.outcomes.capacity_decode = 1;
                ingress.overdue_output_gap_now = 1;
            }
        }
        let decision = r.decision(target);
        assert_eq!(decision.recommendation.target_units, Some(1), "{target:?}");
        assert_eq!(decision.valid_until_ms, Some(r.view.start_ms + 4000));
        r.advance();
        *r.view.ingress.stage_reservations_now.get_mut(other) += 1;
        assert_eq!(
            r.decision(target).recommendation.reason,
            Reason::Blocked(BlockReason::InsufficientHeadroom)
        );
    }
}

#[test]
fn pending_decode_handoffs_count_toward_shrink_headroom_and_growth() {
    let mut r = Replay::new();
    low_decode(&mut r, 0.2);
    r.reserve(
        Role::Decode,
        PdLoadSample {
            pending_decode_requests: 5,
            ..Default::default()
        },
    );
    // Two running plus five pending exceeds the 6.8-request limit for removing a worker.
    assert_eq!(r.decision(Role::Decode).recommendation.reason, Reason::Hold);
    r.advance();
    for t in r.signals(Role::Decode) {
        t.running = Some(0);
        t.kv_used_fraction = Some(0.0);
        t.native_itl.as_mut().unwrap().counts.fill(0);
        t.token_deltas = Some(TokenDeltas {
            generation_delta: Some(0),
            finished_requests_delta: Some(0),
            ..Default::default()
        });
    }
    r.view.reservations[0].load.pending_decode_requests = 23;
    r.view.ingress.stage_reservations_now.decode = 23;
    assert_eq!(r.targets().1, Some(3));
}

#[test]
fn sparse_decode_completions_bound_growth_and_allow_shrink_after_arrivals_stop() {
    let mut r = Replay::new();
    low_decode(&mut r, 0.2);
    Arc::make_mut(&mut r.harness.policy).slo.itl_ms = 50;
    r.view.ingress.live_start = 2;
    for (index, t) in r.signals(Role::Decode).enumerate() {
        // A 31.5 ms P90 fits the 35 ms live removal threshold.
        t.native_itl.as_mut().unwrap().upper_bounds_seconds = vec![0.035];
        t.token_deltas.as_mut().unwrap().finished_requests_delta = Some(u64::from(index == 0));
    }
    let insufficient = Reason::Blocked(BlockReason::InsufficientEvidence);
    assert_eq!(r.decision(Role::Decode).recommendation.reason, insufficient);
    r.view.ingress = IngressWindow::empty(r.harness.policy.slo);
    r.view.ingress.live_start = 2;
    for t in r.signals(Role::Decode) {
        t.token_deltas.as_mut().unwrap().finished_requests_delta = Some(0);
    }
    for _ in 1..60 {
        r.advance();
        assert_eq!(r.decision(Role::Decode).recommendation.reason, insufficient);
    }
    r.advance();
    assert_eq!(
        r.decision(Role::Decode).recommendation.reason,
        Reason::Blocked(BlockReason::Stabilizing)
    );
    r.advance();
    assert_eq!(r.targets().1, Some(1));
}

#[test]
fn decode_output_length_survives_a_new_workers_baseline_scrape() {
    let mut r = Replay::new();
    let mut joining = r.view.units.pop().unwrap();
    assert_eq!(joining.role, Role::Decode);
    r.view.ingress.arrivals = 1;
    r.view.ingress.outcomes.met = 1;
    r.view.ingress.prefill_offers.exact_requests = 1;
    for t in r.signals(Role::Decode) {
        t.token_deltas.as_mut().unwrap().generation_delta = Some(40);
    }
    assert_eq!(r.targets().1, None);

    r.advance();
    for t in r.signals(Role::Decode) {
        t.token_deltas.as_mut().unwrap().finished_requests_delta = Some(0);
    }
    let baseline = &mut joining.engines[0].telemetry;
    baseline.observed_at_ms = Some(r.view.end_ms);
    baseline.interval_start_ms = None;
    baseline.interval_status = IntervalStatus::Baseline;
    baseline.native_itl = None;
    baseline.token_deltas = None;
    r.view.units.push(joining);
    assert_eq!(
        r.decision(Role::Decode).recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );

    r.advance();
    r.view.ingress.arrivals = 100;
    r.view.ingress.outcomes.met = 100;
    r.view.ingress.prefill_offers.exact_requests = 100;
    let observed = r.signals(Role::Decode).next().unwrap().clone();
    for t in r.signals(Role::Decode) {
        *t = observed.clone();
        let d = t.token_deltas.as_mut().unwrap();
        d.generation_delta = Some(1);
        d.finished_requests_delta = Some(0);
    }
    // Two generated tokens/second fit. Only the earlier cohort's output length justifies growth.
    for age_s in 2..300 {
        assert_eq!(r.targets().1, Some(3), "cohort age {age_s} s");
        r.advance();
    }
    assert_eq!(
        r.decision(Role::Decode).recommendation.reason,
        Reason::Blocked(BlockReason::InsufficientEvidence)
    );
}

#[test]
fn decode_itl_pools_bucket_counts_before_estimating_the_quantile() {
    let mut r = Replay::new();
    for (fast, slow, target) in [(100, 0, None), (0, 2, None), (0, 200, Some(3))] {
        for t in r.signals(Role::Decode) {
            t.native_itl = Some(NativeHistogram {
                upper_bounds_seconds: vec![0.02, 0.25],
                counts: vec![fast, slow, 0],
            });
        }
        assert_eq!(r.targets().1, target);
        r.advance();
    }
}

#[test]
fn decode_shrink_requires_projected_kv_headroom_and_consecutive_fresh_windows() {
    let mut r = Replay::new();
    low_decode(&mut r, 0.35); // The projected 0.70 exceeds the 0.60 removal threshold.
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

#[test]
fn decode_shrink_checks_the_hottest_engine_and_live_itl_margin() {
    for (case, max_kv, itl_bucket, target) in [
        ("hot engine", 0.64, 0.02, None),
        ("72 ms ITL", 0.2, 0.08, None),
        ("63 ms ITL", 0.2, 0.07, Some(2)),
    ] {
        let mut r = Replay::reactive(3);
        low_decode(&mut r, 0.2);
        // Even the hot-engine case has only 0.52 projected mean KV after removal.
        r.signals(Role::Decode).next().unwrap().kv_used_fraction = Some(max_kv);
        for t in r.signals(Role::Decode) {
            t.native_itl.as_mut().unwrap().upper_bounds_seconds = vec![itl_bucket];
        }
        r.evaluate();
        r.advance();
        assert_eq!(r.targets().1, target, "{case}");
    }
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
fn losing_exclusive_ownership_withdraws_growth_and_shrink_with_their_baselines() {
    let mut r = Replay::with_strategy(4, StrategySpec::default(), Arc::new(FixedTargets));
    r.evaluate();
    r.advance();
    let approved = r.evaluate();
    for role in [Role::Prefill, Role::Decode] {
        let decision = approved.recommendation.get(role);
        assert_eq!(decision.base_routable, Some(4));
        assert_eq!(
            decision.base_routable,
            Some(approved.observed.get(role).routable_units)
        );
        assert!(decision.recommendation.target_units.is_some());
    }
    for (exclusive, ambiguous) in [(false, false), (true, true)] {
        r.advance();
        r.view.exclusive = exclusive;
        r.view.unattributed_capacity_pressure = ambiguous;
        let evaluation = r.evaluate();
        for role in [Role::Prefill, Role::Decode] {
            let decision = evaluation.recommendation.get(role);
            assert_eq!(decision.recommendation.target_units, None);
            assert_eq!(decision.base_routable, None);
            assert_eq!(decision.valid_until_ms, None);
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
