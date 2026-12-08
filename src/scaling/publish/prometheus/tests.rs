use super::*;
use crate::{
    protocols::prometheus_text::for_each_sample,
    scaling::contract::{
        ByRole, EngineTelemetry, EngineWindow, FakeClock, IntervalStatus, Lifecycle, MetricsStatus,
        NativeHistogram, Reason, RoleDecision, RoleRecommendation, TokenDeltas, UnitObservation,
        UnitWindow,
    },
};
use metrics_exporter_prometheus::PrometheusBuilder;
use serde_json::json;

fn policy() -> ScopePolicy {
    serde_json::from_value(json!({"id":"chat","binding":{"model":"org/m"}})).unwrap()
}

fn snapshot(policy: &ScopePolicy) -> Snapshot {
    let mut view = Snapshot::empty(policy, uuid::Uuid::nil(), 0);
    view.key.sequence = 1;
    view.end_ms = 1000;
    view.ingress_observed_at_ms = Some(1000);
    view.membership_observed_at_ms = Some(1000);
    view
}

fn decision(target: u32) -> Evaluation {
    let observed = UnitObservation {
        inventory_units: 2,
        routable_units: 2,
        observed_at_ms: Some(800),
        last_change: None,
    };
    Evaluation {
        recommendation: ByRole {
            prefill: RoleDecision::hold(Reason::ObserveOnly),
            decode: RoleDecision {
                recommendation: RoleRecommendation {
                    target_units: Some(target),
                    reason: Reason::Demand,
                },
                valid_until_ms: Some(1500),
                base_routable: Some(2),
            },
        },
        observed: ByRole {
            prefill: observed,
            decode: observed,
        },
    }
}

fn read(text: &str, name: &str, fields: &[(&str, &str)]) -> f64 {
    let mut result = None;
    for_each_sample(text, |metric, labels, value| {
        if metric == name
            && fields
                .iter()
                .all(|(k, v)| labels.get(*k).is_some_and(|label| label == v))
        {
            assert!(
                result.replace(value.parse().unwrap()).is_none(),
                "duplicate {name} {fields:?}"
            );
        }
    });
    result.unwrap_or_else(|| panic!("missing {name} {fields:?}"))
}

#[test]
fn exclusive_deadline_shadow_hold_and_withdraw_keep_two_fixed_target_series() {
    let recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&recorder, || {
        describe();
        let (clock, policy) = (FakeClock::default(), policy());
        clock.advance(1000);
        let snapshot = snapshot(&policy);
        let fields = [("model", "org/m"), ("role", "decode")];
        let render = || recorder.handle().render();
        let query = |text: &str, now: f64| {
            let count = read(text, TARGET, &fields);
            (count > 0.0 && read(text, DEADLINE, &fields) > now).then_some(count)
        };
        let boot = clock.unix_timestamp_ms(0).unwrap() as f64 / 1000.0;
        for (active, count) in [(true, 3), (true, 4), (false, 7)] {
            publish(&policy, &snapshot, &decision(count), active, &clock);
            let text = render();
            assert_eq!(read(&text, TARGET, &fields), f64::from(count));
            assert_eq!(
                query(&text, boot + 1.499),
                active.then_some(f64::from(count))
            );
            assert_eq!(query(&text, boot + 1.5), None);
            assert_eq!(
                read(&text, FRESH, &[("role", "decode"), ("signal", "actuation")]),
                u8::from(active) as f64
            );
            assert_eq!(text.lines().filter(|l| l.starts_with(TARGET)).count(), 2);
            assert!(!text.contains("units=\""));
            assert!(read(&text, TARGET, &[("role", "prefill")]).is_nan());
        }
        withdraw(&policy);
        assert!(read(&render(), TARGET, &fields).is_nan());
        assert_eq!(read(&render(), DEADLINE, &fields), 0.0);
        clock.advance(500);
        publish(&policy, &snapshot, &decision(4), true, &clock);
        assert_eq!(query(&render(), boot + 1.5), None);
        assert!(read(&render(), TARGET, &fields).is_nan());
    });
}

#[test]
fn ingress_is_route_attributed_and_worker_signals_pool_rank_deltas() {
    let recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&recorder, || {
        describe();
        let (clock, policy) = (FakeClock::default(), policy());
        clock.advance(1000);
        let mut snapshot = snapshot(&policy);
        let route = "/v1/completions";
        let mut ingress = IngressWindow::empty(policy.slo);
        ingress.outcomes.met = 3;
        ingress.outcomes.violated = 1;
        ingress.outcomes.unobservable = 3;
        ingress.queued_now = 2;
        ingress.first_output.record(100);
        ingress.output_gap.record(5);
        snapshot.routes.insert(route, ingress);
        let other = "/v1/chat/completions";
        snapshot
            .routes
            .insert(other, IngressWindow::empty(policy.slo));
        let engines = [(1, 1, 0.25, 2), (8, 9, 0.75, 3)]
            .into_iter()
            .enumerate()
            .map(|(rank, (hit, query, kv, n))| EngineWindow {
                rank,
                incarnation: format!("decode:{rank}"),
                lifecycle: Lifecycle::Routable,
                telemetry: EngineTelemetry {
                    observed_at_ms: Some(800 + rank as u64),
                    metrics_status: MetricsStatus::Observed,
                    interval_start_ms: Some(0),
                    interval_status: IntervalStatus::Observed,
                    running: Some(n),
                    waiting_total: Some(1),
                    kv_used_fraction: Some(kv),
                    token_deltas: Some(TokenDeltas {
                        prefix_hits_delta: Some(hit),
                        prefix_queries_delta: Some(query),
                        ..Default::default()
                    }),
                    native_itl: Some(NativeHistogram {
                        upper_bounds_seconds: vec![0.01],
                        counts: vec![1, 0],
                    }),
                    ..Default::default()
                },
            })
            .collect();
        snapshot.units.push(UnitWindow {
            id: "d".into(),
            role: Role::Decode,
            engines,
        });
        let eval = decision(3);
        publish(&policy, &snapshot, &eval, false, &clock);
        let text = recorder.handle().render();
        let d = [("role", "decode")];
        let queue = |state| read(&text, QUEUE, &[("role", "decode"), ("state", state)]);
        assert_eq!((queue("running"), queue("waiting")), (5.0, 2.0));
        for (name, expected) in [(KV, 0.5), (PREFIX, 0.9), (ITL, 0.01), (ROUTABLE, 1.0)] {
            assert_eq!(read(&text, name, &d), expected, "{name}");
        }
        let workers = [("role", "decode"), ("signal", "worker_metrics")];
        assert_eq!(read(&text, OBSERVED, &workers), 1_700_000_000.8);
        let fields = [("route", route)];
        for (name, expected) in [
            (ATTAINMENT, 0.75),
            (GOODPUT, 3.0),
            (INGRESS_QUEUE, 2.0),
            (TTFT, 0.1),
            (GAP, 0.005),
        ] {
            assert_eq!(read(&text, name, &fields), expected, "{name}");
        }
        assert!(read(&text, ATTAINMENT, &[("route", other)]).is_nan());
        snapshot.routes.get_mut(route).unwrap().outcomes = Default::default();
        for engine in &mut snapshot.units[0].engines {
            engine
                .telemetry
                .token_deltas
                .as_mut()
                .unwrap()
                .prefix_queries_delta = Some(0);
        }
        publish(&policy, &snapshot, &eval, false, &clock);
        let text = recorder.handle().render();
        assert_eq!(
            read(&text, OUTCOMES, &[("route", route), ("outcome", "met")]),
            3.0
        );
        assert!(read(&text, PREFIX, &d).is_nan());
        // Last-known observed counts are still young. An invalidated current join
        // must nevertheless withdraw its routability, rank coverage and telemetry.
        snapshot.membership_observed_at_ms = None;
        publish(&policy, &snapshot, &eval, false, &clock);
        let text = recorder.handle().render();
        assert_eq!(read(&text, FRESH, &workers), 0.0);
        for name in [ROUTABLE, COVERAGE, KV] {
            assert!(read(&text, name, &d).is_nan());
        }
    });
}
