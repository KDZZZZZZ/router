use std::{
    sync::{Arc, Barrier},
    thread,
};

use serde_json::json;
use uuid::Uuid;

use super::*;
use crate::{
    protocols::prometheus_text::for_each_sample,
    scaling::{
        contract::{
            ControlInput, EngineTelemetry, EngineWindow, FakeClock, Intent, Lifecycle,
            MetricsStatus, ObserveOnly, PlatformObservation, Proposal, PublicationMode,
            RoleProposal, RolloutStatus, ScalingStrategy, ScopePolicy, SystemClock, UnitWindow,
        },
        membership::Membership,
    },
};

struct GrowDecode;

impl ScalingStrategy for GrowDecode {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> Proposal {
        Proposal::Independent(ByRole {
            prefill: RoleProposal::Hold,
            decode: RoleProposal::Delta(1),
        })
    }
}

fn scope(
    id: &str,
    mode: PublicationMode,
    clock: &Arc<FakeClock>,
    strategy: Arc<dyn ScalingStrategy>,
) -> Scope {
    let policy = serde_json::from_value(json!({
        "id": id, "binding": {"model": "test"}, "bounds": {"intent_ttl_ms": 1_250}
    }))
    .unwrap();
    Scope::new(policy, mode, Uuid::from_u128(431), clock.clone(), strategy)
}

fn membership(stamp: u64, count: u32) -> Membership {
    let mut units = Vec::new();
    for (role, label) in ROLES {
        for i in 0..count {
            let id = format!("{label}-{i}");
            units.push(UnitWindow {
                id: id.clone(),
                role,
                engines: vec![EngineWindow {
                    rank: 0,
                    incarnation: id,
                    lifecycle: Lifecycle::Routable,
                    telemetry: EngineTelemetry {
                        metrics_status: MetricsStatus::Observed,
                        observed_at_ms: Some(stamp),
                        running: Some(1),
                        waiting_total: Some(1),
                        ..Default::default()
                    },
                }],
            });
        }
    }
    Membership {
        units,
        targets: Vec::new(),
        reservations: Vec::new(),
        allowed_pairs: None,
        pod_source: Default::default(),
    }
}

fn scrape(scopes: &BTreeMap<String, Scope>, clock: &dyn Clock) -> String {
    let mut text = String::from("# TYPE router_requests_total counter\nrouter_requests_total 10");
    append_scopes(&mut text, scopes, clock);
    text
}

fn parse_roles(text: &str, id: &str) -> ByRole<BTreeMap<String, f64>> {
    let mut samples: ByRole<BTreeMap<String, f64>> = ByRole::default();
    for_each_sample(text, |name, labels, value| {
        if labels.get("scope").map(String::as_str) != Some(id) {
            return;
        }
        let Some(role) = labels.get("role") else {
            return;
        };
        let role = match role.as_str() {
            "prefill" => Role::Prefill,
            "decode" => Role::Decode,
            unknown => panic!("unexpected role {unknown}"),
        };
        assert_eq!(labels.len(), 2);
        let name = name.strip_prefix("vllm_router_scaling_").unwrap();
        assert!(samples
            .get_mut(role)
            .insert(name.into(), value.parse().unwrap())
            .is_none());
    });
    samples
}

// Vector/scalar '>' filters rows. 'and' retains the target's value for each
// matching row, and 'or' supplies the base for labels without a left result.
fn query(samples: &BTreeMap<String, f64>, time: f64) -> Option<f64> {
    samples
        .get("valid_until_timestamp_seconds")
        .filter(|&&deadline| deadline > time)
        .and_then(|_| samples.get("target_units"))
        .or_else(|| samples.get("base_units"))
        .copied()
}

#[test]
fn shadow_pull_and_operator_apply_the_query_fallback_at_exact_expiry() {
    let boot = 1_700_000_000.0;
    for mode in [
        PublicationMode::Shadow,
        PublicationMode::Pull,
        PublicationMode::Operator,
    ] {
        let clock = Arc::new(FakeClock::default());
        let scopes = BTreeMap::from([(
            "chat".into(),
            scope("chat", mode, &clock, Arc::new(GrowDecode)),
        )]);
        let scope = &scopes["chat"];
        let initial = parse_roles(&scrape(&scopes, &*clock), "chat");
        assert_eq!(initial.decode["valid_until_timestamp_seconds"], 0.0);
        assert_eq!(query(&initial.decode, boot), None);
        clock.advance(250);
        scope
            .publish(
                membership(250, 4),
                Some(250),
                &mut std::iter::empty(),
                None,
                &*clock,
            )
            .unwrap();
        assert!(matches!(scope.latest().decision, Decision::Recommend(_)));
        let active = parse_roles(&scrape(&scopes, &*clock), "chat").decode;
        assert_eq!(active["base_units"], 4.0);
        assert_eq!(active["coverage_ratio"], 1.0);
        assert_eq!(active["routable_units"], 4.0);
        let (target, expiry) = if mode == PublicationMode::Shadow {
            (4.0, 0.0)
        } else {
            (5.0, boot + 1.5)
        };
        assert_eq!(active["target_units"], target);
        assert_eq!(active["valid_until_timestamp_seconds"], expiry);
        clock.advance(1_249);
        assert_eq!(
            parse_roles(&scrape(&scopes, &*clock), "chat").decode,
            active
        );
        assert_eq!(query(&active, boot + 1.499), Some(target));
        // A previously scraped sample expires even when Prometheus receives no new samples.
        assert_eq!(query(&active, boot + 1.5), Some(4.0));
        clock.advance(1);
        let expired = parse_roles(&scrape(&scopes, &*clock), "chat").decode;
        assert_eq!(expired["valid_until_timestamp_seconds"], 0.0);
        assert_eq!(expired["target_units"], 4.0);
        assert_eq!(query(&expired, boot + 1.5), Some(4.0));

        clock.advance(1);
        scope
            .publish(
                membership(0, 0),
                None,
                &mut std::iter::empty(),
                None,
                &*clock,
            )
            .unwrap();
        let blocked = scrape(&scopes, &*clock);
        assert!(blocked.contains("decision_state{scope=\"chat\",state=\"blocked\"} 1\n"));
        let blocked = parse_roles(&blocked, "chat").decode;
        assert_eq!(blocked["routable_units"], 0.0);
        assert_eq!(blocked["base_units"], 4.0);
        assert_eq!(blocked["valid_until_timestamp_seconds"], 0.0);
        // An authoritative empty inventory supersedes the last observed pool.
        clock.advance(1);
        let now = clock.now_ms();
        scope
            .publish(
                membership(now, 0),
                Some(now),
                &mut std::iter::empty(),
                None,
                &*clock,
            )
            .unwrap();
        let empty = parse_roles(&scrape(&scopes, &*clock), "chat").decode;
        assert_eq!(query(&empty, boot + 2.0), None);
    }
}

#[test]
fn hold_uses_the_platform_desire_and_each_metric_family_is_declared_once() {
    let clock = Arc::new(FakeClock::default());
    let scopes = BTreeMap::from([
        (
            "alpha".into(),
            scope(
                "alpha",
                PublicationMode::Operator,
                &clock,
                Arc::new(ObserveOnly),
            ),
        ),
        (
            "beta".into(),
            scope("beta", PublicationMode::Pull, &clock, Arc::new(GrowDecode)),
        ),
    ]);
    clock.advance(50);
    let scope = &scopes["alpha"];
    let basis = scope.latest().snapshot.key.clone();
    scope
        .publish(
            membership(50, 4),
            Some(50),
            &mut std::iter::empty(),
            Some((
                &basis,
                &ControlInput {
                    platform: Some(PlatformObservation {
                        desired_units: ByRole {
                            prefill: Some(6),
                            decode: None,
                        },
                        observed_at_ms: 50,
                    }),
                    feedback: None,
                },
            )),
            &*clock,
        )
        .unwrap();
    let text = scrape(&scopes, &*clock);
    let a = parse_roles(&text, "alpha");
    assert_eq!(a.prefill["base_units"], 6.0);
    assert_eq!(a.prefill["target_units"], 6.0);
    assert_eq!(a.prefill["routable_units"], 4.0);
    assert_eq!(a.prefill["valid_until_timestamp_seconds"], 0.0);
    assert_eq!(a.decode["base_units"], 4.0);
    assert!(!parse_roles(&text, "beta").decode.contains_key("base_units"));
    assert!(
        text.starts_with("# TYPE router_requests_total counter\nrouter_requests_total 10\n# HELP")
    );
    for name in [
        "base_units",
        "target_units",
        "valid_until_timestamp_seconds",
        "routable_units",
        "coverage_ratio",
        "decision_state",
        "outcomes_total",
    ] {
        assert_eq!(
            text.matches(&format!("# TYPE vllm_router_scaling_{name} "))
                .count(),
            1
        );
    }
    assert!(text.contains("decision_state{scope=\"alpha\",state=\"hold\"} 1\n"));
    assert_eq!(
        text.lines()
            .filter(|line| line.starts_with("vllm_router_scaling_outcomes_total{"))
            .count(),
        2 * OUTCOMES.len()
    );
}

#[test]
fn outcomes_are_cumulative_across_closed_windows() {
    let clock = Arc::new(FakeClock::default());
    let scope = scope("test", PublicationMode::Pull, &clock, Arc::new(ObserveOnly));
    let eval = scope.latest();
    let mut snapshot = Snapshot {
        key: eval.snapshot.key.clone(),
        start_ms: 0,
        end_ms: 100,
        ingress: eval.snapshot.ingress.clone(),
        ingress_observed_at_ms: Some(100),
        units: Vec::new(),
        membership_observed_at_ms: None,
        pod_source: Default::default(),
        reservations: Vec::new(),
        allowed_pairs: None,
    };
    snapshot.ingress.arrivals = 1;
    snapshot.ingress.outcomes.timeout = 1;
    let metrics = ObservationMetrics::from_snapshot(
        &snapshot,
        &scope.policy.observations,
        Default::default(),
    );
    snapshot.start_ms = 100;
    snapshot.end_ms = 200;
    snapshot.ingress.outcomes.timeout = 0;
    snapshot.ingress.outcomes.capacity_decode = 1;
    let metrics = ObservationMetrics::from_snapshot(&snapshot, &scope.policy.observations, metrics);
    let total =
        |outcome| metrics.outcomes[OUTCOMES.iter().position(|&(_, o)| o == outcome).unwrap()];
    assert_eq!(total(Outcome::Timeout), 1);
    assert_eq!(total(Outcome::CapacityRejected(Attribution::Decode)), 1);
    assert_eq!(metrics.outcomes.iter().sum::<u64>(), 2);
}

#[test]
fn concurrent_scrapers_read_one_complete_evaluation_for_both_roles() {
    let clock = Arc::new(FakeClock::default());
    let scopes = BTreeMap::from([(
        "chat".into(),
        scope("chat", PublicationMode::Pull, &clock, Arc::new(ObserveOnly)),
    )]);
    let scope = &scopes["chat"];
    let first = scope.latest();
    let evaluation = |n: u32| {
        let base = ByRole {
            prefill: n,
            decode: n + 10,
        };
        let target = ByRole {
            prefill: n + 1,
            decode: n + 12,
        };
        Arc::new(Evaluation {
            snapshot: first.snapshot.clone(),
            mode: PublicationMode::Pull,
            decision: Decision::Recommend(Intent {
                intent_id: Uuid::from_u128(n.into()),
                sequence: n.into(),
                basis: first.snapshot.key.clone(),
                base_units: base,
                target_units: target,
                issued_at_ms: 0,
                valid_until_ms: u64::from(n) * 1000 + 125,
            }),
            rollout: RolloutStatus {
                ready_units: base,
                observed_units: base,
                effective_units: target,
                desired_units: Default::default(),
            },
            control: Default::default(),
            diagnostics: Vec::new(),
            metrics: Default::default(),
            operator_feedback: None,
        })
    };
    *scope.latest.write() = evaluation(1);
    const ROUNDS: u32 = 125;
    const WRITES: u32 = 16;
    let phase = Barrier::new(4);
    thread::scope(|threads| {
        let writer = threads.spawn(|| {
            for round in 0..ROUNDS {
                phase.wait();
                for n in 2 + round * WRITES..=1 + (round + 1) * WRITES {
                    *scope.latest.write() = evaluation(n);
                    thread::yield_now();
                }
                phase.wait();
            }
        });
        for _ in 0..3 {
            threads.spawn(|| {
                // Every reader races each batch of writes. Keep assertions
                // outside the barriers so a torn sample fails the test cleanly.
                let mut captured = Vec::new();
                for _ in 0..ROUNDS {
                    phase.wait();
                    captured.push(scrape(&scopes, &*clock));
                    phase.wait();
                }
                for (round, text) in (0..ROUNDS).zip(captured) {
                    let roles = parse_roles(&text, "chat");
                    let n = roles.prefill["base_units"];
                    assert!(
                        (f64::from(1 + round * WRITES)..=f64::from(1 + (round + 1) * WRITES))
                            .contains(&n)
                    );
                    assert_eq!(roles.decode["base_units"], n + 10.0);
                    assert_eq!(roles.prefill["target_units"], n + 1.0);
                    assert_eq!(roles.decode["target_units"], n + 12.0);
                    for (role, _) in ROLES {
                        assert_eq!(
                            roles.get(role)["valid_until_timestamp_seconds"],
                            1_700_000_000.125 + n
                        );
                    }
                }
            });
        }
        writer.join().unwrap();
    });
}

#[test]
fn escapes_label_values_and_converts_deadlines_from_one_boot_anchor() {
    assert_eq!(escape_label("a\\b\"\nc"), r#"a\\b\"\nc"#);
    let clock = SystemClock::default();
    let epoch = clock.unix_timestamp_ms(0).unwrap();
    assert!(epoch > 0);
    assert_eq!(clock.unix_timestamp_ms(1_234), Some(epoch + 1_234));
    assert_eq!(clock.unix_timestamp_ms(u64::MAX), None);
}
