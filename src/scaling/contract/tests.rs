use super::*;

fn config() -> ScalingConfig {
    serde_json::from_value(serde_json::json!({"scopes":[{"id":"chat","binding":{"model":"m"}}]}))
        .unwrap()
}

#[test]
fn validation_rejects_ambiguous_bindings_invalid_slos_and_infeasible_bounds() {
    let mut cfg = config();
    assert!(cfg.validate().is_ok());
    let mut second = cfg.scopes[0].clone();
    second.id = "other".into();
    cfg.scopes.push(second);
    assert!(cfg.validate().is_err());
    cfg.scopes[0].binding.authority = Some("a.example".into());
    cfg.scopes[1].binding.authority = Some("b.example".into());
    assert!(cfg.validate().is_ok());
    cfg.scopes[0].slo.ttft_ms = 0;
    assert!(cfg.validate().is_err());
    let mut cfg = config();
    cfg.scopes[0].bounds.gpu_budget = Some(GpuBudgetBounds {
        gpus_per_unit: ByRole {
            prefill: NonZeroU32::new(4).unwrap(),
            decode: NonZeroU32::new(8).unwrap(),
        },
        min_total_gpus: 1,
        max_total_gpus: 8,
    });
    assert!(cfg.validate().is_err());
    assert!(serde_json::from_str::<ScalingConfig>(
        r#"{"scopes":[{"id":"s","binding":{"model":"m","dp_size":{"prefill":0,"decode":1}}}]}"#
    )
    .is_err());
}

#[test]
fn pod_watch_config_enables_its_own_read_only_inventory() {
    let mut cfg = config();
    cfg.pod_watch = Some(
        serde_json::from_value(serde_json::json!({
            "namespace":"inference","port":8100,
            "prefill_selector":{"stage":"p"}, "decode_selector":{"stage":"d"}
        }))
        .unwrap(),
    );
    assert!(cfg.validate().is_ok());
    let watcher: crate::service_discovery::ServiceDiscoveryConfig =
        cfg.pod_watch.take().unwrap().into();
    assert!(watcher.enabled && watcher.pd_mode);
    assert_eq!(watcher.port, 8100);
    assert_eq!(watcher.prefill_selector["stage"], "p");
    cfg.pod_watch = Some(PodWatchConfig::default());
    assert!(cfg.validate().is_err());
}

#[test]
fn histograms_have_an_exact_slo_edge_and_a_real_overflow_bin() {
    let mut h = HistogramBins::new(17);
    for n in [0, 17, 18, 65_000] {
        h.record(n);
    }
    assert_eq!((h.within(), h.over(), h.sample_count()), (2, 2, 4));
    assert_eq!(h.quantile(0.5).unwrap().upper_ms, Some(17));
    assert_eq!(h.quantile(1.0).unwrap().upper_ms, None);
    assert_eq!(h.quantile(f64::NAN), None);
    assert_eq!(HistogramBins::new(17).quantile(1.0), None);
}

fn snapshot() -> Snapshot {
    Snapshot {
        key: SnapshotKey {
            scope: "s".into(),
            router_epoch: uuid::Uuid::nil(),
            sequence: 1,
        },
        start_ms: 200,
        end_ms: 2200,
        ingress: IngressWindow::empty(SloSpec::default()),
        ingress_observed_at_ms: Some(2200),
        units: Vec::new(),
        reservations: Vec::new(),
        pod_source: Default::default(),
        allowed_pairs: None,
        membership_observed_at_ms: Some(2100),
    }
}

struct Scripted(Proposal);
impl ScalingStrategy for Scripted {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> Proposal {
        self.0
    }
}

#[test]
fn goodput_conservation_dp_coverage_and_token_work_derive_from_single_slots() {
    let mut view = snapshot();
    view.ingress.live_start = 2;
    view.ingress.arrivals = 5;
    for outcome in [
        Outcome::Ok(SloVerdict::Met),
        Outcome::Ok(SloVerdict::Violated),
        Outcome::Indeterminate,
        Outcome::Cancelled,
    ] {
        view.ingress.outcomes.record(outcome);
    }
    view.units.push(UnitWindow {
        id: "p".into(),
        role: Role::Prefill,
        engines: (0..4)
            .map(|rank| EngineWindow {
                rank,
                incarnation: format!("p/{rank}"),
                lifecycle: if rank < 3 {
                    Lifecycle::Routable
                } else {
                    Lifecycle::Missing
                },
                telemetry: if rank < 3 {
                    EngineTelemetry {
                        observed_at_ms: Some(2100),
                        interval_start_ms: Some(100),
                        token_deltas: Some(TokenDeltas {
                            prompt_total_delta: Some(20),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }
                } else {
                    Default::default()
                },
            })
            .collect(),
    });
    let scope = &config().scopes[0];
    let summary = view.summary(&scope.observations);
    assert_eq!(summary.live_end, 3);
    assert_eq!(summary.observed_goodput_per_second, Some(0.5));
    assert_eq!(summary.membership_age_ms, Some(100));
    let p = &summary.units.prefill;
    assert_eq!((p.complete_units, p.partial_units), (0, 1));
    assert_eq!(
        (p.fresh_metrics.numerator, p.fresh_metrics.denominator),
        (3, 4)
    );
    assert_eq!(p.prompt_tokens_per_second, Some(30.0));
    assert_eq!(
        (
            p.prompt_rate_coverage.numerator,
            p.prompt_rate_coverage.denominator
        ),
        (3, 4)
    );
    assert_eq!(p.generation_rate_coverage.numerator, 0);
    let intent = Proposal::JointExact(ByRole {
        prefill: 5,
        decode: 3,
    });
    assert_eq!(Scripted(intent).propose(&view, scope), intent);
    assert_eq!(
        ObserveOnly.propose(&view, scope),
        Proposal::Independent(ByRole {
            prefill: RoleProposal::Hold,
            decode: RoleProposal::Hold
        })
    );

    // A shared health check can report all DP ranks as routable while one
    // rank's telemetry is missing. Only independently verified slots count.
    view.units[0].engines[3].lifecycle = Lifecycle::Routable;
    let summary = view.summary(&scope.observations);
    assert_eq!(summary.units.prefill.routable.numerator, 4);
    assert_eq!(summary.units.prefill.partial_units, 1);
    view.units[0].engines[3].telemetry.observed_at_ms = Some(view.end_ms);
    assert_eq!(
        view.summary(&scope.observations)
            .units
            .prefill
            .complete_units,
        1
    );
    view.end_ms += scope.observations.max_source_age_ms + 1;
    let stale = view.summary(&scope.observations);
    assert_eq!(stale.units.prefill.fresh_metrics.numerator, 0);
    assert_eq!(stale.units.prefill.complete_units, 0);
    assert_eq!(stale.units.prefill.prompt_tokens_per_second, None);
}
