use super::*;
use crate::scaling::contract::{Clock, EngineWindow, FakeClock, IngressWindow, Limit, SnapshotKey};

fn snapshot() -> (FakeClock, ScopePolicy, Snapshot) {
    let policy: ScopePolicy = serde_json::from_value(serde_json::json!({
        "id":"s", "binding":{"model":"m", "dp_size":{"prefill":4, "decode":4}},
        "observations":{"max_source_age_ms":20, "min_coverage":0.5}
    }))
    .unwrap();
    let clock = FakeClock::default();
    clock.advance(100);
    let units = [Role::Prefill, Role::Decode]
        .into_iter()
        .map(|role| UnitWindow {
            id: format!("{role:?}"),
            role,
            engines: (0..4)
                .map(|rank| EngineWindow {
                    rank,
                    incarnation: format!("{role:?}-{rank}"),
                    lifecycle: Lifecycle::Routable,
                    telemetry: EngineTelemetry {
                        metrics_status: MetricsStatus::Observed,
                        observed_at_ms: Some(100),
                        running: Some(0),
                        waiting_total: Some(0),
                        ..Default::default()
                    },
                })
                .collect(),
        })
        .collect();
    let snap = Snapshot {
        key: SnapshotKey {
            scope: "s".into(),
            router_epoch: uuid::Uuid::nil(),
            sequence: 1,
        },
        start_ms: 95,
        end_ms: 100,
        ingress: IngressWindow::empty(policy.slo),
        ingress_observed_at_ms: Some(100),
        units,
        membership_observed_at_ms: Some(100),
        pod_source: Default::default(),
        reservations: vec![],
        allowed_pairs: None,
    };
    (clock, policy, snap)
}

#[test]
fn worker_only_growth_expires_with_quorum_or_the_last_positive_sample() {
    let (clock, policy, mut snap) = snapshot();
    snap.ingress_observed_at_ms = None;
    for (engine, stamp) in snap.units[0].engines.iter_mut().zip([81, 90, 98, 100]) {
        engine.telemetry.observed_at_ms = Some(stamp);
    }
    snap.units[0].engines[0].telemetry.running = Some(2);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.gate(Role::Prefill, true), Ok(()));
    assert_eq!(view.valid_until(Role::Prefill, true), 102);
    assert_eq!(
        view.gate(Role::Prefill, false),
        Err(BlockReason::StaleIngress)
    );

    snap.units[0].engines[3].telemetry.running = Some(2);
    clock.advance(18);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.gate(Role::Prefill, true), Ok(()));
    assert_eq!(view.valid_until(Role::Prefill, true), 119);
    clock.advance(1);
    assert_eq!(
        view.at(clock.now_ms()).gate(Role::Prefill, true),
        Err(BlockReason::StaleIngress)
    );
    assert!(Evidence::from_snapshot(&snap, &policy, clock.now_ms())
        .gate(Role::Prefill, true)
        .is_err());
    snap.ingress_observed_at_ms = Some(100);
    snap.ingress.arrivals = 1;
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.gate(Role::Prefill, true), Ok(()));
    assert_eq!(view.valid_until(Role::Prefill, true), 121);
    assert_eq!(view.ready().prefill, 1);
    assert_eq!(
        view.gate(Role::Prefill, false),
        Err(BlockReason::IncompleteTelemetry(Role::Prefill))
    );
}

#[test]
fn full_path_idle_lease_requires_the_peer_through_its_first_expiring_rank() {
    let (clock, policy, mut snap) = snapshot();
    snap.units[1].engines[3].telemetry.observed_at_ms = Some(85);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.gate(Role::Prefill, false), Ok(()));
    assert_eq!(view.valid_until(Role::Prefill, false), 106);
    clock.advance(6);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(
        view.gate(Role::Prefill, false),
        Err(BlockReason::IdleUnconfirmed)
    );
    assert_eq!(view.ready().decode, 1);

    snap.units[1].engines[3].lifecycle = Lifecycle::Missing;
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.ready().decode, 0);
    assert_eq!(view.observed().decode, 1);
    assert_eq!(
        view.gate(Role::Decode, false),
        Err(BlockReason::PartialUnit(Role::Decode))
    );
}

#[test]
fn busy_decode_shrink_requires_fresh_kv_headroom_on_every_rank() {
    let (clock, policy, mut snap) = snapshot();
    snap.ingress.arrivals = 1;
    snap.units[1].engines[0].telemetry.running = Some(1);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.gate(Role::Decode, true), Ok(()));
    assert_eq!(
        view.gate(Role::Decode, false),
        Err(BlockReason::IncompleteTelemetry(Role::Decode))
    );

    for engine in &mut snap.units[1].engines {
        engine.telemetry.kv_used_fraction = Some(0.2);
        engine.telemetry.limits.max_kv_tokens =
            Limit::new(8192, LimitSource::CacheConfig).map(|l| l.received(89));
    }
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.gate(Role::Decode, false), Ok(()));
    assert_eq!(view.valid_until(Role::Decode, false), 110);
    snap.units[1].engines[2].telemetry.kv_used_fraction = Some(1.0);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(
        view.gate(Role::Decode, false),
        Err(BlockReason::InsufficientHeadroom(Role::Decode))
    );
    assert_eq!(view.gate(Role::Prefill, false), Ok(()));
}

#[test]
fn configured_watch_and_ingress_need_real_receipts_in_this_epoch() {
    let (clock, policy, mut snap) = snapshot();
    snap.pod_source.configured = true;
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(
        view.gate(Role::Prefill, false),
        Err(BlockReason::StaleMembership)
    );
    snap.pod_source.synced = true;
    snap.pod_source.observed_at_ms = Some(90);
    let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
    assert_eq!(view.valid_until(Role::Prefill, false), 111);
    for receipt in [None, Some(snap.start_ms), Some(101)] {
        snap.ingress_observed_at_ms = receipt;
        let view = Evidence::from_snapshot(&snap, &policy, clock.now_ms());
        assert_eq!(
            view.gate(Role::Prefill, false),
            Err(BlockReason::StaleIngress)
        );
    }
}

#[test]
fn seven_of_a_hundred_slots_passes_seven_percent_coverage() {
    let pool = Pool {
        slots: 100,
        positive_work_until: 100,
        ..Default::default()
    };
    let mut receipts = [100; 7];
    assert_eq!(pool.worker_demand_until(0.07, &mut receipts), 100);
    assert_eq!(pool.worker_demand_until(0.071, &mut receipts), 0);
}
