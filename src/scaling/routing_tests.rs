use super::{
    contract::{ByRole, Lifecycle},
    inventory::partition,
    membership::{Membership, MAX_DP_SIZE},
};
use crate::{
    config::{KvConnector, PolicyConfig, RouterConfig},
    core::{BasicWorker, CircuitBreakerConfig, CircuitState, Worker, WorkerId, WorkerType},
    routers::http::{
        pd_types::{PdEndpoint, PdRoutingSnapshot, PdWorkerSnapshot, PdZmqSnapshot},
        vllm_pd_router::VllmPDRouter,
    },
    server::AppContext,
};
use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU32,
    sync::Arc,
    time::Duration,
};

fn membership(raw: &PdRoutingSnapshot<'_>) -> Membership {
    partition(raw, None, std::iter::once("m".into()), &Default::default())
        .remove("m")
        .unwrap()
        .reconcile(
            "m",
            &ByRole::from_fn(|_| NonZeroU32::MIN),
            raw.registry_revision.1,
            None,
            None,
            raw.configured_pairs,
        )
}

fn row(base: &str, worker_type: WorkerType, rank: Option<usize>, width: usize) -> PdWorkerSnapshot {
    PdWorkerSnapshot {
        id: WorkerId::new(),
        worker_type,
        endpoint: PdEndpoint {
            http_url: base.to_owned(),
            dp_rank: rank,
        },
        model: "m".into(),
        width,
        healthy: true,
        circuit: CircuitState::Closed,
    }
}

fn raw(workers: Vec<PdWorkerSnapshot>) -> PdRoutingSnapshot<'static> {
    PdRoutingSnapshot {
        workers,
        registry_revision: (3, 3),
        zmq: None,
        reservations: Default::default(),
        configured_pairs: None,
    }
}

#[tokio::test]
async fn snapshot_reads_all_worker_types_and_does_not_transition_an_expired_open_circuit() {
    let ctx = Arc::new(
        AppContext::new(
            RouterConfig {
                policy: PolicyConfig::RoundRobin,
                ..Default::default()
            },
            reqwest::Client::new(),
            64,
            None,
            vec![],
        )
        .unwrap(),
    );
    let router = VllmPDRouter::new(vec![], vec![], None, &ctx).await.unwrap();
    let regular = Arc::new(
        BasicWorker::new("http://regular".into(), WorkerType::Regular).with_circuit_breaker_config(
            CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::ZERO,
                ..Default::default()
            },
        ),
    );
    let id = router.worker_registry().register(regular.clone());
    regular.circuit_breaker().record_failure();
    for (url, ty, model) in [
        (
            "http://p",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            "other",
        ),
        ("http://d", WorkerType::Decode, "m"),
    ] {
        router.worker_registry().register(Arc::new(
            BasicWorker::new(url.into(), ty)
                .with_labels([("model_id".into(), model.into())].into()),
        ));
    }
    let snapshot = router.routing_snapshot();
    assert!(snapshot.zmq.is_none());
    assert!(snapshot.configured_pairs.is_none());
    assert_eq!(snapshot.registry_revision.0, snapshot.registry_revision.1);
    assert_eq!(snapshot.workers.len(), 3);
    let captured = snapshot.workers.iter().find(|w| w.id == id).unwrap();
    assert_eq!(captured.worker_type, WorkerType::Regular);
    assert_eq!(captured.circuit, CircuitState::Open);
    assert_eq!(regular.circuit_breaker().peek_state(), CircuitState::Open);
    assert!(snapshot.workers.iter().any(|w| w.model == "other"));
}

#[test]
fn aggregate_does_not_fill_missing_ranks_and_hard_pairs_use_only_routable_ends() {
    let p = WorkerType::Prefill {
        bootstrap_port: None,
    };
    let edges = HashMap::from([(
        "http://p".to_owned(),
        HashSet::from(["http://d".to_owned()]),
    )]);
    let mut cut = raw(vec![
        row("http://p", p.clone(), None, 1),
        row("http://p", p.clone(), Some(0), 2),
        row("http://d", WorkerType::Decode, None, 1),
        row("http://unpaired", WorkerType::Decode, None, 1),
    ]);
    cut.configured_pairs = Some(&edges);
    let states = |raw: &PdRoutingSnapshot<'_>| {
        let inv = membership(raw);
        assert!(inv.static_pairs_configured);
        inv.units
            .into_iter()
            .map(|u| {
                (
                    u.id,
                    u.engines
                        .into_iter()
                        .map(|e| e.lifecycle)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<HashMap<_, _>>()
    };
    let partial = states(&cut);
    assert_eq!(
        partial["http://p"],
        [Lifecycle::Routable, Lifecycle::Missing]
    );
    assert_eq!(partial["http://d"], [Lifecycle::Routable]);
    assert_eq!(partial["http://unpaired"], [Lifecycle::Unreachable]);
    cut.workers.push(row("http://p", p, Some(1), 2));
    assert_eq!(states(&cut)["http://p"], [Lifecycle::Routable; 2]);
    cut.workers[1].healthy = false;
    cut.workers[2].healthy = false;
    assert_eq!(
        states(&cut)["http://p"],
        [Lifecycle::Unhealthy, Lifecycle::Unreachable]
    );
    let empty = HashMap::new();
    cut.configured_pairs = Some(&empty);
    cut.workers[2].healthy = true;
    assert_eq!(states(&cut)["http://d"], [Lifecycle::Unreachable]);
}

#[test]
fn zmq_keeps_pinned_ranks_and_bounds_untrusted_widths() {
    let mut cut = raw(vec![]);
    cut.zmq = Some(PdZmqSnapshot {
        prefill: vec![("p:8000@2".into(), "tcp://p:5000".into(), Some(4))],
        decode: vec![("d:8000".into(), "tcp://d:5000".into(), None)],
        connector: KvConnector::MoriIO,
        configured_width: 8,
    });
    let inv = membership(&cut);
    assert!(!inv.exclusive);
    let p = inv.units.iter().find(|u| u.id == "http://p:8000").unwrap();
    assert_eq!(p.engines.len(), 4);
    assert_eq!(p.engines[2].lifecycle, Lifecycle::Routable);
    assert_eq!(p.engines[1].lifecycle, Lifecycle::Missing);
    assert_eq!(
        inv.units
            .iter()
            .find(|u| u.id == "http://d:8000")
            .unwrap()
            .engines
            .len(),
        1
    );
    cut.zmq.as_mut().unwrap().decode[0].2 = Some(MAX_DP_SIZE + 1);
    let invalid = membership(&cut);
    assert!(!invalid.exclusive);
    assert!(invalid.units.iter().all(|u| u.id != "http://d:8000"));
}
