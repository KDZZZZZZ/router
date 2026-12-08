use std::{sync::Arc, time::Duration};

use axum::{
    body::{to_bytes, Body},
    http::{header, Request, StatusCode},
    response::Response,
    Router,
};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tower::ServiceExt;

use super::{contract::ScalingConfig, ScalingRuntime};
use crate::{
    config::{PolicyConfig, RouterConfig},
    middleware::{QueueProcessor, QueuedRequest},
    routers::http::vllm_pd_router::VllmPDRouter,
    server::{build_app_with_options, AppContext, AppMiddleware, AppState},
};

const SCOPE_PATH: &str = "/scaling/v1/scopes/chat";
const LONG_INTERVAL_MS: u64 = 3_600_000;

#[cfg_attr(coverage_nightly, coverage(off))]
mod feedback;

#[test]
fn quiet_pod_watch_relists_within_the_shortest_scope_freshness_window() {
    use super::{contract::ScopePolicy, pod_watch_config};
    use crate::service_discovery::ServiceDiscoveryConfig;

    let watch = ServiceDiscoveryConfig {
        enabled: true,
        pd_mode: true,
        prefill_selector: [("role".into(), "prefill".into())].into(),
        ..Default::default()
    };
    let default_scope: ScopePolicy = serde_json::from_value(json!({
        "id":"chat","binding":{"model":"test"}
    }))
    .unwrap();
    let interval = |watch, scopes: &[ScopePolicy]| {
        pod_watch_config(Some(watch), scopes)
            .unwrap()
            .check_interval
    };
    assert_eq!(watch.check_interval, Duration::from_secs(60));
    assert_eq!(
        interval(watch.clone(), std::slice::from_ref(&default_scope)),
        Duration::from_secs(15)
    );

    let mut shorter = default_scope.clone();
    shorter.observations.max_source_age_ms = 5_001;
    let scopes = [default_scope, shorter];
    assert_eq!(
        interval(watch.clone(), &scopes),
        Duration::from_millis(2_501)
    );
    assert_eq!(
        interval(
            ServiceDiscoveryConfig {
                check_interval: Duration::from_secs(2),
                ..watch
            },
            &scopes
        ),
        Duration::from_secs(2)
    );
}

async fn state(
    capacity: usize,
    queue: Option<mpsc::Sender<QueuedRequest>>,
    auth: bool,
) -> Arc<AppState> {
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        ..Default::default()
    };
    let validation = if auth {
        vec!["http://unused.invalid".into()]
    } else {
        vec![]
    };
    let context = Arc::new(
        AppContext::new(
            config,
            reqwest::Client::new(),
            capacity,
            Some(1),
            validation,
        )
        .unwrap(),
    );
    if auth {
        context
            .api_key_cache
            .write()
            .await
            .insert("one-key".into(), true);
    }
    let router = Arc::new(
        VllmPDRouter::new(vec![], vec![], None, &context)
            .await
            .unwrap(),
    );
    Arc::new(AppState {
        router,
        context,
        concurrency_queue_tx: queue,
        router_manager: None,
    })
}

fn mount(state: Arc<AppState>, scaling: Option<Arc<ScalingRuntime>>) -> Router {
    build_app_with_options(
        state,
        1024 * 1024,
        vec![],
        vec![],
        false,
        AppMiddleware {
            scaling,
            ..Default::default()
        },
    )
}

async fn enabled(state: Arc<AppState>, interval_ms: u64) -> (Router, Arc<ScalingRuntime>) {
    let config: ScalingConfig = serde_json::from_value(json!({
        "interval_ms": interval_ms,
        "scopes":[{"id":"chat","binding":{"model":"test"}}]
    }))
    .unwrap();
    let runtime = state.start_scaling(config, None).unwrap().unwrap();
    // Synchronize with the immediate first tick. Subsequent long-interval fixtures
    // can cut their own windows without racing the background collector.
    tokio::time::timeout(Duration::from_secs(10), async {
        while runtime.evaluation("chat").unwrap().snapshot.key.sequence == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    (mount(state, Some(runtime.clone())), runtime)
}

fn inference() -> Request<Body> {
    Request::post("/v1/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"model":"test","prompt":"hello"}"#))
        .unwrap()
}

async fn get(app: &Router, uri: &str, authorized: bool) -> Response {
    let mut request = Request::get(uri);
    if authorized {
        request = request.header(header::AUTHORIZATION, "Bearer one-key");
    }
    app.clone()
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap()
}

async fn document(response: Response) -> Value {
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
    serde_json::from_slice(&to_bytes(response.into_body(), 128 * 1024).await.unwrap()).unwrap()
}

async fn assert_429(response: Response) {
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    assert!(to_bytes(response.into_body(), 16).await.unwrap().is_empty());
}

#[tokio::test]
async fn scope_endpoint_serves_one_frozen_evaluation_on_the_admin_routes() {
    let (app, runtime) = enabled(state(0, None, true).await, LONG_INTERVAL_MS).await;
    let before = runtime.evaluation("chat").unwrap();
    let duplicate = "/scaling/v1/scopes/chat?view=units&view=summary";
    for path in [SCOPE_PATH, duplicate] {
        let denied = get(&app, path, false).await;
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(denied.headers()[header::CACHE_CONTROL], "no-store");
    }

    let summary = document(get(&app, SCOPE_PATH, true).await).await;
    assert_eq!(summary["schema_version"], "v1");
    assert_eq!(summary["mode"], "shadow");
    assert_eq!(summary["decision"]["kind"], "hold");
    assert_eq!(
        summary["router_epoch"],
        summary["snapshot_key"]["router_epoch"]
    );
    assert_eq!(summary["snapshot_key"]["scope"], "chat");
    assert!(summary.get("feedback").unwrap().is_null());
    assert!(summary.get("units").is_none());

    // A live ingress event after publication cannot leak into the units view.
    assert_429(app.clone().oneshot(inference()).await.unwrap()).await;
    let mut detail = document(get(&app, &format!("{SCOPE_PATH}?view=units"), true).await).await;
    let fields = detail.as_object_mut().unwrap();
    assert_eq!(fields.remove("units"), Some(json!([])));
    assert_eq!(fields.remove("reservations"), Some(json!([])));
    assert_eq!(fields.remove("allowed_pairs"), Some(Value::Null));
    assert!(fields.remove("pod_source").is_some());
    assert_eq!(detail, summary);
    assert!(Arc::ptr_eq(&before, &runtime.evaluation("chat").unwrap()));

    for (path, status) in [
        ("/scaling/v1/scopes/absent", StatusCode::NOT_FOUND),
        (duplicate, StatusCode::BAD_REQUEST),
        (
            "/scaling/v1/scopes/chat?view=invalid",
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let response = get(&app, path, true).await;
        assert_eq!(response.status(), status);
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
    }
    let window = runtime.scopes["chat"].ingress.rotate();
    assert_eq!(window.arrivals, 1);
    assert_eq!(window.outcomes.capacity_unattributed, 1);
}

#[tokio::test]
async fn live_publication_advances_after_inference_and_prior_evaluation_stays_immutable() {
    let (app, runtime) = enabled(state(0, None, false).await, 100).await;
    let held = runtime.evaluation("chat").unwrap();
    assert_429(app.clone().oneshot(inference()).await.unwrap()).await;
    let publication = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let latest = runtime.evaluation("chat").unwrap();
            if latest.snapshot.ingress.outcomes.capacity_unattributed == 1 {
                return latest;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    assert!(publication.snapshot.key.sequence > held.snapshot.key.sequence);
    assert_eq!(held.snapshot.ingress.outcomes.total(), 0);
    assert_eq!(publication.snapshot.ingress.live_end(), 0);
    let read = document(get(&app, SCOPE_PATH, false).await).await;
    assert!(
        read["snapshot_key"]["sequence"].as_u64().unwrap() >= publication.snapshot.key.sequence
    );
    assert_eq!(
        read["router_epoch"],
        held.snapshot.key.router_epoch.to_string()
    );
}

#[tokio::test]
async fn scripted_scope_get_publishes_one_evaluation_across_clock_advances() {
    use super::contract::{
        ActuatorFeedback, ActuatorStatus, ByRole, Clock, ControlInput, Decision, FakeClock,
        PlatformObservation, Proposal, PublicationMode, RoleProposal, ScalingStrategy, ScopePolicy,
        Snapshot,
    };
    use crate::core::{BasicWorker, WorkerType};
    use axum::{routing::get as route_get, Json};
    use std::collections::BTreeMap;

    struct Scripted;
    impl ScalingStrategy for Scripted {
        fn propose(&self, snapshot: &Snapshot, _: &ScopePolicy) -> Proposal {
            Proposal::Independent(ByRole {
                prefill: if snapshot.key.sequence == 2 {
                    RoleProposal::Delta(1)
                } else {
                    RoleProposal::Hold
                },
                decode: RoleProposal::Hold,
            })
        }
    }

    let worker = Router::new()
        .route("/{stage}/v1/models", route_get(|| async { Json(json!({"data":[{"id":"test"}]})) }))
        .route("/{stage}/metrics", route_get(|| async {
            concat!(
                "vllm:num_requests_running{engine=\"0\",model_name=\"test\"} 2\n",
                "vllm:num_requests_waiting{engine=\"0\",model_name=\"test\"} 1\n",
                "vllm:num_requests_waiting_by_reason{engine=\"0\",model_name=\"test\",reason=\"capacity\"} 1\n"
            )
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let serving = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
    for mode in [
        PublicationMode::Shadow,
        PublicationMode::Pull,
        PublicationMode::Operator,
    ] {
        let state = state(0, None, false).await;
        let register = |stage: &str, role| {
            state
                .context
                .worker_registry
                .register(Arc::new(BasicWorker::new(
                    format!("{origin}/{stage}"),
                    role,
                )))
        };
        register(
            "p1",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        register("d1", WorkerType::Decode);
        let clock = Arc::new(FakeClock::default());
        let config = serde_json::from_value(json!({
            "interval_ms": LONG_INTERVAL_MS,
            "publication_mode": mode,
            "scopes": [{"id":"chat","binding":{"model":"test"},"bounds":{"settle_ms":0}}]
        }))
        .unwrap();
        let strategy: Arc<dyn ScalingStrategy> = Arc::new(Scripted);
        let runtime = ScalingRuntime::start_with_strategies(
            config,
            state.router.clone(),
            state.context.client.clone(),
            None,
            None,
            clock.clone(),
            BTreeMap::from([("chat".into(), strategy)]),
        )
        .unwrap()
        .unwrap();
        let app = mount(state.clone(), Some(runtime.clone()));
        tokio::time::timeout(Duration::from_secs(10), async {
            while runtime.evaluation("chat").unwrap().snapshot.key.sequence == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        clock.advance(100);
        assert_429(app.clone().oneshot(inference()).await.unwrap()).await;
        let growing = runtime.refresh("chat").await.unwrap();
        let Decision::Recommend(intent) = &growing.decision else {
            panic!("expected growth, observed {:?}", growing.decision);
        };
        let report = document(get(&app, SCOPE_PATH, false).await).await;
        assert_eq!(report["mode"], json!(mode));
        assert_eq!(report["snapshot_key"], json!(growing.snapshot.key));
        assert_eq!(
            report["decision"]["detail"]["basis"],
            report["snapshot_key"]
        );
        assert_eq!(
            report["decision"]["detail"]["target_units"],
            json!({"prefill":2,"decode":1})
        );
        assert_eq!(report["summary"]["end_ms"], 100);
        assert_eq!(
            report["summary"]["ingress"]["outcomes"]["capacity_unattributed"],
            1
        );
        assert_eq!(
            growing.actuation_lease(clock.now_ms()).is_some(),
            mode != PublicationMode::Shadow
        );
        assert!(growing.actuation_lease(intent.valid_until_ms).is_none());

        let mut foreign = intent.basis.clone();
        foreign.router_epoch = uuid::Uuid::nil();
        assert!(matches!(
            runtime
                .refresh_with_control(&foreign, ControlInput::default())
                .await,
            Err(super::RefreshError::InvalidBasis)
        ));
        assert!(Arc::ptr_eq(&growing, &runtime.evaluation("chat").unwrap()));

        // Reconcile the platform target against a real, newly registered unit.
        register(
            "p2",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        clock.advance(50);
        let feedback = ActuatorFeedback {
            router_epoch: intent.basis.router_epoch,
            intent_id: intent.intent_id,
            sequence: intent.sequence,
            observed_at_ms: clock.now_ms(),
            status: ActuatorStatus::Applied,
        };
        let platform = PlatformObservation {
            desired_units: ByRole {
                prefill: Some(2),
                decode: Some(1),
            },
            observed_at_ms: clock.now_ms(),
        };
        let wrong_intent = ControlInput {
            feedback: Some(ActuatorFeedback {
                sequence: intent.sequence + 1,
                ..feedback.clone()
            }),
            ..Default::default()
        };
        assert!(matches!(
            runtime
                .refresh_with_control(&intent.basis, wrong_intent)
                .await,
            Err(super::RefreshError::IntentMismatch)
        ));
        let settled = runtime
            .refresh_with_control(
                &intent.basis,
                ControlInput {
                    platform: Some(platform.clone()),
                    feedback: Some(feedback.clone()),
                },
            )
            .await
            .unwrap();
        let read = document(get(&app, &format!("{SCOPE_PATH}?view=units"), false).await).await;
        assert_eq!(read["snapshot_key"], json!(settled.snapshot.key));
        assert_eq!(read["summary"]["start_ms"], 100);
        assert_eq!(read["summary"]["end_ms"], 150);
        assert_eq!(read["summary"]["units"]["prefill"]["complete_units"], 2);
        assert_eq!(read["decision"]["kind"], "hold");
        assert_eq!(read["feedback"], json!(feedback));
        assert_eq!(read["platform"], json!(platform));
        assert!(settled.actuation_lease(clock.now_ms()).is_none());
        assert_eq!(growing.snapshot.key.sequence, 2);
        assert_eq!(growing.snapshot.ingress.outcomes.capacity_unattributed, 1);

        let stale = ControlInput {
            platform: Some(PlatformObservation {
                observed_at_ms: 100,
                ..platform
            }),
            ..Default::default()
        };
        assert!(matches!(
            runtime
                .refresh_with_control(&settled.snapshot.key, stale)
                .await,
            Err(super::RefreshError::InvalidReceipt)
        ));
        assert!(Arc::ptr_eq(&settled, &runtime.evaluation("chat").unwrap()));

        clock.advance(1);
        let (one, two) = tokio::join!(runtime.refresh("chat"), runtime.refresh("chat"));
        let mut sequences = [
            one.unwrap().snapshot.key.sequence,
            two.unwrap().snapshot.key.sequence,
        ];
        sequences.sort();
        assert_eq!(sequences, [4, 5]);
        let latest = runtime.evaluation("chat").unwrap();
        assert_eq!(latest.control.feedback, Some(feedback));
        assert_eq!(
            latest.control.platform.as_ref().unwrap().observed_at_ms,
            150
        );
    }
    serving.abort();
}

#[tokio::test]
async fn scope_get_retains_each_roles_latest_desired_count_across_partial_reports() {
    use super::contract::{ByRole, ControlInput, FakeClock, PlatformObservation};

    let state = state(1, None, false).await;
    let config = serde_json::from_value(json!({
        "interval_ms": LONG_INTERVAL_MS, "scopes": [{"id":"chat","binding":{"model":"test"}}]
    }))
    .unwrap();
    let clock = Arc::new(FakeClock::default());
    clock.advance(100);
    let runtime = ScalingRuntime::start(
        config,
        state.router.clone(),
        state.context.client.clone(),
        None,
        None,
        clock,
    )
    .unwrap()
    .unwrap();
    let app = mount(state, Some(runtime.clone()));
    let basis = runtime.evaluation("chat").unwrap().snapshot.key.clone();
    let report = |prefill, decode, observed_at_ms| ControlInput {
        platform: Some(PlatformObservation {
            desired_units: ByRole { prefill, decode },
            observed_at_ms,
        }),
        ..Default::default()
    };
    for input in [
        report(Some(4), None, 60),
        report(None, Some(5), 60),
        report(None, Some(6), 100),
        report(Some(8), None, 90),
    ] {
        runtime.refresh_with_control(&basis, input).await.unwrap();
    }
    let last = document(get(&app, SCOPE_PATH, false).await).await;
    assert_eq!(
        last["rollout"]["desired_units"],
        json!({"prefill":8, "decode":6})
    );
    assert_eq!(
        last["platform"]["desired_units"],
        json!({"prefill":8, "decode":null})
    );
    assert_eq!(last["platform"]["observed_at_ms"], 90);
    for invalid in [report(None, Some(4), 99), report(Some(7), None, 90)] {
        assert!(matches!(
            runtime.refresh_with_control(&basis, invalid).await,
            Err(super::RefreshError::InvalidReceipt)
        ));
    }
    let next = runtime.refresh("chat").await.unwrap();
    assert_eq!(
        json!(next.rollout.desired_units),
        last["rollout"]["desired_units"]
    );
}

#[tokio::test]
async fn disabled_scaling_installs_no_runtime_or_scope_endpoint() {
    let state = state(0, None, false).await;
    let disabled = serde_json::from_value(json!({"enabled":false})).unwrap();
    let scaling = state.start_scaling(disabled, None).unwrap();
    assert!(scaling.is_none());
    let app = mount(state, scaling);
    let absent = get(&app, SCOPE_PATH, false).await;
    assert_eq!(absent.status(), StatusCode::NOT_FOUND);
    assert!(!absent.headers().contains_key(header::CACHE_CONTROL));
    assert_429(app.oneshot(inference()).await.unwrap()).await;
}

#[tokio::test]
async fn dropping_the_last_app_cancels_its_background_tasks() {
    use crate::service_discovery::ServiceDiscoveryConfig;
    use std::collections::HashMap;

    let state = state(1, None, false).await;
    let (running_app, running) = enabled(state.clone(), LONG_INTERVAL_MS).await;
    // The collector has published once and is suspended until the next tick.
    let mut handles = vec![running.tasks[0].abort_handle()];
    let scopes = Arc::downgrade(&running.scopes);
    let runtime = Arc::downgrade(&running);
    drop(running);
    assert!(runtime.upgrade().is_some());
    drop(running_app);
    assert!(runtime.upgrade().is_none());

    let watch = ServiceDiscoveryConfig {
        enabled: true,
        pd_mode: true,
        prefill_selector: HashMap::from([("stage".into(), "prefill".into())]),
        ..Default::default()
    };
    let config =
        serde_json::from_value(json!({"scopes":[{"id":"chat","binding":{"model":"test"}}]}))
            .unwrap();
    let watched = state.start_scaling(config, Some(watch)).unwrap().unwrap();
    assert_eq!(watched.tasks.len(), 2);
    handles.extend(watched.tasks.iter().map(|task| task.abort_handle()));
    let watched_scopes = Arc::downgrade(&watched.scopes);
    // On this current-thread runtime no watcher task can poll Kubernetes
    // before the app is dropped. The test never needs cluster credentials.
    drop(mount(state, Some(watched)));
    tokio::time::timeout(Duration::from_secs(10), async {
        while handles.iter().any(|handle| !handle.is_finished()) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(scopes.upgrade().is_none());
    assert!(watched_scopes.upgrade().is_none());
}

#[tokio::test]
async fn full_queue_and_cancelled_waiter_have_distinct_terminal_outcomes() {
    let (tx, _rx) = mpsc::channel(1);
    let (app, runtime) = enabled(state(0, Some(tx.clone()), false).await, LONG_INTERVAL_MS).await;
    let ingress = &runtime.scopes["chat"].ingress;
    let mut waiting = Box::pin(app.clone().oneshot(inference()));
    assert!(futures::poll!(waiting.as_mut()).is_pending());
    assert_eq!(tx.capacity(), 0);
    let queued = ingress.rotate();
    assert_eq!(
        (queued.arrivals, queued.live_end(), queued.queued_now),
        (1, 1, 1)
    );

    assert_429(app.oneshot(inference()).await.unwrap()).await;
    let full = ingress.rotate();
    assert_eq!(full.outcomes.capacity_unattributed, 1);
    assert_eq!(full.outcomes.total(), 1);
    assert_eq!(
        (full.live_start, full.live_end(), full.queued_now),
        (1, 1, 1)
    );

    drop(waiting);
    let cancelled = ingress.rotate();
    assert_eq!(cancelled.outcomes.cancelled, 1);
    assert_eq!(cancelled.outcomes.total(), 1);
    assert_eq!((cancelled.live_end(), cancelled.queued_now), (0, 0));
}

#[tokio::test]
async fn closed_queue_and_disabled_queue_preserve_the_same_retry_after_hint() {
    let (tx, rx) = mpsc::channel(1);
    drop(rx);
    for (queue, capacity, failure) in [(Some(tx), 0, 1), (None, 1, 0)] {
        let (app, runtime) = enabled(state(0, queue, false).await, LONG_INTERVAL_MS).await;
        assert_429(app.oneshot(inference()).await.unwrap()).await;
        let window = runtime.scopes["chat"].ingress.rotate();
        assert_eq!(window.outcomes.capacity_unattributed, capacity);
        assert_eq!(window.outcomes.other_failure, failure);
        assert_eq!(window.outcomes.total(), 1);
        assert_eq!(
            (window.arrivals, window.queued_now, window.live_end()),
            (1, 0, 0)
        );
    }
}

#[tokio::test]
async fn queue_processor_timeout_releases_observed_wait_occupancy() {
    let (tx, rx) = mpsc::channel(1);
    let state = state(0, Some(tx), false).await;
    let processor = QueueProcessor::new(state.context.rate_limiter.clone(), rx, Duration::ZERO);
    let (app, runtime) = enabled(state, LONG_INTERVAL_MS).await;
    let mut waiting = Box::pin(app.oneshot(inference()));
    assert!(futures::poll!(waiting.as_mut()).is_pending());
    assert_eq!(runtime.scopes["chat"].ingress.rotate().queued_now, 1);
    let task = tokio::spawn(processor.run());
    let response = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert!(!response.headers().contains_key(header::RETRY_AFTER));
    drop(response);
    let ended = runtime.scopes["chat"].ingress.rotate();
    assert_eq!(ended.outcomes.timeout, 1);
    assert_eq!(ended.outcomes.total(), 1);
    assert_eq!((ended.queued_now, ended.live_end()), (0, 0));
    tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn granted_waiter_leaves_the_queue_before_its_response_body_is_read() {
    let (tx, rx) = mpsc::channel(1);
    let state = state(1, Some(tx), true).await;
    let bucket = state.context.rate_limiter.clone();
    let processor = QueueProcessor::new(bucket.clone(), rx, Duration::from_secs(10));
    let (app, runtime) = enabled(state, LONG_INTERVAL_MS).await;
    let ingress = &runtime.scopes["chat"].ingress;
    bucket.try_acquire(1.0).await.unwrap();
    let mut waiting = Box::pin(app.oneshot(inference()));
    assert!(futures::poll!(waiting.as_mut()).is_pending());
    assert_eq!(ingress.rotate().queued_now, 1);
    bucket.return_tokens(1.0).await;
    let task = tokio::spawn(processor.run());
    let response = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let granted = ingress.rotate();
    assert_eq!((granted.queued_now, granted.live_end()), (0, 1));
    assert!(!to_bytes(response.into_body(), 1024)
        .await
        .unwrap()
        .is_empty());
    let finished = ingress.rotate();
    assert_eq!(finished.outcomes.other_failure, 1);
    assert_eq!(finished.live_end(), 0);
    tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn a_reused_static_registry_id_starts_a_new_engine_counter_interval() {
    use super::{
        contract::ByRole,
        membership::{reconcile, PodInventory},
    };
    use crate::core::{BasicWorker, WorkerType};
    use std::num::NonZeroU32;

    let app = state(1, None, false).await;
    let pd = app.router.as_any().downcast_ref::<VllmPDRouter>().unwrap();
    let register = || {
        pd.worker_registry().register(Arc::new(BasicWorker::new(
            "http://decode:8000".into(),
            WorkerType::Decode,
        )))
    };
    let slots = ByRole {
        prefill: NonZeroU32::MIN,
        decode: NonZeroU32::MIN,
    };
    let pods = PodInventory::default();
    let snapshot = || reconcile(pd.scaling_view("test").unwrap(), &pods, "test", &slots);
    let before_id = register();
    let before = snapshot();
    assert_eq!(register(), before_id);
    let after = snapshot();
    assert_eq!(before.units[0].id, after.units[0].id);
    assert_ne!(
        before.targets[0].2.incarnation,
        after.targets[0].2.incarnation
    );
}

#[tokio::test]
async fn published_unit_evaluation_joins_real_pd_dispatch_and_worker_scrapes() {
    use crate::core::{BasicWorker, WorkerType};
    use axum::{
        extract::Path,
        routing::{get as route_get, post},
        Json,
    };

    // Fence the first scrape at the response-body boundary. This produces one
    // evaluation with both the completed ingress and the two worker samples.
    let (completed, settled) = tokio::sync::watch::channel(false);
    let dispatched = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let observed = dispatched.clone();
    let worker = Router::new()
        .route("/{stage}/metrics", route_get(move |Path(stage): Path<String>| {
            let mut settled = settled.clone();
            async move {
                settled.wait_for(|done| *done).await.unwrap();
                let running = if stage == "p" { 2 } else { 7 };
                format!("vllm:num_requests_running{{engine=\"0\",model_name=\"test\"}} {running}\n")
            }
        }))
        .route("/{stage}/v1/models", route_get(|| async { Json(json!({"data":[{"id":"test"}]})) }))
        .route("/{stage}/v1/completions", post(move |Path(stage): Path<String>, Json(request): Json<Value>| {
            let observed = observed.clone();
            async move {
                observed.lock().push((stage.clone(), request["prompt"].clone()));
                if stage == "p" {
                    Json(json!({"kv_transfer_params":{"do_remote_prefill":true,"remote_engine_id":"p","remote_block_ids":[[1]]}}))
                } else {
                    Json(json!({"choices":[{"text":"answer","index":0}],"usage":{"prompt_tokens":3,"completion_tokens":1}}))
                }
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let serving = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
    let state = state(4, None, false).await;
    for (stage, role) in [
        (
            "p",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ),
        ("d", WorkerType::Decode),
    ] {
        state
            .context
            .worker_registry
            .register(Arc::new(BasicWorker::new(
                format!("{origin}/{stage}"),
                role,
            )));
    }
    let config = serde_json::from_value(json!({"interval_ms":LONG_INTERVAL_MS,
        "scopes":[{"id":"chat","binding":{"model":"test"}}]}))
    .unwrap();
    let runtime = state.start_scaling(config, None).unwrap().unwrap();
    let app = mount(state, Some(runtime.clone()));
    let request = Request::post("/v1/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"model":"test","prompt":[11,12,13]}"#))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let reply: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(reply["choices"][0]["text"], "answer");
    assert_eq!(
        *dispatched.lock(),
        vec![
            ("p".to_string(), json!([11, 12, 13])),
            ("d".to_string(), json!([11, 12, 13]))
        ]
    );
    completed.send_replace(true);
    tokio::time::timeout(Duration::from_secs(10), async {
        while runtime.evaluation("chat").unwrap().snapshot.key.sequence == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let data = document(get(&app, "/scaling/v1/scopes/chat?view=units", false).await).await;
    let ingress = &data["summary"]["ingress"];
    assert_eq!(ingress["arrivals"], 1);
    assert_eq!(ingress["outcomes"]["unobservable"], 1);
    assert_eq!(data["summary"]["live_end"], 0);
    assert_eq!(ingress["prefill_offers"]["exact_requests"], 1);
    assert_eq!(ingress["prefill_offers"]["exact_prompt_tokens"], 3);
    assert_eq!(data["units"].as_array().unwrap().len(), 2);
    for (role, stage, running) in [("prefill", "p", 2), ("decode", "d", 7)] {
        let unit = data["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|unit| unit["role"] == role)
            .unwrap();
        assert_eq!(unit["id"], format!("{origin}/{stage}"));
        let engine = &unit["engines"][0];
        assert_eq!(engine["metrics_status"], "observed");
        assert_eq!(engine["rank"], 0);
        assert_eq!(engine["running"], running);
        assert_eq!(engine["model_eligible"], true);
        assert_eq!(data["summary"]["units"][role]["complete_units"], 1);
    }
    serving.abort();
}
