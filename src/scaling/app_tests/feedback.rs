use super::*;
use crate::scaling::contract::{
    ByRole, Clock, ControlInput, FakeClock, PlatformObservation, Proposal, RoleProposal,
    ScalingStrategy, ScopePolicy, Snapshot,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::{watch, Barrier};

const FEEDBACK: &str = "/scaling/v1/scopes/chat/feedback";
const WRITER: &str = "operator-key";

fn config() -> Value {
    json!({
        "interval_ms": LONG_INTERVAL_MS, "publication_mode": "operator",
        "operator_bearer_token": WRITER,
        "scopes": [{"id":"chat", "binding":{"model":"test"}}]
    })
}

async fn start(
    state: Arc<AppState>,
    config: Value,
    clock: &Arc<FakeClock>,
    strategy: Option<Arc<dyn ScalingStrategy>>,
) -> (Router, Arc<ScalingRuntime>) {
    let mut strategies = BTreeMap::new();
    if let Some(strategy) = strategy {
        strategies.insert("chat".into(), strategy);
    }
    let runtime = ScalingRuntime::start_with_strategies(
        serde_json::from_value(config).unwrap(),
        state.router.clone(),
        state.context.client.clone(),
        state.context.router_config.api_key.clone(),
        None,
        clock.clone(),
        strategies,
    )
    .unwrap()
    .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        while runtime.evaluation("chat").unwrap().snapshot.key.sequence == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    (mount(state, Some(runtime.clone())), runtime)
}

async fn put(app: &Router, path: &str, token: Option<&str>, body: impl Into<Body>) -> Response {
    let mut request = Request::put(path).header(header::CONTENT_TYPE, "application/json");
    if let Some(token) = token {
        request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    app.clone()
        .oneshot(request.body(body.into()).unwrap())
        .await
        .unwrap()
}

fn desired(runtime: &ScalingRuntime, sequence: u64, observed_at_ms: u64, units: u32) -> Value {
    json!({
        "router_epoch": runtime.evaluation("chat").unwrap().snapshot.key.router_epoch,
        "sequence": sequence, "observed_at_ms": observed_at_ms,
        "desired_units": {"prefill":units, "decode":units}
    })
}

fn assert_denied(response: Response) {
    assert!(matches!(
        response.status(),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
    ));
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
}

#[tokio::test]
async fn feedback_requires_a_configured_writer_before_parsing_or_scope_lookup() {
    let clock = Arc::new(FakeClock::default());
    let mut general = config();
    general
        .as_object_mut()
        .unwrap()
        .remove("operator_bearer_token");
    let (open_reads, runtime) =
        start(state(1, None, false).await, general.clone(), &clock, None).await;
    assert!(document(get(&open_reads, SCOPE_PATH, false).await).await["feedback"].is_null());
    for token in [None, Some("arbitrary")] {
        assert_denied(
            put(
                &open_reads,
                FEEDBACK,
                token,
                desired(&runtime, 1, 0, 2).to_string(),
            )
            .await,
        );
    }

    let mut static_key = state(1, None, false).await;
    Arc::make_mut(&mut Arc::make_mut(&mut static_key).context)
        .router_config
        .api_key = Some("static-key".into());
    let (app, runtime) = start(static_key, general.clone(), &clock, None).await;
    assert_denied(put(&app, FEEDBACK, Some("wrong"), "{").await);
    assert_eq!(
        put(
            &app,
            FEEDBACK,
            Some("static-key"),
            desired(&runtime, 0, 0, 2).to_string()
        )
        .await
        .status(),
        StatusCode::OK
    );

    let general_auth = state(1, None, true).await;
    let (app, runtime) = start(general_auth.clone(), general, &clock, None).await;
    assert_denied(put(&app, FEEDBACK, None, "{").await);
    assert_eq!(
        put(
            &app,
            FEEDBACK,
            Some("one-key"),
            desired(&runtime, 1, 0, 2).to_string()
        )
        .await
        .status(),
        StatusCode::OK
    );

    let (app, runtime) = start(general_auth, config(), &clock, None).await;
    for token in [None, Some("one-key")] {
        assert_denied(put(&app, "/scaling/v1/scopes/missing/feedback", token, "{").await);
    }
    assert_eq!(
        put(
            &app,
            "/scaling/v1/scopes/missing/feedback",
            Some(WRITER),
            desired(&runtime, 1, 0, 2).to_string()
        )
        .await
        .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        put(
            &app,
            FEEDBACK,
            Some(WRITER),
            desired(&runtime, 1, 0, 2).to_string()
        )
        .await
        .status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn feedback_orders_receipts_and_an_expired_replay_preserves_its_original_age() {
    let clock = Arc::new(FakeClock::default());
    clock.advance(100);
    let mut policy = config();
    policy["feedback_max_skew_ms"] = json!(15);
    policy["scopes"][0]["bounds"] = json!({
        "max_units":{"prefill":8,"decode":8},
        "topology":{"kind":"fixed_ratio","ratio":{"prefill":1,"decode":1}}
    });
    let (app, runtime) = start(state(0, None, false).await, policy, &clock, None).await;
    let before = document(get(&app, SCOPE_PATH, false).await).await;
    let report = desired(&runtime, 8, 98, 4);
    let receipt = document(put(&app, FEEDBACK, Some(WRITER), report.to_string()).await).await;
    assert_eq!(receipt["received_at_ms"], 100);
    assert_eq!(receipt["observed_at_ms"], 98);
    let read = document(get(&app, SCOPE_PATH, false).await).await;
    assert_eq!(read["feedback"], receipt);
    assert_eq!(read["rollout"]["desired_units"], report["desired_units"]);
    assert_eq!(read["rollout"]["effective_units"], report["desired_units"]);
    assert_eq!(read["snapshot_key"], before["snapshot_key"]);
    assert_eq!(read["summary"], before["summary"]);
    let accepted = runtime.evaluation("chat").unwrap();

    let mut foreign = report.clone();
    foreign["router_epoch"] = json!(uuid::Uuid::nil());
    for conflicting in [
        foreign,
        desired(&runtime, 7, 99, 4),
        desired(&runtime, 8, 98, 5),
    ] {
        assert_eq!(
            put(&app, FEEDBACK, Some(WRITER), conflicting.to_string())
                .await
                .status(),
            StatusCode::CONFLICT
        );
    }
    for (field, value) in [
        ("scope", json!("other")),
        ("observed_at_ms", json!(150)),
        ("observed_at_ms", json!(50)),
        ("desired_units", json!({"prefill":3,"decode":4})),
        ("desired_units", json!({"prefill":9,"decode":9})),
        ("desired_units", json!({"prefill":0,"decode":0})),
        ("desired_units", json!({"prefill":4})),
        ("unexpected", json!(true)),
    ] {
        let mut invalid = desired(&runtime, 9, 99, 4);
        invalid[field] = value;
        assert_eq!(
            put(&app, FEEDBACK, Some(WRITER), invalid.to_string())
                .await
                .status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{invalid}"
        );
    }
    assert_eq!(
        put(&app, FEEDBACK, Some(WRITER), "{").await.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let mut empty = desired(&runtime, 9, 99, 4);
    empty.as_object_mut().unwrap().remove("desired_units");
    assert_eq!(
        put(&app, FEEDBACK, Some(WRITER), empty.to_string())
            .await
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    clock.advance(30_001);
    let replay = document(
        put(
            &app,
            FEEDBACK,
            Some(WRITER),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .await,
    )
    .await;
    assert_eq!(replay, receipt);
    assert!(Arc::ptr_eq(&accepted, &runtime.evaluation("chat").unwrap()));
    assert_eq!(document(get(&app, SCOPE_PATH, false).await).await, read);

    let newer = desired(&runtime, 9, clock.now_ms(), 3);
    let receipt = document(put(&app, FEEDBACK, Some(WRITER), newer.to_string()).await).await;
    assert_eq!(receipt["received_at_ms"], clock.now_ms());
    let read = document(get(&app, SCOPE_PATH, false).await).await;
    assert_eq!(read["feedback"], receipt);
    assert_eq!(read["rollout"]["desired_units"], newer["desired_units"]);
    assert_eq!(read["snapshot_key"], before["snapshot_key"]);

    let same_millisecond = desired(&runtime, 10, clock.now_ms(), 2);
    assert_eq!(
        document(put(&app, FEEDBACK, Some(WRITER), same_millisecond.to_string()).await).await
            ["desired_units"],
        same_millisecond["desired_units"]
    );
    // A slightly fast observer cannot extend the platform's freshness deadline.
    let ahead = desired(&runtime, 11, clock.now_ms() + 15, 3);
    let accepted = document(put(&app, FEEDBACK, Some(WRITER), ahead.to_string()).await).await;
    assert_eq!(accepted["observed_at_ms"], ahead["observed_at_ms"]);
    let read = document(get(&app, SCOPE_PATH, false).await).await;
    assert_eq!(read["platform"]["observed_at_ms"], clock.now_ms());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_conflicting_feedback_publishes_exactly_one_payload() {
    let (app, runtime) = start(
        state(0, None, false).await,
        config(),
        &Arc::new(FakeClock::default()),
        None,
    )
    .await;
    let barrier = Arc::new(Barrier::new(2));
    let send = |units| {
        let app = app.clone();
        let barrier = barrier.clone();
        let report = desired(&runtime, 12, 0, units);
        tokio::spawn(async move {
            barrier.wait().await;
            (
                units,
                put(&app, FEEDBACK, Some(WRITER), report.to_string())
                    .await
                    .status(),
            )
        })
    };
    let (a, b) = tokio::join!(send(3), send(4));
    let mut results = [a.unwrap(), b.unwrap()];
    results.sort_by_key(|(_, status)| status.as_u16());
    assert_eq!(
        results.map(|(_, status)| status),
        [StatusCode::OK, StatusCode::CONFLICT]
    );
    let read = document(get(&app, SCOPE_PATH, false).await).await;
    assert_eq!(read["feedback"]["desired_units"]["prefill"], results[0].0);
    assert_eq!(
        read["rollout"]["desired_units"],
        read["feedback"]["desired_units"]
    );
}

#[tokio::test]
async fn disabled_routes_and_request_observation_stay_absent_on_both_fallbacks() {
    let state = state(1, None, false).await;
    let disabled = serde_json::from_value(json!({"enabled":false})).unwrap();
    let scaling = state.start_scaling(disabled, None).unwrap();
    assert!(scaling.is_none());
    let apps = [
        mount(state.clone(), None),
        build_app_with_options(
            state.clone(),
            1024,
            vec![],
            vec![],
            true,
            AppMiddleware {
                scaling,
                ..Default::default()
            },
        ),
    ];
    for app in apps {
        assert_eq!(
            get(&app, SCOPE_PATH, false).await.status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            put(&app, FEEDBACK, Some(WRITER), "{}").await.status(),
            StatusCode::NOT_FOUND
        );
        assert!(!observes_request_body(&app).await);
    }
    let (enabled, _) = enabled(state, LONG_INTERVAL_MS).await;
    assert!(observes_request_body(&enabled).await);
}

// Probe the task-local handle from the actual inference body extractor.
async fn observes_request_body(app: &Router) -> bool {
    let (seen, observed) = tokio::sync::oneshot::channel();
    let body = Body::from_stream(futures::stream::once(async move {
        seen.send(crate::scaling::ingress::current().is_some())
            .unwrap();
        Ok::<_, std::convert::Infallible>(bytes::Bytes::from_static(b"{"))
    }));
    let request = Request::post("/v1/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .unwrap();
    assert_eq!(
        app.clone().oneshot(request).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    observed.await.unwrap()
}

#[derive(Default)]
struct GrowPrefill(AtomicUsize);

impl ScalingStrategy for GrowPrefill {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> Proposal {
        self.0.fetch_add(1, Ordering::Relaxed);
        Proposal::Independent(ByRole {
            prefill: RoleProposal::Delta(1),
            decode: RoleProposal::Hold,
        })
    }
}

async fn exported_prefill(url: &str) -> [f64; 3] {
    let text = reqwest::get(url)
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    let mut values = BTreeMap::new();
    crate::protocols::prometheus_text::for_each_sample(&text, |name, labels, value| {
        if labels.get("scope").is_some_and(|s| s == "chat")
            && labels.get("role").is_some_and(|r| r == "prefill")
        {
            values.insert(name, value.parse::<f64>().unwrap());
        }
    });
    [
        values["vllm_router_scaling_base_units"],
        values["vllm_router_scaling_target_units"],
        values["vllm_router_scaling_valid_until_timestamp_seconds"],
    ]
}

#[tokio::test]
async fn actuator_failure_withdraws_a_lease_while_worker_scrapes_are_blocked() {
    use crate::core::{BasicWorker, WorkerType};
    use axum::{routing::get as route_get, Json};

    for status in ["failed", "conflict"] {
        let (release, gate) = watch::channel(true);
        let (hits, mut scrapes) = watch::channel(0_u64);
        let worker = Router::new()
            .route(
                "/{stage}/v1/models",
                route_get(|| async { Json(json!({"data":[{"id":"test"}]})) }),
            )
            .route(
                "/{stage}/metrics",
                route_get(move || {
                    let mut gate = gate.clone();
                    hits.send_modify(|n| *n += 1);
                    async move {
                        gate.wait_for(|released| *released).await.unwrap();
                        "vllm:num_requests_running{engine=\"0\",model_name=\"test\"} 2\n"
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let serving = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
        let state = state(0, None, false).await;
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
        let clock = Arc::new(FakeClock::default());
        let strategy = Arc::new(GrowPrefill::default());
        let (app, runtime) = start(state, config(), &clock, Some(strategy.clone())).await;
        clock.advance(100);
        let active = runtime.refresh("chat").await.unwrap();
        let intent = active
            .actuation_lease(clock.now_ms())
            .expect("fresh worker demand warrants growth");
        let read = document(get(&app, SCOPE_PATH, false).await).await;
        assert_eq!(read["decision"]["kind"], "recommend");
        assert_eq!(
            intent.target_units,
            ByRole {
                prefill: 2,
                decode: 1
            }
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/metrics", listener.local_addr().unwrap());
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let exporter = crate::metrics::PrometheusServer::serve(listener, recorder.handle(), true);
        exporter.attach_scaling(&runtime);
        let [base, target, until] = exported_prefill(&url).await;
        assert_eq!((base, target), (1.0, 2.0));
        assert!(until > 0.0);

        let expected_hits = *scrapes.borrow() + 2;
        let proposals = strategy.0.load(Ordering::Relaxed);
        release.send_replace(false);
        let collecting = runtime.clone();
        let basis = active.snapshot.key.clone();
        let mut pending = tokio::spawn(async move {
            if status == "conflict" {
                // This platform read is valid when requested. The HTTP writer
                // advances it before the collector can publish the worker batch.
                let update = ControlInput {
                    platform: Some(PlatformObservation {
                        desired_units: ByRole {
                            prefill: Some(1),
                            decode: Some(1),
                        },
                        observed_at_ms: 100,
                    }),
                    ..Default::default()
                };
                collecting.refresh_with_control(&basis, update).await
            } else {
                collecting.refresh("chat").await
            }
        });
        tokio::time::timeout(
            Duration::from_secs(10),
            scrapes.wait_for(|&hits| hits == expected_hits),
        )
        .await
        .unwrap()
        .unwrap();
        // This 429 belongs to the single ongoing observation window. Both PUTs must leave it intact.
        clock.advance(1);
        assert_429(app.clone().oneshot(inference()).await.unwrap()).await;
        let mut report = json!({"router_epoch":intent.basis.router_epoch,"sequence":40,"scope":"chat",
            "observed_at_ms":clock.now_ms(),"intent_id":uuid::Uuid::nil(),"status":"accepted"});
        assert_eq!(
            put(&app, FEEDBACK, Some(WRITER), report.to_string())
                .await
                .status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        report["intent_id"] = json!(intent.intent_id);
        let response = tokio::select! {
            response = put(&app, FEEDBACK, Some(WRITER), report.to_string()) => response,
            _ = &mut pending => panic!("acceptance waited for the blocked worker scrapes"),
        };
        assert_eq!(response.status(), StatusCode::OK);
        let accepted = runtime.evaluation("chat").unwrap();
        assert_eq!(
            accepted
                .actuation_lease(clock.now_ms())
                .unwrap()
                .valid_until_ms,
            intent.valid_until_ms
        );

        clock.advance(1);
        report["sequence"] = json!(41);
        report["status"] = json!(status);
        report["desired_units"] = json!(intent.target_units);
        report["observed_at_ms"] = json!(clock.now_ms());
        let response = tokio::select! {
            response = put(&app, FEEDBACK, Some(WRITER), report.to_string()) => response,
            _ = &mut pending => panic!("failure feedback waited for the blocked worker scrapes"),
        };
        let receipt = document(response).await;
        let blocked = document(get(&app, SCOPE_PATH, false).await).await;
        assert_eq!(blocked["feedback"], receipt);
        assert_eq!(
            blocked["decision"],
            json!({"kind":"blocked","detail":{"reason":"actuator_backoff"}})
        );
        assert_eq!(blocked["rollout"]["desired_units"], report["desired_units"]);
        assert_eq!(blocked["snapshot_key"], read["snapshot_key"]);
        assert_eq!(blocked["summary"], read["summary"]);
        assert!(runtime
            .evaluation("chat")
            .unwrap()
            .actuation_lease(clock.now_ms())
            .is_none());
        assert_eq!(exported_prefill(&url).await, [2.0, 2.0, 0.0]);
        assert_eq!(
            document(put(&app, FEEDBACK, Some(WRITER), report.to_string()).await).await,
            receipt
        );
        assert_eq!(strategy.0.load(Ordering::Relaxed), proposals);

        release.send_replace(true);
        let result = pending.await.unwrap();
        if status == "conflict" {
            assert!(matches!(
                result,
                Err(crate::scaling::RefreshError::InvalidReceipt)
            ));
        } else {
            result.unwrap();
        }
        let collected = runtime.evaluation("chat").unwrap();
        assert_eq!(*scrapes.borrow(), expected_hits);
        assert_eq!(
            collected.snapshot.key.sequence,
            active.snapshot.key.sequence + 1
        );
        assert_eq!(collected.snapshot.ingress.arrivals, 1);
        assert_eq!(collected.snapshot.ingress.outcomes.capacity_unattributed, 1);
        let after = document(get(&app, SCOPE_PATH, false).await).await;
        assert_eq!(after["feedback"], receipt);
        assert_eq!(after["rollout"]["desired_units"], report["desired_units"]);
        assert_eq!(after["decision"], blocked["decision"]);
        drop(app);
        drop(runtime);
        let detached = reqwest::get(&url).await.unwrap().text().await.unwrap();
        assert!(!detached.contains("vllm_router_scaling_"));
        serving.abort();
    }
}
