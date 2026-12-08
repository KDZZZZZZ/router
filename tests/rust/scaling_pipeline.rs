#![cfg(all(feature = "cpu", feature = "ready"))]

//! Observe the real P/D transports with in-process workers and a logical clock.
#[path = "scaling_pipeline/collection.rs"]
mod collection;
mod common;
#[path = "scaling_pipeline/routing.rs"]
mod routing;

use std::{sync::Arc, time::Duration};

use axum::body::{to_bytes, Body};
use axum::http::{header, Method, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde_json::{json, Value};
use tower::ServiceExt;
use vllm_router_rs::{
    config::{PolicyConfig, RouterConfig, RoutingMode},
    core::{BasicWorker, WorkerType},
    protocols::spec::CompletionRequest,
    routers::{
        http::vllm_pd_router::VllmPDRouter,
        router_manager::{RouterId, RouterManager},
        RouterFactory, RouterTrait,
    },
    scaling::{
        contract::{FakeClock, Outcome, ScalingConfig, SloSpec, SloVerdict},
        ingress::Ingress,
        ScalingRuntime,
    },
    server::{build_app_with_options, AppMiddleware, AppState},
};

use common::mock_vllm_rs::{MockVllmRs, MockVllmRsServer};

const MODEL: &str = "mock-model";

async fn until<T>(work: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), work)
        .await
        .expect("timed out waiting for observation")
}

async fn app_state(
    pair: Option<(&str, &str)>,
    program: Option<Value>,
    config: RouterConfig,
) -> AppState {
    let (prefill_urls, decode_urls) = pair
        .map(|(p, d)| (vec![(p.to_owned(), None)], vec![d.to_owned()]))
        .unwrap_or_default();
    let context = common::create_test_context(RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls,
            decode_urls,
            prefill_policy: None,
            decode_policy: None,
            discovery_address: None,
        },
        policy: PolicyConfig::RoundRobin,
        program_scheduling: program.map(|v| serde_json::from_value(v).unwrap()),
        worker_startup_timeout_secs: 5,
        disable_circuit_breaker: true,
        ..config
    });
    let router = Arc::from(RouterFactory::create_router(&context).await.unwrap());
    AppState {
        router,
        context,
        router_manager: None,
        concurrency_queue_tx: None,
    }
}

async fn dispatch(router: &dyn RouterTrait, ingress: &Arc<Ingress>, body: Value) -> Response {
    let request: CompletionRequest = serde_json::from_value(body).unwrap();
    let response = ingress
        .observe(router.route_completion(None, &request, None))
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    response
}

struct WarmWorker {
    url: String,
    calls: Arc<std::sync::Mutex<Vec<Value>>>,
    metrics_scrapes: tokio::sync::watch::Receiver<u32>,
    metrics_paused: tokio::sync::watch::Sender<bool>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for WarmWorker {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn warm_worker(prefill: bool, reject: bool) -> WarmWorker {
    use axum::{
        extract::Json,
        routing::{get, post},
    };
    let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = calls.clone();
    let (metrics_tx, metrics_scrapes) = tokio::sync::watch::channel(0);
    let (metrics_paused, pause) = tokio::sync::watch::channel(false);
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/get_server_info", get(|| async { Json(json!({"model_id":MODEL,"data_parallel_size":1})) }))
        .route("/v1/models", get(|| async { Json(json!({"data":[{"id":MODEL}]})) }))
        .route("/metrics", get(move || {
            metrics_tx.send_modify(|n| *n += 1);
            let mut pause = pause.clone();
            async move {
                pause.wait_for(|paused| !*paused).await.unwrap();
                concat!("vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"mock-model\"} 0\n",
                    "vllm:num_requests_running{engine=\"0\",model_name=\"mock-model\"} 0\n",
                    "vllm:num_requests_waiting{engine=\"0\",model_name=\"mock-model\"} 0\n")
            }
        }))
        .route("/pd_capabilities", get(|| async {
            Json(json!({
                "protocol_revision":"vllm-0.28.0-pd-feedback-v1","profile":"test","instance_epoch":"1",
                "dp_rank":0,"bidirectional":true,"fail_on_load_error":true,"read_margin_millis":100,
                "local_miss_guard":true,"local_prefix_probe":true,"store":false
            }))
        }))
        .route("/v1/completions", post(move |Json(request): Json<Value>| {
            let captured = captured.clone();
            async move {
                let params = &request["kv_transfer_params"];
                if params["pd_probe_only"] == true {
                    return Json(json!({"kv_transfer_params":{
                        "pd_probe":true,"pd_instance_epoch":"1","pd_feedback":{"local_cached_tokens":3}
                    }})).into_response();
                }
                captured.lock().unwrap().push(request.clone());
                if prefill && reject && params.get("remote_request_id").is_some() {
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
                if !prefill && reject && params.get("pd_local_max_miss_tokens").is_some() {
                    // The second event is in the same received chunk as the
                    // pre-output refusal. The local attempt is discarded.
                    return ([("content-type","text/event-stream")],
                        "data: {\"error\":\"local miss\"}\n\ndata: {\"choices\":[{\"text\":\"discarded\"}]}\n\n").into_response();
                }
                let prompt = &request["prompt"];
                let n = prompt.as_array().unwrap().len();
                let params = json!({
                    "do_remote_prefill":prefill,"do_remote_decode":!prefill,
                    "remote_engine_id": if prefill {"P"} else {"D"}, "remote_request_id":"worker-request",
                    "remote_host":"localhost","remote_port":5600,"remote_block_ids":[[1]],"tp_size":1,
                    "transfer_mode":"pull","remote_blocks_ttl_remaining_seconds":30,"remote_num_tokens":n,
                    "pd_protocol_revision":"vllm-0.28.0-pd-feedback-v1","pd_instance_epoch":"1"
                });
                let output = json!({"choices":[{"index":0,"text":"hi","token_ids":[42],"prompt_token_ids":prompt}]});
                let usage = json!({"completion_tokens":1,"prompt_tokens":n});
                if request["stream"] == true {
                    let final_usage = json!({"choices":[],"usage":usage,"kv_transfer_params":params});
                    return ([("content-type","text/event-stream")],
                        format!("data: {output}\n\ndata: {final_usage}\n\ndata: [DONE]\n\n")).into_response();
                }
                Json(json!({"choices":output["choices"],"usage":usage,"kv_transfer_params":params})).into_response()
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    WarmWorker {
        url,
        calls,
        metrics_scrapes,
        metrics_paused,
        server,
    }
}

fn warm_config(local: bool) -> Value {
    let mut pd = json!({"warm_remote":true,"explicit_ttl":true, "local_append":local});
    if local {
        let cells: Vec<_> = [("cold_remote", 1.0), ("warm_remote", 0.5), ("local_append", 0.05)]
            .into_iter().map(|(path, ttft)| json!({
                "path":path,"context_min":1,"context_max":100,"miss_min":0,"miss_max":100,
                "running_min":0,"running_max":0,"ttft_seconds":ttft,"tpot_p95_seconds":0.01,"uncertainty_seconds":0
            })).collect();
        pd["calibration"] = json!({"revision":"1","profile":"test","metric":"ttft_seconds",
            "local_tpot_slo_seconds":0.1,"min_route_gain_seconds":0.01,"max_prediction_error_seconds":10, "cells":cells});
    }
    json!({"token_capacity_per_dp_rank":100000,"enable_batch_gain_admission":false,"decode_buffer_tokens":4,
        "metrics_interval_seconds":0.02,"queue_timeout_seconds":2,"force_resume_timeout_seconds":1,"pd":pd})
}

#[tokio::test]
async fn local_append_and_warm_read_count_logical_offers_and_only_accepted_output() {
    for (local, reject) in [(true, false), (true, true), (false, true)] {
        let p = warm_worker(true, reject).await;
        let mut d = warm_worker(false, reject).await;
        let app = app_state(
            Some((&p.url, &d.url)),
            Some(warm_config(local)),
            Default::default(),
        )
        .await;
        let router = app.router.as_ref();
        // Local pricing requires fresh running load. By the second scrape
        // the preceding tick has published its observation.
        until(d.metrics_scrapes.wait_for(|n| *n >= 2))
            .await
            .unwrap();
        let clock = Arc::new(FakeClock::default());
        let ingress = Ingress::new(clock.clone(), SloSpec::default());
        let request = |prompt: &[u32], stream| {
            json!({
                "model":MODEL,"prompt":prompt,"max_tokens":4,"return_token_ids":true,
                "vllm_xargs":{"agentic_context":{"program_id":"turns","kv_retention_ttl_seconds":1}},
                "stream":stream,"stream_options":{"include_usage":true}
            })
        };
        let seed = dispatch(router, &ingress, request(&[1, 2, 3], false)).await;
        to_bytes(seed.into_body(), 65_536).await.unwrap();
        assert_eq!(ingress.rotate().prefill_offers.exact_prompt_tokens, 3);

        let reply = dispatch(router, &ingress, request(&[1, 2, 3, 42, 5], true)).await;
        let before_replay = ingress.rotate();
        assert_eq!(before_replay.live_end(), 1);
        assert_eq!(before_replay.first_output.sample_count(), 1);
        assert_eq!(before_replay.output_gap.sample_count(), 0);
        let offers = u64::from(!local || reject);
        assert_eq!(before_replay.prefill_offers.requests(), offers);
        assert_eq!(before_replay.prefill_offers.exact_prompt_tokens, offers * 5);
        clock.advance(30_000);
        let body = to_bytes(reply.into_body(), 65_536).await.unwrap();
        assert!(body.ends_with(b"data: [DONE]\n\n"));
        assert!(!body.windows(9).any(|w| w == b"discarded"));
        let after = ingress.rotate();
        assert_eq!(after.live_end(), 0);
        assert_eq!(
            after.first_output.sample_count() + after.output_gap.sample_count(),
            0
        );
        assert_eq!(after.outcomes.count(Outcome::Ok(SloVerdict::Met)), 1);
        let ps = p.calls.lock().unwrap();
        let ds = d.calls.lock().unwrap();
        if local {
            assert!(ds[1]["kv_transfer_params"]
                .get("pd_local_max_miss_tokens")
                .is_some());
            assert_eq!(ps.len(), 1 + usize::from(reject));
        } else {
            assert!(ps[1]["kv_transfer_params"]
                .get("remote_request_id")
                .is_some());
            assert!(ps[2]["kv_transfer_params"]
                .get("remote_request_id")
                .is_none());
            assert_eq!(ps.len(), 3);
        }
    }
}

#[tokio::test]
async fn grpc_prefill_offers_and_output_timing_cover_stream_and_unary() {
    let prefill = MockVllmRsServer::spawn_with_state(MockVllmRs {
        finish_kv_transfer_params: Some(json!({
            "do_remote_prefill": true, "remote_engine_id": "P", "remote_block_ids": [[1]],
            "remote_host": "localhost", "remote_port": 5600, "tp_size": 1
        })),
        ..Default::default()
    })
    .await;
    let decode = MockVllmRsServer::spawn_with_state(MockVllmRs {
        frames: Some(vec![(String::new(), vec![7]), ("done".into(), vec![8])]),
        ..Default::default()
    })
    .await;
    // gRPC routing and the separate HTTP exporter share a configured canonical model.
    use vllm_router_rs::scaling::collect::{EngineTarget, MetricsStatus, WorkerCollector};
    let exporter = warm_worker(false, false).await;
    let engine = EngineTarget {
        base_url: decode.grpc_url.clone(),
        rank: 0,
        model: MODEL.into(),
        incarnation: "decode".into(),
    };
    let wrong_model = EngineTarget {
        model: "unknown".into(),
        ..engine.clone()
    };
    let origins = [(decode.grpc_url.clone(), exporter.url.clone())].into();
    let mut collector =
        WorkerCollector::new(reqwest::Client::new(), None, Arc::new(FakeClock::default()));
    let telemetry = collector.collect(&[engine, wrong_model], &origins).await;
    assert_eq!(telemetry[0].running, Some(0));
    assert_eq!(
        telemetry[1].metrics_status,
        MetricsStatus::MissingRankOrModel
    );
    let app = app_state(
        Some((&prefill.grpc_url, &decode.grpc_url)),
        None,
        Default::default(),
    )
    .await;
    let router = app.router.as_ref();
    router
        .as_any()
        .downcast_ref::<VllmPDRouter>()
        .unwrap()
        .pin_test_token_ids(vec![99]);
    let clock = Arc::new(FakeClock::default());
    let ingress = Ingress::new(clock.clone(), SloSpec::default());
    for stream in [false, true] {
        let response = dispatch(
            router,
            &ingress,
            json!({
                "model":MODEL,"prompt":[1,2,3],"stream":stream,"return_token_ids":true
            }),
        )
        .await;
        // Wait for the producer (or the already collected unary result) while
        // leaving the response body entirely unpolled.
        let mut samples = 0;
        let mut gaps = 0;
        let mut offers = 0;
        let mut tokens = 0;
        until(async {
            loop {
                let w = ingress.rotate();
                samples += w.first_output.sample_count();
                gaps += w.output_gap.sample_count();
                offers += w.prefill_offers.exact_requests;
                tokens += w.prefill_offers.exact_prompt_tokens;
                assert_eq!(w.live_end(), 1);
                if gaps > 0 {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        })
        .await;
        assert_eq!((samples, gaps, offers, tokens), (1, 1, 1, 3));
        clock.advance(30_000);
        let bytes = to_bytes(response.into_body(), 65_536).await.unwrap();
        if stream {
            assert!(bytes.ends_with(b"data: [DONE]\n\n"));
        } else {
            assert_eq!(
                serde_json::from_slice::<Value>(&bytes).unwrap()["choices"][0]["token_ids"],
                json!([7, 8])
            );
        }
        let done = ingress.rotate();
        assert_eq!(done.outcomes.count(Outcome::Ok(SloVerdict::Met)), 1);
        assert_eq!(done.live_end(), 0);
    }
}

fn scope_config(bindings: &[(&str, &str)]) -> ScalingConfig {
    let scopes = bindings
        .iter()
        .map(|(id, model)| json!({"id":id,"binding":{"model":model}}))
        .collect::<Vec<_>>();
    serde_json::from_value(json!({"interval_ms":3_600_000,"scopes":scopes})).unwrap()
}

async fn mount(state: &AppState, config: ScalingConfig) -> (Router, Arc<ScalingRuntime>) {
    let runtime = state.start_scaling(config).unwrap().unwrap();
    // A manual refresh can win the collector lock before the first timer tick.
    // Wait for that initial cut so the next refresh includes every test request.
    until(async {
        while runtime.evaluation("chat").unwrap().snapshot.key.sequence == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    let app = build_app_with_options(
        Arc::new(state.clone()),
        1 << 20,
        vec![],
        vec![],
        true,
        AppMiddleware {
            scaling: Some(runtime.clone()),
            ..Default::default()
        },
    );
    (app, runtime)
}

async fn send(app: &Router, mut request: Request<Body>, authorized: bool) -> Response {
    if authorized {
        request
            .headers_mut()
            .insert(header::AUTHORIZATION, "Bearer one-key".parse().unwrap());
    }
    app.clone().oneshot(request).await.unwrap()
}

fn admin(method: Method, path: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(path)
        .body(Body::empty())
        .unwrap()
}

async fn json_body(response: Response) -> Value {
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn igw_scope_reports_real_dispatch_and_rejects_an_inflight_membership_change() {
    const SCOPE: &str = "/scaling/v1/scopes/chat?view=units";
    let (mut prefill, decode) = tokio::join!(warm_worker(true, false), warm_worker(false, false));
    let config = RouterConfig {
        api_key_validation_urls: vec!["http://unused.invalid".into()],
        ..Default::default()
    };
    let mut state = app_state(None, None, config).await;
    state
        .context
        .api_key_cache
        .write()
        .await
        .insert("one-key".into(), true);
    let ctx = &state.context;
    let manager = Arc::new(RouterManager::new(
        ctx.router_config.clone(),
        ctx.client.clone(),
        ctx.worker_registry.clone(),
        ctx.policy_registry.clone(),
    ));
    manager.register_router(RouterId::new("http-pd".into()), state.router.clone());
    state.router = manager.clone();
    state.router_manager = Some(manager);
    for (worker, role) in [
        (
            &prefill,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ),
        (&decode, WorkerType::Decode),
    ] {
        ctx.worker_registry.register(Arc::new(
            BasicWorker::new(worker.url.clone(), role)
                .with_labels([("model_id".into(), MODEL.into())].into()),
        ));
    }
    let (app, runtime) = mount(&state, scope_config(&[("chat", MODEL)])).await;
    let denied = send(&app, admin(Method::GET, SCOPE), false).await;
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(denied.headers()[header::CACHE_CONTROL], "no-store");
    let disabled = common::test_app::create_test_app_with_context(
        state.router.clone(),
        ctx.clone(),
        &ctx.router_config,
    );
    // The disabled application forwards even admin-looking paths to its ordinary router.
    let forwarded = send(&disabled, admin(Method::GET, SCOPE), true).await;
    assert_ne!(
        forwarded
            .headers()
            .get(header::CACHE_CONTROL)
            .and_then(|h| h.to_str().ok()),
        Some("no-store")
    );
    let scopes = json_body(send(&app, admin(Method::GET, "/scaling/v1/scopes"), true).await).await;
    assert_eq!(scopes["scopes"][0]["snapshot_key"]["scope"], "chat");
    for path in ["/scaling/v1/scopes", "/scaling/v1/scopes/chat/feedback"] {
        assert_eq!(
            send(&app, admin(Method::PUT, path), true).await.status(),
            StatusCode::NOT_FOUND
        );
    }
    assert_eq!(
        send(&app, admin(Method::GET, "/scaling/v1/scopes/unknown"), true)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let prompt = json!([11, 12, 13]);
    for body in [
        json!({"model":MODEL,"prompt":prompt}),
        json!({"prompt":prompt}),
    ] {
        let req = common::http::post("/v1/completions", body.to_string());
        assert_eq!(
            json_body(send(&app, req, true).await).await["choices"][0]["text"],
            "hi"
        );
    }
    for worker in [&prefill, &decode] {
        let calls = worker.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(calls.iter().all(|req| req["prompt"] == prompt));
    }
    let window = runtime.refresh("chat").await.unwrap();
    let observed = &window.snapshot.routes["/v1/completions"];
    assert_eq!(
        (
            observed.arrivals,
            observed.live_end(),
            observed.prefill_offers.exact_prompt_tokens
        ),
        (2, 0, 6)
    );
    let status = send(&app, admin(Method::GET, SCOPE), true).await;
    assert_eq!(status.headers()[header::CACHE_CONTROL], "no-store");
    let status = json_body(status).await;
    assert_eq!(status["snapshot_key"]["scope"], "chat");
    assert_eq!(status["actuation_enabled"], false);
    assert!(status["requested_units"].is_null());
    assert_eq!(status["recommendation"]["decode"]["reason"], "observe_only");
    assert_eq!(status["achieved_slo"]["outcomes"]["unobservable"], 2);
    for (role, url) in [("prefill", &prefill.url), ("decode", &decode.url)] {
        let unit = status["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["role"] == role)
            .unwrap();
        assert_eq!(unit["id"].as_str(), Some(url.as_str()));
        assert_eq!(unit["engines"][0]["running"], 0);
        assert_eq!(unit["engines"][0]["metrics_status"], "observed");
        assert_eq!(status["observed"][role]["routable_units"], 1);
    }

    // Remove the sampled worker while its metrics response is suspended.
    let previous = *prefill.metrics_scrapes.borrow();
    prefill.metrics_paused.send_replace(true);
    let collecting = tokio::spawn(async move { runtime.refresh("chat").await.unwrap() });
    until(prefill.metrics_scrapes.wait_for(|n| *n > previous))
        .await
        .unwrap();
    ctx.worker_registry.remove_by_url(&prefill.url).unwrap();
    prefill.metrics_paused.send_replace(false);
    let invalid = collecting.await.unwrap();
    assert!(invalid.snapshot.membership_observed_at_ms.is_none());
    assert!(invalid
        .snapshot
        .units
        .iter()
        .flat_map(|u| &u.engines)
        .all(|e| e.telemetry.observed_at_ms.is_none()));
}

#[tokio::test]
async fn parsed_pool_attribution_early_rejections_and_overlapping_physical_workers() {
    let bindings = [("chat", "org/a"), ("code", "org/b")];
    let state = app_state(None, None, Default::default()).await;
    let (app, runtime) = mount(&state, scope_config(&bindings)).await;
    for (path, model) in [
        ("/v1/completions", "org/b"),
        ("/v1/responses", "org/a"),
        ("/v1/completions", "unconfigured"),
    ] {
        let mut req = common::http::post(path, json!({"model":model,"prompt":"hi"}).to_string());
        req.headers_mut()
            .insert(header::HOST, "chat".parse().unwrap());
        let response = send(&app, req, false).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        to_bytes(response.into_body(), 4096).await.unwrap();
    }
    runtime.refresh("chat").await.unwrap();
    for (id, _) in bindings {
        let window = runtime.evaluation(id).unwrap();
        assert_eq!(window.snapshot.ingress.arrivals, 0);
        assert!(window.snapshot.unattributed_capacity_pressure);
        assert!(window.snapshot.membership_observed_at_ms.is_some());
    }
    state
        .context
        .worker_registry
        .register(Arc::new(BasicWorker::new(
            "http://127.0.0.1:1".into(),
            WorkerType::Decode,
        )));
    assert!(state
        .start_scaling(scope_config(&bindings))
        .unwrap()
        .is_some());
    runtime.refresh("chat").await.unwrap();
    for (id, _) in bindings {
        assert!(!runtime.evaluation(id).unwrap().snapshot.exclusive);
    }
    let config = RouterConfig {
        max_concurrent_requests: 0,
        rate_limit_tokens_per_second: Some(1),
        ..Default::default()
    };
    let mut limited = app_state(None, None, config).await;
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    limited.concurrency_queue_tx = Some(tx.clone());
    let (app, runtime) = mount(&limited, scope_config(&bindings)).await;
    let request = || {
        common::http::post(
            "/v1/completions",
            json!({"model":"org/a","prompt":"hi"}).to_string(),
        )
    };
    let queued = tokio::spawn(app.clone().oneshot(request()));
    until(async {
        while tx.capacity() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(
        runtime
            .refresh("chat")
            .await
            .unwrap()
            .snapshot
            .unattributed_capacity_pressure
    );
    let response = send(&app, request(), false).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    drop(response);
    queued.abort();
    runtime.refresh("chat").await.unwrap();
    for (id, _) in bindings {
        let window = runtime.evaluation(id).unwrap();
        assert_eq!(window.snapshot.ingress.arrivals, 0);
        assert!(window.snapshot.unattributed_capacity_pressure);
    }
}
