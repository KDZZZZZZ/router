#![cfg(all(feature = "cpu", feature = "ready"))]

//! Observe the real P/D transports with in-process workers and a logical clock.
mod common;

use std::sync::Arc;

use axum::body::to_bytes;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use vllm_router_rs::{
    config::{PolicyConfig, RouterConfig, RoutingMode},
    policies::PolicyFactory,
    protocols::spec::CompletionRequest,
    routers::{http::vllm_pd_router::VllmPDRouter, RouterTrait},
    scaling::{
        contract::{FakeClock, Outcome, SloSpec, SloVerdict},
        ingress::Ingress,
    },
};

use common::mock_vllm_rs::{MockVllmRs, MockVllmRsServer};

async fn router(prefill: &str, decode: &str, program: Option<Value>) -> VllmPDRouter {
    let prefills = vec![(prefill.to_string(), None)];
    let decodes = vec![decode.to_string()];
    let config = RouterConfig {
        mode: RoutingMode::VllmPrefillDecode {
            prefill_urls: prefills.clone(),
            decode_urls: decodes.clone(),
            prefill_policy: Some(PolicyConfig::RoundRobin),
            decode_policy: Some(PolicyConfig::RoundRobin),
            discovery_address: None,
        },
        program_scheduling: program.map(|value| serde_json::from_value(value).unwrap()),
        worker_startup_timeout_secs: 5,
        disable_circuit_breaker: true,
        ..Default::default()
    };
    let ctx = common::create_test_context(config);
    let policies = &ctx.policy_registry;
    let affinity = policies.kv_affinity_table();
    let policy = || PolicyFactory::create_from_config(&PolicyConfig::RoundRobin, Some(&affinity));
    policies.set_prefill_policy(policy());
    policies.set_decode_policy(policy());
    VllmPDRouter::new(prefills, decodes, None, &ctx)
        .await
        .unwrap()
}

async fn dispatch(router: &VllmPDRouter, ingress: &Arc<Ingress>, body: Value) -> Response {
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
        Router,
    };
    let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = calls.clone();
    let (metrics_tx, metrics_scrapes) = tokio::sync::watch::channel(0);
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/get_server_info", get(|| async { Json(json!({"model_id":"test","data_parallel_size":1})) }))
        .route("/v1/models", get(|| async { Json(json!({"data":[{"id":"test"}]})) }))
        .route("/metrics", get(move || {
            metrics_tx.send_modify(|n| *n += 1);
            async {
            "vllm:kv_cache_usage_perc{engine=\"0\"} 0\nvllm:num_requests_running{engine=\"0\"} 0\nvllm:num_requests_waiting{engine=\"0\"} 0\n"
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
        let router = router(&p.url, &d.url, Some(warm_config(local))).await;
        // Local pricing requires fresh running load. By the second scrape
        // the preceding tick has published its observation.
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            d.metrics_scrapes.wait_for(|n| *n >= 2),
        )
        .await
        .unwrap()
        .unwrap();
        let clock = Arc::new(FakeClock::default());
        let ingress = Ingress::new(clock.clone(), SloSpec::default());
        let request = |prompt: &[u32], stream| {
            json!({
                "model":"test","prompt":prompt,"max_tokens":4,"return_token_ids":true,
                "vllm_xargs":{"agentic_context":{"program_id":"turns","kv_retention_ttl_seconds":1}},
                "stream":stream,"stream_options":{"include_usage":true}
            })
        };
        let seed = dispatch(&router, &ingress, request(&[1, 2, 3], false)).await;
        to_bytes(seed.into_body(), 65_536).await.unwrap();
        assert_eq!(ingress.rotate().prefill_offers.exact_prompt_tokens, 3);

        let reply = dispatch(&router, &ingress, request(&[1, 2, 3, 42, 5], true)).await;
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
    let router = router(&prefill.grpc_url, &decode.grpc_url, None).await;
    router.pin_test_token_ids(vec![99]);
    let clock = Arc::new(FakeClock::default());
    let ingress = Ingress::new(clock.clone(), SloSpec::default());
    for stream in [false, true] {
        let response = dispatch(
            &router,
            &ingress,
            json!({
                "model":"test-model","prompt":[1,2,3],"stream":stream,"return_token_ids":true
            }),
        )
        .await;
        // Wait for the producer (or the already collected unary result) while
        // leaving the response body entirely unpolled.
        let mut samples = 0;
        let mut gaps = 0;
        let mut offers = 0;
        let mut tokens = 0;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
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
        .await
        .unwrap();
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

#[tokio::test]
async fn grpc_discovery_and_mapped_http_metrics_describe_one_engine() {
    use vllm_router_rs::scaling::collect::{
        EngineTarget, MetricsStatus, ProbeStatus, WorkerCollector,
    };

    let worker = MockVllmRsServer::spawn().await;
    let endpoint = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let metrics_base = format!("http://{}", endpoint.local_addr().unwrap());
    let metrics_app = axum::Router::new().route(
        "/metrics",
        axum::routing::get(|| async {
            "vllm:num_requests_running{engine=\"0\",model_name=\"mock-model\"} 7\n"
        }),
    );
    let metrics_task =
        tokio::spawn(async move { axum::serve(endpoint, metrics_app).await.unwrap() });
    let mut engine = EngineTarget {
        base_url: worker.grpc_url.clone(),
        rank: 0,
        model: "mock-model".into(),
        incarnation: "static-generation-1".into(),
    };
    let mut collector =
        WorkerCollector::new(reqwest::Client::new(), None, Arc::new(FakeClock::default()));
    let mut mappings = std::collections::BTreeMap::new();
    let without_mapping = collector
        .collect(std::slice::from_ref(&engine), &mappings, None)
        .await
        .remove(0);
    assert_eq!(
        without_mapping.metrics_status,
        MetricsStatus::NoMetricsMapping
    );
    assert_eq!(
        without_mapping.capability_status.server_info.status,
        ProbeStatus::Observed
    );
    assert_eq!(
        without_mapping.capability_status.models.status,
        ProbeStatus::Observed
    );
    assert_eq!(without_mapping.engine_version.as_deref(), Some("mock"));
    assert_eq!(without_mapping.model_eligible, Some(true));

    mappings.insert(worker.grpc_url.clone(), metrics_base);
    let mapped = collector
        .collect(std::slice::from_ref(&engine), &mappings, None)
        .await
        .remove(0);
    assert_eq!(mapped.metrics_status, MetricsStatus::Observed);
    assert_eq!(mapped.running, Some(7));
    engine.model = "other".into();
    let mismatch = collector
        .collect(&[engine], &mappings, None)
        .await
        .remove(0);
    assert_eq!(mismatch.model_eligible, Some(false));
    assert_eq!(mismatch.running, None);
    metrics_task.abort();
}
