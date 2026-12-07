use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::RwLock;

use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;
use tokio::sync::Notify;

use super::*;
use crate::scaling::contract::FakeClock;

fn target(base: &str, rank: usize) -> EngineTarget {
    EngineTarget {
        base_url: base.into(),
        rank,
        model: "m".into(),
        incarnation: "pod-A:0".into(),
    }
}

async fn serve(routes: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    (
        format!("http://{address}"),
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() }),
    )
}

fn metrics_text(n: u64) -> String {
    let mut text = String::new();
    for (name, extra, value) in [
        ("num_requests_running", "", 2),
        ("num_requests_waiting", "", 5),
        ("num_requests_waiting_by_reason", ",reason=\"capacity\"", 3),
        (
            "prompt_tokens_by_source_total",
            ",source=\"local_compute\"",
            5 * n,
        ),
        (
            "prompt_tokens_by_source_total",
            ",source=\"local_cache_hit\"",
            3 * n,
        ),
        (
            "prompt_tokens_by_source_total",
            ",source=\"external_kv_transfer\"",
            2 * n,
        ),
        ("generation_tokens_total", "", 6 * n),
        ("request_success_total", ",finished_reason=\"stop\"", 2 * n),
        ("request_success_total", ",finished_reason=\"length\"", n),
        ("spec_decode_num_accepted_tokens_total", "", 3 * n),
        ("spec_decode_num_drafts_total", "", 2 * n),
        ("time_to_first_token_seconds_bucket", ",le=\"0.05\"", n),
        ("time_to_first_token_seconds_bucket", ",le=\"0.1\"", 3 * n),
        ("time_to_first_token_seconds_bucket", ",le=\"+Inf\"", 4 * n),
        ("inter_token_latency_seconds_bucket", ",le=\"0.02\"", 5 * n),
        ("inter_token_latency_seconds_bucket", ",le=\"+Inf\"", 6 * n),
    ] {
        use std::fmt::Write;
        writeln!(
            &mut text,
            "vllm:{name}{{engine=\"0\",model_name=\"m\"{extra}}} {value}.0"
        )
        .unwrap();
    }
    text
}

fn sample(text: &str) -> Sample {
    metrics::parse(text).samples[&0]["m"]
        .as_ref()
        .unwrap()
        .clone()
}

#[test]
fn same_incarnation_deltas_have_one_prompt_basis_and_disjoint_histograms() {
    let before = sample(&metrics_text(2));
    let now = sample(&metrics_text(3));
    let mut facts = EngineTelemetry::default();
    now.interval(&before, &mut facts, 42).unwrap();
    let delta = facts.token_deltas.unwrap();
    assert_eq!(
        (
            delta.prompt_total_delta,
            delta.prompt_cached_delta,
            delta.prompt_external_kv_delta
        ),
        (Some(10), Some(5), Some(2))
    );
    assert_eq!(
        (delta.local_compute(), delta.local_cache_hit()),
        (Some(5), Some(3))
    );
    assert_eq!(
        (delta.generation_delta, delta.finished_requests_delta),
        (Some(6), Some(3))
    );
    assert_eq!(facts.spec_accept_length, Some(2.5));
    assert_eq!(
        facts.native_ttft.unwrap(),
        NativeHistogram {
            upper_bounds_seconds: vec![0.05, 0.1],
            counts: vec![1, 2, 1]
        }
    );
    assert_eq!(facts.native_itl.unwrap().counts, [5, 1]);

    let unchanged = &mut EngineTelemetry::default();
    before.interval(&before, unchanged, 52).unwrap();
    assert_eq!(unchanged.spec_accept_length, None);
    assert_eq!(
        unchanged.token_deltas.as_ref().unwrap().generation_delta,
        Some(0)
    );
}

#[test]
fn rejects_reset_in_individual_series_and_inconsistent_redundant_accounting() {
    let initial = metrics_text(2);
    let current = metrics_text(3);
    let initial_with_total =
        format!("{initial}vllm:prompt_tokens_total{{engine=\"0\",model_name=\"m\"}} 20\n");
    let inconsistent =
        format!("{current}vllm:prompt_tokens_total{{engine=\"0\",model_name=\"m\"}} 40\n");
    for (before, now) in [
        (
            initial.as_str(),
            current.replace(
                "finished_reason=\"stop\"} 6.0",
                "finished_reason=\"stop\"} 1.0",
            ),
        ),
        (
            initial.as_str(),
            current.replace("le=\"0.05\"} 3.0", "le=\"0.05\"} 1.0"),
        ),
        (initial_with_total.as_str(), inconsistent),
    ] {
        let mut facts = EngineTelemetry::default();
        assert!(sample(&now)
            .interval(&sample(before), &mut facts, 10)
            .is_err());
        assert_eq!(facts.interval_start_ms, None);
        assert_eq!(facts.token_deltas, None);
    }
}

#[test]
fn no_default_rank_model_or_duplicate_gauge_and_no_impossible_waiting_split() {
    let text = concat!(
        "vllm:num_requests_running{engine=\"bogus\",model_name=\"m\"} 33\n",
        "vllm:num_requests_running{engine=\"3\",engine=\"0\",model_name=\"m\"} 33\n",
        "vllm:num_requests_running{engine=\"0\",model_name=\"other\",model_name=\"m\"} 44\n",
        "vllm:num_requests_running{engine=0,model_name=\"m\"} 55\n",
        "vllm:num_requests_running{model_name=\"m\"} 22\n",
        "vllm:num_requests_running{engine=\"0\"} 11\n",
        "vllm:num_requests_running{engine=\"1\",model_name=\"other\"} 1.0\n",
        "vllm:num_requests_running{engine=\"2\",model_name=\"m\"} 2\n",
        "vllm:num_requests_running{engine=\"2\",model_name=\"m\"} 3\n",
        "vllm:num_requests_waiting{engine=\"3\",model_name=\"m\"} 4\n",
        "vllm:num_requests_waiting_by_reason{engine=\"3\",model_name=\"m\",reason=\"capacity\"} 5\n",
        "vllm:num_requests_running{engine=\"4\",model_name=\"m\"} 1.5\n",
        "vllm:kv_cache_usage_perc{engine=\"5\",model_name=\"m\"} NaN\n",
        "vllm:kv_cache_usage_perc{engine=\"6\",model_name=\"m\"} 1.1\n",
    );
    let parsed = metrics::parse(text);
    for rank in [0, 1] {
        assert_eq!(
            WorkerCollector::engine_sample(
                &target("http://w", rank),
                &parsed,
                0,
                &mut EngineTelemetry::default()
            )
            .unwrap_err(),
            MetricsStatus::MissingRankOrModel
        );
    }
    for rank in [2, 3, 4, 5, 6] {
        assert_eq!(
            WorkerCollector::engine_sample(
                &target("http://w", rank),
                &parsed,
                0,
                &mut EngineTelemetry::default()
            )
            .unwrap_err(),
            MetricsStatus::InvalidSample
        );
    }
}

#[test]
fn grpc_control_aggregate_gpu_blocks_are_never_copied_to_each_dp_rank() {
    use crate::backend::pb::{ParallelismInfo, ServerInfo};
    for width in [1, 4] {
        let mut caps = probes::Capabilities::default();
        caps.grpc_server(
            ServerInfo {
                parallelism: Some(ParallelismInfo {
                    data_parallel_size: width,
                    data_parallel_rank: 0,
                    ..Default::default()
                }),
                total_kv_blocks: 100,
                kv_block_size: 16,
                max_batched_tokens: 64,
                ..Default::default()
            },
            50,
        );
        let rank_zero = caps.project(&target("grpc://w", 0));
        assert_eq!(
            rank_zero.limits.max_kv_tokens,
            if width == 1 {
                Limit::new(1600, LimitSource::GrpcControl).map(|v| v.received(50))
            } else {
                None
            }
        );
        assert_eq!(
            rank_zero.limits.max_num_batched_tokens,
            Limit::new(64, LimitSource::GrpcControl).map(|v| v.received(50))
        );
        assert_eq!(
            caps.project(&target("grpc://w", 1)).limits,
            EngineLimits::default()
        );
    }
}

#[tokio::test]
async fn http_capabilities_stock_fallback_and_per_tick_endpoint_dedup() {
    let gets = Arc::new(AtomicUsize::new(0));
    let observed = gets.clone();
    let routes = Router::new()
        .route("/v1/models", get(|| async { Json(json!({"data":[{"id":"m"}]})) }))
        .route("/version", get(|| async { Json(json!({"version":"0.31"})) }))
        .route("/metrics", get(move || {
            observed.fetch_add(1, Ordering::Relaxed);
            async {
                concat!("vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 2\n",
                    "vllm:num_requests_running{engine=\"1\",model_name=\"m\"} 1\n",
                    "vllm:cache_config_info{engine=\"0\",kv_cache_size_tokens=\"800\",num_gpu_blocks=\"8\",block_size=\"8\"} 1\n",
                    "vllm:cache_config_info{engine=\"1\",num_gpu_blocks=\"4\",block_size=\"8\"} 1\n")
            }
        }));
    let (base, task) = serve(routes).await;
    let targets = [target(&base, 0), target(&base, 1), target(&base, 2)];
    let clock = Arc::new(FakeClock::default());
    clock.advance(77);
    let profile = EngineLimits {
        max_kv_tokens: Limit::new(100, LimitSource::Profile),
        max_num_batched_tokens: Limit::new(256, LimitSource::Profile),
    };
    let mut collector = WorkerCollector::new(reqwest::Client::new(), None, clock);
    let facts = collector
        .collect(&targets, &Default::default(), Some(&profile))
        .await;
    assert_eq!(gets.load(Ordering::Relaxed), 1);
    assert_eq!((facts[0].running, facts[1].running), (Some(2), Some(1)));
    assert_eq!(facts[0].model_eligible, Some(true));
    assert_eq!(
        facts[0].capability_status.server_info.status,
        ProbeStatus::Unsupported
    );
    assert_eq!(
        facts[0].capability_status.kv_layout.status,
        ProbeStatus::Unsupported
    );
    assert_eq!(facts[0].engine_version.as_deref(), Some("0.31"));
    assert_eq!(
        facts[0].limits.max_kv_tokens,
        Limit::new(800, LimitSource::CacheConfig).map(|v| v.received(77))
    );
    assert_eq!(
        facts[1].limits.max_kv_tokens,
        Limit::new(32, LimitSource::CacheConfig).map(|v| v.received(77))
    );
    assert_eq!(
        facts[1].limits.max_num_batched_tokens,
        profile.max_num_batched_tokens
    );
    assert_eq!(
        (facts[0].observed_at_ms, facts[2].observed_at_ms),
        (Some(77), None)
    );
    assert_eq!(facts[2].metrics_status, MetricsStatus::MissingRankOrModel);
    let mut replacement = target(&base, 0);
    replacement.incarnation.push_str("/replacement");
    let ambiguous = collector
        .collect(&[target(&base, 0), replacement], &BTreeMap::new(), None)
        .await;
    assert!(ambiguous
        .iter()
        .all(|slot| slot.metrics_status == MetricsStatus::AmbiguousTarget
            && slot.observed_at_ms.is_none()));
    let shared = target(&base, 0);
    let same = collector
        .collect(&[shared.clone(), shared], &BTreeMap::new(), None)
        .await;
    assert!(same.iter().all(|slot| slot.running == Some(2)));
    task.abort();
}

#[tokio::test]
async fn dev_server_info_identity_rank_layout_and_membership_fence_intervals() {
    let generation = Arc::new(AtomicU64::new(1));
    let version = Arc::new(RwLock::new("A"));
    let routes = Router::new()
        .route("/metrics", get({
            let generation = generation.clone();
            move || { let n = generation.load(Ordering::Relaxed); async move { metrics_text(n) } }
        }))
        .route("/kv_routing_capabilities", get(|| async { Json(json!({"schema_version":1,"ranks":[{"rank":0,"model":"m"}]})) }))
        .route("/server_info", get({
            let version = version.clone();
            move |uri: axum::http::Uri| {
                assert_eq!(uri.query(), Some("config_format=json"));
                let id = *version.read().unwrap();
                async move { Json(json!({"vllm_config":{"instance_id":id,"scheduler_config":{"max_num_batched_tokens":32}}})) }
            }
        }));
    let (base, task) = serve(routes).await;
    let mut targets = [target(&base, 0)];
    let clock = Arc::new(FakeClock::default());
    let mut collector = WorkerCollector::new(reqwest::Client::new(), None, clock.clone());
    let mappings = BTreeMap::new();
    for (n, server, pod, interval) in [
        (1, "A", "pod:0", false),
        (2, "A", "pod:0", true),
        (3, "B", "pod:0", false),
        (4, "B", "pod:1", false),
        (1, "B", "pod:1", false),
        (2, "B", "pod:1", true),
    ] {
        generation.store(n, Ordering::Relaxed);
        *version.write().unwrap() = server;
        targets[0].incarnation = pod.to_owned();
        clock.advance(2000);
        let window = collector.collect(&targets, &mappings, None).await.remove(0);
        assert_eq!(window.metrics_status, MetricsStatus::Observed);
        assert_eq!(window.kv_layout_schema, Some(1));
        assert_eq!(
            window.limits.max_num_batched_tokens,
            Limit::new(32, LimitSource::ServerInfo).map(|v| v.received(clock.now_ms()))
        );
        assert_eq!(window.waiting_other(), Some(2));
        assert_eq!(window.interval_start_ms.is_some(), interval);
        assert_eq!(window.token_deltas.is_some(), interval);
    }
    task.abort();
}

#[tokio::test]
async fn stamps_fast_scrape_before_sibling_responds() {
    // No capability routes exist on these workers. Only successful body
    // receipts call this clock, so the slow worker can wait for the fast one.
    struct ReceiptClock {
        time: AtomicU64,
        fast_received: Notify,
    }
    impl Clock for ReceiptClock {
        fn now_ms(&self) -> u64 {
            let value = self.time.load(Ordering::SeqCst);
            self.fast_received.notify_one();
            value
        }
    }
    let clock = Arc::new(ReceiptClock {
        time: AtomicU64::new(100),
        fast_received: Notify::new(),
    });
    let (fast, fast_task) =
        serve(Router::new().route("/metrics", get(|| async { metrics_text(1) }))).await;
    let (slow, slow_task) = serve(Router::new().route(
        "/metrics",
        get({
            let clock = clock.clone();
            move || {
                let clock = clock.clone();
                async move {
                    clock.fast_received.notified().await;
                    clock.time.store(500, Ordering::SeqCst);
                    metrics_text(2)
                }
            }
        }),
    ))
    .await;
    let mut collector = WorkerCollector::new(reqwest::Client::new(), None, clock);
    let values = collector
        .collect(
            &[target(&fast, 0), target(&slow, 0)],
            &BTreeMap::new(),
            None,
        )
        .await;
    assert_eq!(
        (values[0].observed_at_ms, values[1].observed_at_ms),
        (Some(100), Some(500))
    );
    fast_task.abort();
    slow_task.abort();
}

#[tokio::test]
async fn caps_chunked_body_and_requires_http_mapping_for_grpc() {
    let (base, task) = serve(Router::new().route(
        "/metrics",
        get(|| async {
            axum::body::Body::from_stream(stream::iter([
                Ok::<_, std::io::Error>("1234"),
                Ok("5678"),
            ]))
        }),
    ))
    .await;
    let collector =
        WorkerCollector::new(reqwest::Client::new(), None, Arc::new(FakeClock::default()));
    assert_eq!(
        collector
            .transport
            .get(&format!("{base}/metrics"), 7)
            .await
            .unwrap_err(),
        ProbeStatus::InvalidResponse
    );
    let mut mapping = BTreeMap::new();
    let grpc = "grpc://worker:8080";
    assert_eq!(metrics_base(grpc, &mapping), None);
    mapping.insert(grpc.into(), base.clone());
    assert_eq!(metrics_base(grpc, &mapping), Some(base.as_str()));
    task.abort();
}
