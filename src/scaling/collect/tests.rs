use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use axum::{routing::get, Router};
use tokio::sync::Notify;

use super::*;
use crate::scaling::contract::FakeClock;

fn target(base: &str, rank: usize) -> EngineTarget {
    EngineTarget {
        base_url: base.into(),
        rank,
        model: "m".into(),
        incarnation: "pod:0".into(),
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

fn sample(n: u64) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    let source = "prompt_tokens_by_source_total";
    for (name, labels, value) in [
        ("num_requests_running", "", 2),
        ("num_requests_waiting", "", 5),
        ("num_requests_waiting_by_reason", ",reason=\"capacity\"", 3),
        (source, ",source=\"local_compute\"", 5 * n),
        (source, ",source=\"local_cache_hit\"", 3 * n),
        (source, ",source=\"external_kv_transfer\"", 2 * n),
        ("generation_tokens_total", "", 6 * n),
        ("request_success_total", ",finished_reason=\"stop\"", 2 * n),
        ("request_success_total", ",finished_reason=\"length\"", n),
        ("prefix_cache_hits_total", "", 3 * n),
        ("prefix_cache_queries_total", "", 8 * n),
        ("inter_token_latency_seconds_bucket", ",le=\"0.02\"", 5 * n),
        ("inter_token_latency_seconds_bucket", ",le=\"+Inf\"", 6 * n),
    ] {
        writeln!(
            text,
            "vllm:{name}{{engine=\"0\",model_name=\"m\"{labels}}} {value}.0"
        )
        .unwrap();
    }
    text
}

fn interval(before: &str, now: &str) -> Result<EngineTelemetry, ()> {
    let read = |text: &str| metrics::parse(text).samples[&0]["m"].clone();
    let mut facts = EngineTelemetry::default();
    read(now)?.interval(&read(before)?, &mut facts, 50)?;
    Ok(facts)
}

#[test]
fn prompt_basis_prefix_deltas_and_pooled_native_bucket_quantile() {
    let (before, now) = (sample(2), sample(3));
    let facts = interval(&before, &now).unwrap();
    let delta = facts.token_deltas.unwrap();
    assert_eq!(delta.prompt_total_delta, Some(10));
    assert_eq!(delta.prompt_cached_delta, Some(5));
    assert_eq!(delta.local_compute(), Some(5));
    assert_eq!(delta.generation_delta, Some(6));
    assert_eq!(delta.finished_requests_delta, Some(3));
    assert_eq!(delta.prefix_hits_delta, Some(3));
    assert_eq!(delta.prefix_queries_delta, Some(8));
    let a = facts.native_itl.unwrap();
    assert_eq!(a.counts, [5, 1]);
    let b = NativeHistogram {
        counts: vec![54, 0],
        ..a.clone()
    };
    let estimate = NativeHistogram::pooled_quantile([&a, &b], 0.9, 60).unwrap();
    assert!((estimate - 0.02 * 54.0 / 59.0).abs() < 1e-9);
    assert_eq!(NativeHistogram::pooled_quantile([&a], 0.9, 1), None);
    assert_eq!(NativeHistogram::pooled_quantile([&a, &b], 0.9, 61), None);
    let incompatible = NativeHistogram {
        upper_bounds_seconds: vec![0.1],
        ..b
    };
    assert_eq!(
        NativeHistogram::pooled_quantile([&a, &incompatible], 0.5, 1),
        None
    );
    let direct = |n| {
        format!(
            r#"vllm:prompt_tokens_by_source_total{{engine="0",model_name="m",source="local_compute"}} {n}"#
        )
    };
    let direct_delta = interval(&direct(5), &direct(12))
        .unwrap()
        .token_deltas
        .unwrap();
    assert_eq!(direct_delta.local_compute(), Some(7));
}

#[test]
fn invalid_reset_duplicate_gauge_and_ambiguous_label_sets_are_rejected() {
    for broken in [
        sample(3).replace(
            "finished_reason=\"stop\"} 6.0",
            "finished_reason=\"stop\"} 1.0",
        ),
        sample(3).replace("le=\"0.02\"} 15.0", "le=\"0.02\"} 9.0"),
        sample(3).replace(
            "prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} 9.0",
            "prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} 100",
        ),
    ] {
        assert!(interval(&sample(2), &broken).is_err());
    }
    let text = concat!(
        "vllm:num_requests_running{engine=\"3\",engine=\"0\",model_name=\"m\"} 33\n",
        "vllm:num_requests_running{engine=\"0\",model_name=\"other\",model_name=\"m\"} 44\n",
        "vllm:num_requests_running{engine=0,model_name=\"m\"} 55\n",
        "vllm:num_requests_running{model_name=\"m\"} 22\n",
        "vllm:num_requests_running{engine=\"0\"} 11\n",
        "vllm:num_requests_running{engine=\"2\",model_name=\"m\"} 2\n",
        "vllm:num_requests_running{engine=\"2\",model_name=\"m\"} 3\n",
        "vllm:num_requests_waiting{engine=\"3\",model_name=\"m\"} 4\n",
        "vllm:num_requests_waiting_by_reason{engine=\"3\",model_name=\"m\",reason=\"capacity\"} 5\n",
        "vllm:kv_cache_usage_perc{engine=\"4\",model_name=\"m\"} NaN\n"
    );
    let escaped =
        r#"vllm:num_requests_running{model_name="org/m,with\"quote\\slash",engine="7"} 3"#;
    assert!(metrics::parse(escaped).samples[&7].contains_key(r#"org/m,with"quote\slash"#));
    let parsed = metrics::parse(text);
    assert!(!parsed.samples.contains_key(&0));
    for rank in [2, 3, 4] {
        assert!(parsed.samples[&rank]["m"].is_err());
    }
}

#[tokio::test]
async fn one_authenticated_scrape_per_origin_stamps_each_receipt_before_joining() {
    struct ReceiptClock {
        time: AtomicU64,
        fast: Notify,
    }
    impl Clock for ReceiptClock {
        fn now_ms(&self) -> u64 {
            let stamp = self.time.load(Ordering::SeqCst);
            self.fast.notify_one();
            stamp
        }
    }
    let clock = Arc::new(ReceiptClock {
        time: AtomicU64::new(100),
        fast: Notify::new(),
    });

    let hits = Arc::new(AtomicUsize::new(0));
    let seen = hits.clone();
    let routes = Router::new().fallback(get(
        move |uri: axum::http::Uri, headers: axum::http::HeaderMap| {
            seen.fetch_add(1, Ordering::SeqCst);
            async move {
                assert_eq!(uri.path(), "/metrics");
                assert_eq!(headers["authorization"], "Bearer secret");
                sample(2)
            }
        },
    ));
    let (base, task) = serve(routes).await;
    let slow_clock = clock.clone();
    let (slow, slow_task) = serve(Router::new().route(
        "/metrics",
        get(move || {
            let clock = slow_clock.clone();
            async move {
                clock.fast.notified().await;
                clock.time.store(500, Ordering::SeqCst);
                sample(2)
            }
        }),
    ))
    .await;
    let grpc = "grpc://worker";
    let mut workers = WorkerCollector::new(reqwest::Client::new(), Some("secret".into()), clock);
    let maps = BTreeMap::from([(
        format!("{grpc}/"),
        format!("{}/", base.replacen("http", "HTTP", 1)),
    )]);
    let readings = workers
        .collect(
            &[
                target(grpc, 0),
                target(grpc, 1),
                target("grpc://unmapped", 0),
                target(&slow, 0),
            ],
            &maps,
        )
        .await;
    assert_eq!(readings[0].running, Some(2));
    assert_eq!(readings[0].waiting_capacity, Some(3));
    assert_eq!(
        readings[1].metrics_status,
        MetricsStatus::MissingRankOrModel
    );
    assert_eq!(readings[2].metrics_status, MetricsStatus::NoMetricsMapping);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert_eq!(readings[0].observed_at_ms, Some(100));
    assert_eq!(readings[3].observed_at_ms, Some(500));
    let ambiguous = workers
        .collect(&[target(grpc, 0), target(&base, 0)], &maps)
        .await;
    assert!(ambiguous
        .iter()
        .all(|s| s.metrics_status == MetricsStatus::AmbiguousTarget && s.observed_at_ms.is_none()));
    task.abort();
    slow_task.abort();
}

#[tokio::test]
async fn restart_uid_counter_reset_and_failed_scrape_fence_intervals() {
    let response = Arc::new(std::sync::RwLock::new(String::new()));
    let served = response.clone();
    let (base, task) = serve(Router::new().route(
        "/metrics",
        get(move || {
            let body = served.read().unwrap().clone();
            async move { body }
        }),
    ))
    .await;
    let mut targets = [target(&base, 0)];
    let clock = Arc::new(FakeClock::default());
    let mut workers = WorkerCollector::new(reqwest::Client::new(), None, clock.clone());
    for (n, start, pod, valid) in [
        (1, 10, "A", false),
        (2, 10, "A", true),
        (3, 20, "A", false),
        (4, 20, "B", false),
        (2, 20, "B", false),
        (3, 20, "B", true),
        (0, 20, "B", false),
        (4, 20, "B", false),
        (5, 20, "B", true),
    ] {
        *response.write().unwrap() = if n == 0 {
            String::new()
        } else {
            format!("process_start_time_seconds {start}\n{}", sample(n))
        };
        targets[0].incarnation = pod.to_owned();
        clock.advance(1000);
        let facts = workers.collect(&targets, &BTreeMap::new()).await.remove(0);
        assert_eq!(facts.interval_start_ms.is_some(), valid);
        assert_eq!(facts.token_deltas.is_some(), valid);
        assert_eq!(facts.process_started, (n != 0).then_some(start as f64));
    }
    task.abort();
}
