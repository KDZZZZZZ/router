use std::{
    io,
    sync::atomic::{AtomicU64, Ordering},
};

use axum::{body::Bytes, routing::get};
use futures_util::{stream, StreamExt};
use tokio::sync::{watch, Notify, Semaphore};
use vllm_router_rs::scaling::{
    collect::{EngineTelemetry, IntervalStatus, MetricsStatus},
    contract::Role,
    PublishedWindow,
};

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetricsReply {
    Healthy,
    Timeout,
    ServerError,
    Truncated,
}

fn decode_telemetry(window: &PublishedWindow) -> &EngineTelemetry {
    &window
        .snapshot
        .units
        .iter()
        .find(|u| u.role == Role::Decode)
        .unwrap()
        .engines[0]
        .telemetry
}

#[tokio::test]
async fn metrics_faults_during_inference_break_counter_intervals_and_preserve_dispatch() {
    let (prefill, decode) = tokio::join!(warm_worker(true, false), warm_worker(false, false));
    let (plan, reply) = watch::channel(MetricsReply::Healthy);
    let entered = Arc::new(Notify::new());
    let resumed = Arc::new(Semaphore::new(0));
    let count = Arc::new(AtomicU64::new(0));
    let app = Router::new().route("/metrics", get({
        let entered = entered.clone();
        let resumed = resumed.clone();
        move || {
            let mode = *reply.borrow();
            let (entered, resumed) = (entered.clone(), resumed.clone());
            let counter = count.fetch_add(1, Ordering::Relaxed);
            async move {
                let data = format!("vllm:generation_tokens_total{{engine=\"0\",model_name=\"{MODEL}\"}} {counter}\n");
                if mode == MetricsReply::Healthy {
                    return data.into_response();
                }
                entered.notify_one();
                if mode == MetricsReply::Timeout {
                    return std::future::pending().await;
                }
                resumed.acquire().await.unwrap().forget();
                if mode == MetricsReply::ServerError {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                // A complete, parseable metric in the first chunk is still
                // unusable when the exporter disconnects mid-response.
                let length = data.len() + 128;
                let parts = stream::once(async { Ok::<_, io::Error>(Bytes::from(data)) })
                    .chain(stream::once(async {
                        tokio::task::yield_now().await;
                        Err(io::Error::new(io::ErrorKind::UnexpectedEof, "exporter disconnected"))
                    }));
                Response::builder().header(header::CONTENT_LENGTH, length)
                    .body(Body::from_stream(parts)).unwrap()
            }
        }
    }));
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let exporter_url = format!("http://{}", socket.local_addr().unwrap());
    let exporter = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
    let state = app_state(None, None, Default::default()).await;
    let registry = &state.context.worker_registry;
    for (worker, role) in [
        (
            &prefill,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ),
        (&decode, WorkerType::Decode),
    ] {
        registry.register(Arc::new(
            BasicWorker::new(worker.url.clone(), role)
                .with_labels([("model_id".into(), MODEL.into())].into()),
        ));
    }
    let revision = registry.revision();
    let mut config = scope_config(&[("chat", MODEL)]);
    config
        .metrics_bases
        .insert(decode.url.clone(), exporter_url);
    let (app, runtime) = mount(&state, config).await;
    let initial = runtime.evaluation("chat").unwrap();
    assert_eq!(
        decode_telemetry(&initial).interval_status,
        IntervalStatus::Baseline
    );

    for (i, fault) in [
        MetricsReply::ServerError,
        MetricsReply::Truncated,
        MetricsReply::Timeout,
    ]
    .into_iter()
    .enumerate()
    {
        plan.send_replace(fault);
        let refresh = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.refresh("chat").await.unwrap() }
        });
        until(entered.notified()).await;
        // Complete a real P -> D request while the metrics fetch is suspended.
        let req = common::http::post(
            "/v1/completions",
            json!({"model": MODEL, "prompt": [1,2,3]}).to_string(),
        );
        let response = until(send(&app, req, false)).await;
        assert_eq!(response.status(), StatusCode::OK, "{fault:?}");
        assert_eq!(json_body(response).await["choices"][0]["text"], "hi");
        assert_eq!(prefill.calls.lock().unwrap().len(), i + 1);
        assert_eq!(decode.calls.lock().unwrap().len(), i + 1);
        if fault != MetricsReply::Timeout {
            resumed.add_permits(1);
        }
        let failed = until(refresh).await.unwrap();
        let telemetry = decode_telemetry(&failed);
        assert_eq!(
            telemetry.metrics_status,
            MetricsStatus::Unavailable,
            "{fault:?}"
        );
        assert!(telemetry.observed_at_ms.is_none());
        assert!(telemetry.token_deltas.is_none());
        assert_eq!(failed.snapshot.ingress.live_end(), 0);
        assert_eq!(registry.revision(), revision);
        assert_eq!(registry.get_all().len(), 2);

        plan.send_replace(MetricsReply::Healthy);
        let recovered = runtime.refresh("chat").await.unwrap();
        let telemetry = decode_telemetry(&recovered);
        assert_eq!(telemetry.metrics_status, MetricsStatus::Observed);
        assert_eq!(telemetry.interval_status, IntervalStatus::Baseline);
        assert!(telemetry.token_deltas.is_none());
        // The real collector's clock has millisecond resolution.
        tokio::time::sleep(Duration::from_millis(2)).await;
        let next = runtime.refresh("chat").await.unwrap();
        assert_eq!(
            decode_telemetry(&next)
                .token_deltas
                .as_ref()
                .unwrap()
                .generation_delta,
            Some(1)
        );
    }
    exporter.abort();
}
