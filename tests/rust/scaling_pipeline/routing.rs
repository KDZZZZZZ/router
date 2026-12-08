use super::*;
use axum::{
    body::Bytes,
    extract::Json,
    routing::{get, post},
};
use futures_util::StreamExt;
use tokio::sync::mpsc;
use vllm_router_rs::core::Worker;

fn register(state: &AppState, url: &str, ty: WorkerType, model: &str) -> Arc<BasicWorker> {
    let worker = Arc::new(
        BasicWorker::new(url.into(), ty).with_labels([("model_id".into(), model.into())].into()),
    );
    state.context.worker_registry.register(worker.clone());
    worker
}

#[tokio::test]
async fn program_routes_to_the_available_pool_even_when_the_requested_model_differs() {
    for enabled in [false, true] {
        let (p, d) = tokio::join!(warm_worker(true, false), warm_worker(false, false));
        let state = app_state(None, Some(warm_config(false)), Default::default()).await;
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let pw = register(&state, &p.url, prefill.clone(), "org/b");
        let dw = register(&state, &d.url, WorkerType::Decode, "org/b");
        for (role, port) in [(prefill, 1), (WorkerType::Decode, 2)] {
            register(&state, &format!("http://127.0.0.1:{port}"), role, "org/a").set_healthy(false);
        }
        let (app, runtime) = if enabled {
            let (app, runtime) = mount(
                &state,
                scope_config(&[("chat", "org/a"), ("other", "org/b")]),
            )
            .await;
            (app, Some(runtime))
        } else {
            (
                build_app_with_options(
                    Arc::new(state.clone()),
                    1 << 20,
                    vec![],
                    vec![],
                    true,
                    AppMiddleware::default(),
                ),
                None,
            )
        };
        for prompt in [vec![1, 2, 3], vec![1, 2, 3, 42, 5]] {
            let request = json!({"model":"org/a","prompt":prompt,"max_tokens":4,"return_token_ids":true,
                "vllm_xargs":{"agentic_context":{"program_id":"mismatch","kv_retention_ttl_seconds":1}}});
            let response = until(send(
                &app,
                common::http::post("/v1/completions", request.to_string()),
                false,
            ))
            .await;
            assert_eq!(json_body(response).await["choices"][0]["text"], "hi");
        }
        for engine in [&p, &d] {
            let calls = engine.calls.lock().unwrap();
            assert_eq!(calls.len(), 2);
            assert!(calls.iter().all(|req| req["model"] == "org/a"));
        }
        assert_eq!((pw.load(), dw.load()), (0, 0));
        if let Some(runtime) = runtime {
            runtime.refresh("chat").await.unwrap();
            for scope in ["chat", "other"] {
                let cut = runtime.evaluation(scope).unwrap();
                assert_eq!(cut.snapshot.ingress.arrivals, 0);
                assert!(cut.snapshot.unattributed_capacity_pressure);
                assert!(cut.snapshot.reservations.is_empty());
            }
        }
    }
}

#[tokio::test]
async fn slow_and_cancelled_sse_clients_release_the_selected_pair() {
    const FIRST: &[u8] = b"data: {\"choices\":[{\"index\":0,\"text\":\"one\"}]}\n\n";
    const LAST: &[u8] = b"data: {\"choices\":[{\"index\":0,\"text\":\"two\"}]}\n\ndata: [DONE]\n\n";
    let p = warm_worker(true, false).await;
    let (sends, mut requests) = mpsc::unbounded_channel();
    let backend = Router::new().route("/metrics", get(|| async { "" })).route(
        "/v1/completions",
        post(move |Json(req): Json<Value>| {
            let sends = sends.clone();
            async move {
                let (tx, rx) = mpsc::unbounded_channel::<Bytes>();
                sends.send((req, tx)).unwrap();
                let stream = futures_util::stream::unfold(rx, |mut rx| async {
                    let bytes = rx.recv().await?;
                    Some((Ok::<_, std::convert::Infallible>(bytes), rx))
                });
                (
                    [
                        ("content-type", "text/event-stream"),
                        ("x-backend", "selected-decode"),
                    ],
                    Body::from_stream(stream),
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let d = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, backend).await.unwrap();
    });
    let state = app_state(None, None, Default::default()).await;
    let pw = register(
        &state,
        &p.url,
        WorkerType::Prefill {
            bootstrap_port: None,
        },
        MODEL,
    );
    let dw = register(&state, &d, WorkerType::Decode, MODEL);
    let (app, runtime) = mount(&state, scope_config(&[("chat", MODEL)])).await;
    for chunks_to_read in [0, 1, 2] {
        let app = app.clone();
        let request = json!({"model":MODEL,"prompt":[1,2,3],"stream":true,"max_tokens":4});
        let pending = tokio::spawn(async move {
            send(
                &app,
                common::http::post("/v1/completions", request.to_string()),
                false,
            )
            .await
        });
        let (sent, tx) = until(requests.recv()).await.unwrap();
        assert_eq!(sent["prompt"], json!([1, 2, 3]));
        tx.send(Bytes::from_static(FIRST)).unwrap();
        let response = until(pending).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-backend"], "selected-decode");
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        let initial = runtime.refresh("chat").await.unwrap();
        assert_eq!(initial.snapshot.ingress.first_output.sample_count(), 0);
        assert_eq!(initial.snapshot.ingress.live_end(), 1);
        assert_eq!(initial.snapshot.ingress.stage_reservations_now.decode, 1);
        if chunks_to_read == 0 {
            state.context.worker_registry.remove_by_url(&d).unwrap();
            let draining = runtime.refresh("chat").await.unwrap();
            assert!(draining
                .snapshot
                .reservations
                .iter()
                .any(|row| { row.endpoint.http_url == d && row.load.active_decode_requests == 1 }));
        }
        let mut body = response.into_body().into_data_stream();
        if chunks_to_read > 0 {
            assert_eq!(until(body.next()).await.unwrap().unwrap().as_ref(), FIRST);
            let middle = runtime.refresh("chat").await.unwrap();
            assert_eq!(middle.snapshot.ingress.first_output.sample_count(), 1);
            assert_eq!(middle.snapshot.ingress.output_gap.sample_count(), 0);
            assert_eq!(middle.snapshot.ingress.live_end(), 1);
        }
        if chunks_to_read == 2 {
            tx.send(Bytes::from_static(LAST)).unwrap();
            drop(tx);
            let mut rest = Vec::new();
            while let Some(bytes) = until(body.next()).await {
                rest.extend_from_slice(&bytes.unwrap());
            }
            assert_eq!(rest, LAST);
        }
        drop(body);
        let done = runtime.refresh("chat").await.unwrap();
        assert_eq!(
            done.snapshot.ingress.outcomes.cancelled,
            u64::from(chunks_to_read < 2)
        );
        assert_eq!(done.snapshot.ingress.outcomes.total(), 1);
        assert_eq!(done.snapshot.ingress.live_end(), 0);
        assert_eq!(done.snapshot.ingress.queued_now, 0);
        assert!(done.snapshot.reservations.is_empty());
        assert_eq!((pw.load(), dw.load()), (0, 0));
        if chunks_to_read == 0 {
            state.context.worker_registry.register(dw.clone());
            runtime.refresh("chat").await.unwrap();
        }
    }
    assert_eq!(p.calls.lock().unwrap().len(), 3);
    assert!(requests.try_recv().is_err());
    server.abort();
}
