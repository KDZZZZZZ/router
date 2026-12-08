use super::*;
use crate::{config::RouterConfig, routers::http::router::Router, server::AppContext};
use axum::{body::Body, http::Response, Json};
use futures::stream;
use serde_json::json;
use std::convert::Infallible;
use tokio::sync::oneshot;

#[tokio::test]
async fn applied_objects_without_observation_keeps_raw_deletes_and_evicts_on_termination() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let worker = tokio::spawn(async move {
        let worker = axum::Router::new().fallback(|| async { Json(json!({"data":[{"id":"m"}]})) });
        axum::serve(listener, worker).await.unwrap();
    });
    let context = AppContext::new(
        RouterConfig::default(),
        reqwest::Client::new(),
        8,
        None,
        vec![],
    )
    .unwrap();
    let router: Arc<dyn RouterTrait> =
        Arc::new(Router::new(vec![], &Arc::new(context)).await.unwrap());
    let config = ServiceDiscoveryConfig {
        enabled: true,
        port,
        selector: HashMap::from([("role".into(), "worker".into())]),
        ..Default::default()
    };
    let ready = json!({
        "apiVersion":"v1", "kind":"Pod",
        "metadata":{"namespace":"default","name":"worker","uid":"uid","labels":{"role":"worker"},"resourceVersion":"1"},
        "status":{"phase":"Running","podIP":"127.0.0.1","conditions":[{"type":"Ready","status":"True"}]}
    });
    let list = json!({"apiVersion":"v1","kind":"PodList","metadata":{"resourceVersion":"1"},"items":[&ready]});
    let mut terminating = ready.clone();
    terminating["metadata"]["deletionTimestamp"] = json!("2026-01-01T00:00:00Z");
    let frame = |kind, pod| format!("{}\n", json!({"type":kind,"object":pod}));
    let deleted = frame("DELETED", ready);
    let modified = frame("MODIFIED", terminating);
    let (delete_read, after_delete) = oneshot::channel();
    let (resume, resumed) = oneshot::channel();
    let (modify_read, after_modify) = oneshot::channel();
    let events = stream::once(async { Ok::<_, Infallible>(deleted) })
        .chain(stream::once(async move {
            delete_read.send(()).unwrap();
            resumed.await.unwrap();
            Ok(modified)
        }))
        .chain(stream::once(async move {
            modify_read.send(()).unwrap();
            futures::future::pending().await
        }));
    let mut watch_body = Some(Body::from_stream(events));
    let client = Client::new(
        tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let body = if request.uri().query().unwrap_or("").contains("watch=true") {
                watch_body.take().unwrap()
            } else {
                Body::from(list.to_string())
            };
            std::future::ready(Ok::<_, Infallible>(Response::new(body)))
        }),
        "default",
    );
    let handle = spawn_watcher(config, router.clone(), client, None);
    time::timeout(Duration::from_secs(10), after_delete)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        router.get_worker_urls(),
        [format!("http://127.0.0.1:{port}")]
    );
    resume.send(()).unwrap();
    time::timeout(Duration::from_secs(10), after_modify)
        .await
        .unwrap()
        .unwrap();
    assert!(router.get_worker_urls().is_empty());
    handle.abort();
    worker.abort();
}

#[test]
fn busy_or_poisoned_registration_ledger_is_unavailable() {
    let ledger = TrackedPodLedger::default();
    let lock = ledger.0.lock().unwrap();
    assert!(ledger.snapshot().is_none());
    drop(lock);
    assert!(ledger.snapshot().unwrap().is_empty());
    let other = ledger.clone();
    std::thread::spawn(move || {
        let _lock = other.0.lock().unwrap();
        panic!("poison registration lock");
    })
    .join()
    .unwrap_err();
    assert!(ledger.snapshot().is_none());
}
