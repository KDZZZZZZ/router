use super::*;
use axum::{body::Body, http::Response};
use serde_json::{json, Value};
use std::convert::Infallible;

fn config() -> ServiceDiscoveryConfig {
    ServiceDiscoveryConfig {
        enabled: true,
        pd_mode: true,
        namespace: Some("test".into()),
        prefill_selector: HashMap::from([("p".into(), "yes".into())]),
        decode_selector: HashMap::from([("d".into(), "yes".into())]),
        ..Default::default()
    }
}

fn pod(name: &str, labels: Value, status: Value) -> Value {
    json!({"metadata":{"name":name,"namespace":"test","uid":name,"labels":labels},"status":status})
}

fn page(version: &str, token: &str, items: Vec<Value>) -> Value {
    json!({"apiVersion":"v1","kind":"PodList","metadata":{"resourceVersion":version,"continue":token},"items":items})
}

enum Reply {
    List(Value),
    Fail(u16),
    Hang,
}

// The real kube Client serializes ListParams and decodes both PodLists and API errors.
fn client(namespace: Option<&str>, replies: Vec<(&'static str, Reply)>) -> Client {
    let path = namespace.map_or_else(
        || "/api/v1/pods".into(),
        |ns| format!("/api/v1/namespaces/{ns}/pods"),
    );
    let mut replies = replies.into_iter();
    Client::new(
        tower::service_fn(move |request: http::Request<kube::client::Body>| {
            assert_eq!(request.method(), "GET");
            assert_eq!(request.uri().path(), path);
            let query: HashMap<_, _> =
                url::form_urlencoded::parse(request.uri().query().unwrap().as_bytes())
                    .into_owned()
                    .collect();
            let (token, reply) = replies.next().expect("unexpected list call");
            assert_eq!(query.get("limit").unwrap(), &PAGE_SIZE.to_string());
            assert_eq!(
                query.get("continue").map(String::as_str).unwrap_or(""),
                token
            );
            async move {
                let (status, payload) = match reply {
                    Reply::List(list) => (200, list),
                    Reply::Fail(code) => (
                        code,
                        json!({"apiVersion":"v1", "kind":"Status", "status":"Failure", "reason":"API error", "message":"injected list error", "code":code}),
                    ),
                    Reply::Hang => return futures::future::pending().await,
                };
                Ok::<_, Infallible>(
                    Response::builder()
                        .status(status)
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
            }
        }),
        "test",
    )
}

fn listed(uid: &str) -> PodSnapshot {
    let pod = DiscoveredPod {
        uid: uid.into(),
        incarnation: format!("pod/{uid}"),
        role: Role::Decode,
        address: Some("10.0.0.4:8000".parse().unwrap()),
        lifecycle: Lifecycle::Routable,
        model: Some("model".into()),
    };
    PodSnapshot {
        pods: Arc::new(BTreeMap::from([("test/replica".into(), pod)])),
        observed_at: Some(Instant::now()),
        synced: true,
        revision: 1,
    }
}

fn ledger(uid: &str) -> HashMap<String, TrackedPod> {
    HashMap::from([(
        "test/replica".into(),
        TrackedPod {
            uid: Some(uid.into()),
            worker_url: "http://10.0.0.4:8000".into(),
            pod_type: Some(PodType::Decode),
        },
    )])
}

fn ranks(ids: &[&str], rev: u64) -> PdRoutingSnapshot<'static> {
    let workers = ids
        .iter()
        .enumerate()
        .map(|(rank, id)| PdWorkerSnapshot {
            id: crate::core::WorkerId::from_string((*id).into()),
            worker_type: WorkerType::Decode,
            endpoint: crate::routers::http::pd_types::PdEndpoint {
                http_url: "http://10.0.0.4:8000".into(),
                dp_rank: Some(rank),
            },
            model: "model".into(),
            width: 2,
            healthy: true,
            circuit: crate::core::CircuitState::Closed,
        })
        .collect();
    PdRoutingSnapshot {
        workers,
        registry_revision: (rev, rev),
        zmq: None,
        reservations: HashMap::new(),
        configured_pairs: None,
    }
}

#[test]
fn same_address_replacement_requires_every_incumbent_rank_to_leave() {
    let mut identities = PodIdentities::default();
    let old = listed("old");
    let replacement = listed("new");
    let new_row = ledger("new"); // Visible *before* discovery starts old-worker eviction.
    let first = identities.join(&old, Some(&ledger("old")), &ranks(&["o0", "o1"], 1));
    assert!(first.synced && Arc::ptr_eq(&first.pods, &old.pods));
    for (workers, rev) in [
        (&["o0", "o1"][..], 1),
        (&["o0", "o1"][..], 10),
        (&["n0", "o1"][..], 11),
        (&["n0"][..], 12),
    ] {
        let join = identities.join(&replacement, Some(&new_row), &ranks(workers, rev));
        assert!(!join.synced);
        assert_eq!(join.pods["test/replica"].lifecycle, Lifecycle::Starting);
    }
    let registered = ranks(&["n0", "n1"], 13);
    let result = identities.join(&replacement, Some(&new_row), &registered);
    assert!(result.synced);
    assert_eq!(result.pods["test/replica"].lifecycle, Lifecycle::Routable);
    let mut torn = registered;
    torn.registry_revision.1 += 1;
    assert!(!identities.join(&replacement, Some(&new_row), &torn).synced);
    assert!(
        !identities
            .join(&replacement, None, &ranks(&["n0", "n1"], 14))
            .synced
    );
}

#[test]
fn mismatched_uid_key_role_or_address_cannot_confirm_a_ready_pod() {
    let mut rows = vec![ledger("old"), ledger("new"), ledger("new"), ledger("new")];
    let wrong_key = rows[1].remove("test/replica").unwrap();
    rows[1].insert("other/replica".into(), wrong_key);
    rows[2].get_mut("test/replica").unwrap().pod_type = Some(PodType::Prefill);
    rows[3].get_mut("test/replica").unwrap().worker_url = "http://10.0.0.7:8000".into();
    let pod = listed("new");
    let registry = ranks(&["o0", "o1"], 1);
    for row in rows {
        let mut identities = PodIdentities::default();
        let join = identities.join(&pod, Some(&row), &registry);
        assert!(!join.synced);
        assert_eq!(join.pods["test/replica"].lifecycle, Lifecycle::Starting);
        // Repeating a consistent read of the same incumbent IDs is insufficient after a mismatch.
        assert!(
            !identities
                .join(&pod, Some(&ledger("new")), &registry)
                .synced
        );
    }
}

#[tokio::test]
async fn complete_list_is_atomic_and_only_success_advances_freshness() {
    let c = config();
    let mut collector = PodCollector::new(c, Duration::from_secs(30));
    collector.timeout = Duration::from_millis(150);
    let pending = pod("pending", json!({"d":"yes"}), json!({"phase":"Pending"}));
    let ready = pod(
        "ready",
        json!({"p":"yes","d":"yes"}),
        json!({
            "phase":"Running","podIP":"10.0.0.1","conditions":[{"type":"Ready","status":"True"}],
            "containerStatuses":[{"name":"server","restartCount":2,"ready":true,"image":"test","imageID":"test"}]
        }),
    );
    let mut terminating = ready.clone();
    terminating["metadata"]["name"] = json!("dying");
    terminating["metadata"]["uid"] = json!("dying");
    terminating["metadata"]["deletionTimestamp"] = json!("2026-01-01T00:00:00Z");
    let kube = client(
        Some("test"),
        vec![
            ("", Reply::List(page("1", "next", vec![pending.clone()]))),
            ("next", Reply::List(page("1", "", vec![ready, terminating]))),
            ("", Reply::Fail(403)),
            ("", Reply::List(page("2", "expired", vec![]))),
            ("expired", Reply::Fail(410)),
            ("", Reply::List(page("3", "stall", vec![]))),
            ("stall", Reply::Hang),
            ("", Reply::List(page("4", "bad-version", vec![]))),
            ("bad-version", Reply::List(page("5", "", vec![]))),
            ("", Reply::List(page("6", "", vec![pending.clone()]))),
            ("", Reply::List(page("7", "", vec![pending]))),
        ],
    );
    assert!(!collector.snapshot().synced);
    collector
        .refresh(std::future::ready(Ok(kube.clone())))
        .await;
    let before = collector.snapshot();
    assert!(before.synced);
    assert_eq!(before.pods.len(), 3);
    assert_eq!(before.pods["test/dying"].lifecycle, Lifecycle::Draining);
    assert_eq!(before.pods["test/pending"].lifecycle, Lifecycle::Pending);
    assert_eq!(before.pods["test/pending"].address, None);
    let ready = &before.pods["test/ready"];
    assert_eq!(ready.lifecycle, Lifecycle::Routable);
    assert_eq!(ready.role, Role::Prefill);
    assert!(ready.incarnation.ends_with("/server=2"));
    for _ in 0..4 {
        collector
            .refresh(std::future::ready(Ok(kube.clone())))
            .await;
        let failed = collector.snapshot();
        assert!(!failed.synced);
        assert_eq!(failed.observed_at, before.observed_at);
        assert!(Arc::ptr_eq(&failed.pods, &before.pods));
    }
    collector
        .refresh(std::future::ready(Ok(kube.clone())))
        .await;
    let recovered = collector.snapshot();
    assert!(recovered.synced);
    assert!(recovered.observed_at > before.observed_at);
    assert_eq!(recovered.pods.len(), 1);
    collector.refresh(std::future::ready(Ok(kube))).await;
    assert_eq!(collector.snapshot().revision, recovered.revision);
}

#[tokio::test]
async fn pod_list_page_and_item_budgets_fail_closed() {
    let mut config = config();
    config.namespace = None;
    let collector = PodCollector::new(config, Duration::from_secs(30));
    let mut replies = vec![("", Reply::List(page("1", "more", vec![])))];
    replies.extend((1..MAX_PAGES).map(|_| ("more", Reply::List(page("1", "more", vec![])))));
    collector
        .refresh(std::future::ready(Ok(client(None, replies))))
        .await;
    assert!(!collector.snapshot().synced);
    assert!(collector.snapshot().observed_at.is_none());
    collector
        .refresh(std::future::ready(Ok(client(
            None,
            vec![(
                "",
                Reply::List(page("1", "", vec![json!({}); MAX_ITEMS + 1])),
            )],
        ))))
        .await;
    assert!(!collector.snapshot().synced);
    assert!(collector.snapshot().observed_at.is_none());
}
