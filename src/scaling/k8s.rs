//! Independent, read-only observation of Kubernetes P/D Pods. Discovery owns the watch and registration.

use super::{
    contract::{Lifecycle, Role},
    membership::MAX_DP_SIZE,
};
use crate::{
    core::WorkerType,
    routers::http::pd_types::{PdRoutingSnapshot, PdWorkerSnapshot},
    service_discovery::{PodInfo, PodType, ServiceDiscoveryConfig, TrackedPod},
};
use k8s_openapi::api::core::v1::Pod;
use kube::{api::ListParams, Api, Client};
use parking_lot::RwLock;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt::Write,
    future::Future,
    net::{IpAddr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

const PAGE_SIZE: u32 = 256;
const MAX_PAGES: usize = 64;
const MAX_ITEMS: usize = 8192;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DiscoveredPod {
    pub uid: String,
    pub incarnation: String,
    pub role: Role,
    pub address: Option<SocketAddr>,
    pub lifecycle: Lifecycle,
    pub model: Option<String>,
}

impl DiscoveredPod {
    fn from_pod(pod: &Pod, config: &ServiceDiscoveryConfig, role: Role, uid: String) -> Self {
        let status = pod.status.as_ref();
        let address = status
            .and_then(|s| s.pod_ip.as_deref()?.parse::<IpAddr>().ok())
            .map(|ip| SocketAddr::new(ip, config.port));
        let ready = status
            .and_then(|s| s.conditions.as_ref())
            .is_some_and(|cs| cs.iter().any(|c| c.type_ == "Ready" && c.status == "True"));
        let lifecycle = if pod.metadata.deletion_timestamp.is_some() {
            Lifecycle::Draining
        } else {
            match status.and_then(|s| s.phase.as_deref()) {
                Some("Running") if ready && address.is_some() => Lifecycle::Routable,
                Some("Running") => Lifecycle::Starting,
                None | Some("Pending")
                    if address.is_some()
                        || pod.spec.as_ref().is_some_and(|s| s.node_name.is_some()) =>
                {
                    Lifecycle::Starting
                }
                None | Some("Pending") => Lifecycle::Pending,
                _ => Lifecycle::Unhealthy,
            }
        };
        let restarts: BTreeMap<_, _> = status
            .and_then(|s| s.container_statuses.as_ref())
            .into_iter()
            .flatten()
            .map(|c| (&c.name, c.restart_count))
            .collect();
        let mut incarnation = format!("pod/{uid}/{role:?}");
        for (name, count) in restarts {
            write!(incarnation, "/{name}={count}").expect("writing to String");
        }
        Self {
            uid,
            incarnation,
            role,
            address,
            lifecycle,
            model: pod
                .metadata
                .annotations
                .as_ref()
                .and_then(|a| a.get("model_id"))
                .or_else(|| pod.metadata.labels.as_ref()?.get("model_id"))
                .cloned(),
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct PodSnapshot {
    pub pods: Arc<BTreeMap<String, DiscoveredPod>>,
    pub observed_at: Option<Instant>,
    pub synced: bool,
    pub revision: u64,
}

pub(crate) struct PodCollector {
    config: ServiceDiscoveryConfig,
    interval: Duration,
    timeout: Duration,
    latest: RwLock<PodSnapshot>,
}

impl PodCollector {
    pub(crate) fn new(config: ServiceDiscoveryConfig, max_age: Duration) -> Self {
        Self {
            config,
            interval: (max_age / 2).clamp(Duration::from_secs(1), Duration::from_secs(30)),
            timeout: (max_age / 4).clamp(Duration::from_millis(1), Duration::from_secs(5)),
            latest: RwLock::default(),
        }
    }

    pub(crate) fn snapshot(&self) -> PodSnapshot {
        self.latest.read().clone()
    }

    pub(crate) async fn run(&self) {
        let mut client: Option<Client> = None;
        loop {
            self.refresh(async {
                if let Some(client) = &client {
                    return Ok(client.clone());
                }
                let connected = Client::try_default().await?;
                client = Some(connected.clone());
                Ok(connected)
            })
            .await;
            tokio::time::sleep(self.interval).await;
        }
    }

    async fn refresh(&self, client: impl Future<Output = Result<Client, kube::Error>>) {
        let list = async {
            let client = client.await.map_err(|err| err.to_string())?;
            let api = match &self.config.namespace {
                Some(namespace) => Api::<Pod>::namespaced(client, namespace),
                None => Api::all(client),
            };
            self.list(&api).await
        };
        // kube-core 1.1 does not put timeoutSeconds in LIST requests. Bound the whole sequence.
        let result = tokio::time::timeout(self.timeout, list).await;
        let mut state = self.latest.write();
        match result {
            Ok(Ok(pods)) => {
                let changed = *state.pods != pods;
                if changed || !state.synced {
                    state.revision += 1;
                }
                if changed {
                    state.pods = Arc::new(pods);
                }
                state.observed_at = Some(Instant::now());
                state.synced = true;
            }
            error => {
                if state.synced {
                    state.revision += 1;
                }
                state.synced = false;
                tracing::warn!(error = ?error, "Scaling Pod list unavailable");
            }
        }
    }

    async fn list(&self, api: &Api<Pod>) -> Result<BTreeMap<String, DiscoveredPod>, String> {
        let mut params = ListParams::default().limit(PAGE_SIZE);
        let mut seen = 0;
        let mut version = None;
        let mut records = BTreeMap::new();
        let mut uids = HashSet::new();
        let prefill_only = ServiceDiscoveryConfig {
            decode_selector: HashMap::new(),
            ..self.config.clone()
        };
        for _ in 0..MAX_PAGES {
            let page = api.list(&params).await.map_err(|err| err.to_string())?;
            let rv = page
                .metadata
                .resource_version
                .filter(|rv| !rv.is_empty())
                .ok_or("missing Pod list resourceVersion")?;
            if version.get_or_insert_with(|| rv.clone()) != &rv {
                return Err("Pod list resourceVersion changed during pagination".into());
            }
            seen += page.items.len();
            if seen > MAX_ITEMS {
                return Err("Pod list item budget exceeded".into());
            }
            for pod in page.items {
                // Match both roles on a single collection, including Pods without an IP.
                if !PodInfo::should_include(&pod, &self.config) {
                    continue;
                }
                let role = if !prefill_only.prefill_selector.is_empty()
                    && PodInfo::should_include(&pod, &prefill_only)
                {
                    Role::Prefill
                } else {
                    Role::Decode
                };
                let name = pod
                    .metadata
                    .name
                    .as_deref()
                    .filter(|n| !n.is_empty())
                    .ok_or("Pod lacks a name")?;
                let uid = pod
                    .metadata
                    .uid
                    .clone()
                    .filter(|u| !u.is_empty())
                    .ok_or("Pod lacks a UID")?;
                let key = format!(
                    "{}/{name}",
                    pod.metadata.namespace.as_deref().unwrap_or_default()
                );
                if !uids.insert(uid.clone())
                    || records
                        .insert(key, DiscoveredPod::from_pod(&pod, &self.config, role, uid))
                        .is_some()
                {
                    return Err("duplicate Pod identity in list".into());
                }
            }
            params.continue_token = page.metadata.continue_.filter(|token| !token.is_empty());
            if params.continue_token.is_none() {
                return Ok(records);
            }
        }
        Err("Pod list page budget exceeded".into())
    }
}

fn pod_address(url: &str) -> Option<SocketAddr> {
    let url = url::Url::parse(url).ok()?;
    if url.scheme() != "http"
        || !matches!(url.path(), "" | "/")
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return None;
    }
    Some(SocketAddr::new(
        url.host_str()?.trim_matches(['[', ']']).parse().ok()?,
        url.port_or_known_default()?,
    ))
}

fn role_of(pod: &TrackedPod) -> Option<Role> {
    match pod.pod_type {
        Some(PodType::Prefill) => Some(Role::Prefill),
        Some(PodType::Decode) => Some(Role::Decode),
        _ => None,
    }
}

fn complete_ranks(workers: &[&PdWorkerSnapshot], role: Role) -> bool {
    let Some(first) = workers.first() else {
        return false;
    };
    let width = first.width;
    if !(1..=MAX_DP_SIZE).contains(&width) || workers.len() != width {
        return false;
    }
    let mut ranks = HashSet::new();
    workers.iter().all(|w| {
        let role_matches = matches!(
            (&w.worker_type, role),
            (WorkerType::Prefill { .. }, Role::Prefill) | (WorkerType::Decode, Role::Decode)
        );
        let rank = w.endpoint.dp_rank.or((width == 1).then_some(0));
        role_matches && w.width == width && rank.is_some_and(|r| r < width && ranks.insert(r))
    })
}

#[derive(Default)]
pub(crate) struct PodIdentities {
    known: HashMap<SocketAddr, Registration>,
}

struct Registration {
    owner: Option<(String, Role)>,
    // A WorkerId survives an in-place URL update. A different ID for that rank proves removal.
    ids: BTreeSet<String>,
}

impl PodIdentities {
    pub(crate) fn join(
        &mut self,
        pods: &PodSnapshot,
        ledger: Option<&HashMap<String, TrackedPod>>,
        routing: &PdRoutingSnapshot<'_>,
    ) -> PodSnapshot {
        let mut view = pods.clone();
        let coherent = routing.registry_revision.0 == routing.registry_revision.1;
        view.synced &= coherent && ledger.is_some();
        let mut workers = HashMap::<_, Vec<_>>::new();
        for w in &routing.workers {
            if let Some(addr) = pod_address(&w.endpoint.http_url) {
                workers.entry(addr).or_default().push(w);
            }
        }
        if coherent {
            self.known.retain(|addr, _| workers.contains_key(addr));
        }
        let mut tracked_count = HashMap::<_, usize>::new();
        for row in ledger.into_iter().flat_map(|rows| rows.values()) {
            if let Some(addr) = pod_address(&row.worker_url) {
                *tracked_count.entry(addr).or_default() += 1;
            }
        }
        let mut pod_count = HashMap::<_, usize>::new();
        for addr in pods.pods.values().filter_map(|pod| pod.address) {
            *pod_count.entry(addr).or_default() += 1;
        }
        for (key, pod) in pods.pods.iter() {
            let Some(addr) = pod.address else { continue };
            let slots = workers.get(&addr).map(Vec::as_slice).unwrap_or_default();
            let ids = slots
                .iter()
                .map(|w| w.id.as_str().to_owned())
                .collect::<BTreeSet<_>>();
            let ledger_matches = ledger.and_then(|rows| rows.get(key)).is_some_and(|row| {
                row.uid.as_ref() == Some(&pod.uid)
                    && role_of(row) == Some(pod.role)
                    && pod_address(&row.worker_url) == Some(addr)
                    && tracked_count.get(&addr) == Some(&1)
            });
            let matched = pods.synced
                && coherent
                && ledger_matches
                && pod_count[&addr] == 1
                && complete_ranks(slots, pod.role);
            let replaced = self.known.get(&addr).is_none_or(|previous| {
                previous
                    .owner
                    .as_ref()
                    .is_some_and(|(uid, role)| uid == &pod.uid && *role == pod.role)
                    || previous.ids.is_disjoint(&ids)
            });
            if matched && replaced {
                self.known.insert(
                    addr,
                    Registration {
                        owner: Some((pod.uid.clone(), pod.role)),
                        ids,
                    },
                );
            } else {
                // The discovery ledger changes before old-rank removal and new registration.
                // On a mismatch, remember the incumbent ranks until every old ID has departed.
                if coherent && pods.synced && ledger.is_some() && !ids.is_empty() {
                    self.known.entry(addr).or_insert_with(|| Registration {
                        owner: ledger_matches.then(|| (pod.uid.clone(), pod.role)),
                        ids,
                    });
                }
                if pod.lifecycle == Lifecycle::Routable {
                    Arc::make_mut(&mut view.pods)
                        .get_mut(key)
                        .unwrap()
                        .lifecycle = Lifecycle::Starting;
                    view.synced = false;
                }
                if !slots.is_empty() && !ledger_matches {
                    view.synced = false;
                }
            }
        }
        view
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
