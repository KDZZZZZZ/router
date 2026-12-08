//! Read-only join between deployment units, their expected DP slots and the P/D routing pools.

use std::{
    collections::BTreeMap,
    net::{IpAddr, SocketAddr},
    num::NonZeroU32,
    sync::Arc,
    time::Duration,
};

use futures::StreamExt;
use k8s_openapi::api::core::v1::Pod;
use kube::{
    runtime::{watcher, watcher::Event, WatchStreamExt},
    Api, Client,
};
use parking_lot::{Mutex, RwLock};
use serde::Serialize;

use crate::{
    routers::http::pd_types::{PdEndpoint, PdLoadSample},
    service_discovery::{PodInfo, ServiceDiscoveryConfig},
};

use super::{
    collect::EngineTarget,
    contract::{ByRole, Clock, EngineWindow, Lifecycle, Role, UnitWindow},
};

/// Bound allocations even if a discovery peer advertises a corrupt DP width.
pub const MAX_DP_SIZE: usize = 4096;

#[derive(Debug)]
pub struct RoutingMember {
    pub endpoint: PdEndpoint,
    pub role: Role,
    pub width: usize,
    /// Router-side availability. Rank-specific scrape coverage is measured separately.
    pub lifecycle: Lifecycle,
    pub incarnation: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReservationEntry {
    pub role: Role,
    pub endpoint: PdEndpoint,
    pub load: PdLoadSample,
}

#[derive(Debug, Default)]
pub struct PdView {
    pub members: Vec<RoutingMember>,
    /// Same-URL re-registration can reuse the worker ID. Discard static
    /// counter intervals across any registry revision without a Pod fence.
    pub registry_revision: Option<u64>,
    /// None is unrestricted. An empty configured set permits no pairs.
    pub allowed_pairs: Option<Vec<(PdEndpoint, PdEndpoint)>>,
    pub reservations: Vec<ReservationEntry>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PodSource {
    /// A configured watch must complete its initial list before removal is safe.
    pub configured: bool,
    /// False before the initial list, during a relist, or after a watch error.
    pub synced: bool,
    pub observed_at_ms: Option<u64>,
}

#[derive(Clone, Debug)]
struct PodRecord {
    role: Role,
    uid: String,
    incarnation: String,
    address: Option<SocketAddr>,
    lifecycle: Lifecycle,
    model: Option<String>,
}

impl PodRecord {
    fn from_raw(pod: &Pod, config: &ServiceDiscoveryConfig) -> Option<Self> {
        if !config.pd_mode || !PodInfo::should_include(pod, config) {
            return None;
        }
        // Match discovery's prefill-first selector precedence. PodInfo::from_pod
        // needs an IP, while a newly scheduled Pod already represents a unit.
        let labels = pod.metadata.labels.as_ref()?;
        let prefill = &config.prefill_selector;
        let role = if !prefill.is_empty() && prefill.iter().all(|(k, v)| labels.get(k) == Some(v)) {
            Role::Prefill
        } else {
            Role::Decode
        };
        let uid = pod.metadata.uid.clone()?;
        let status = pod.status.as_ref();
        let phase = status.and_then(|s| s.phase.as_deref());
        let address = status
            .and_then(|s| s.pod_ip.as_deref())
            .and_then(|ip| ip.parse::<IpAddr>().ok())
            .map(|ip| SocketAddr::new(ip, config.port));
        let ready = status
            .and_then(|s| s.conditions.as_ref())
            .is_some_and(|cs| cs.iter().any(|c| c.type_ == "Ready" && c.status == "True"));
        let lifecycle = if pod.metadata.deletion_timestamp.is_some() {
            Lifecycle::Draining
        } else {
            match phase {
                None | Some("Pending")
                    if address.is_some()
                        || pod.spec.as_ref().is_some_and(|s| s.node_name.is_some()) =>
                {
                    Lifecycle::Starting
                }
                None | Some("Pending") => Lifecycle::Pending,
                Some("Running") if ready && address.is_some() => Lifecycle::Routable,
                Some("Running") => Lifecycle::Starting,
                _ => Lifecycle::Unhealthy,
            }
        };
        let restarts: BTreeMap<_, _> = status
            .and_then(|s| s.container_statuses.as_ref())
            .into_iter()
            .flatten()
            .map(|container| (container.name.as_str(), container.restart_count))
            .collect();
        // Container names cannot contain '/' or '='. Sorting makes list reorderings inert.
        let mut incarnation = format!("pod/{uid}");
        for (name, restarts) in restarts {
            use std::fmt::Write;
            let _ = write!(incarnation, "/{name}={restarts}");
        }
        Some(Self {
            role,
            uid,
            incarnation,
            address,
            lifecycle,
            model: labels.get("model_id").cloned(),
        })
    }
}

type PodMap = BTreeMap<String, PodRecord>;

#[derive(Default)]
struct WatchState {
    live: PodMap,
    staging: Option<PodMap>,
    initialized: bool,
    source: PodSource,
}

impl WatchState {
    fn apply(&mut self, event: Event<Pod>, config: &ServiceDiscoveryConfig, now: u64) {
        match event {
            Event::Init => {
                self.staging = Some(PodMap::new());
                self.source.synced = false;
                return;
            }
            Event::InitApply(pod) => {
                if let Some(staging) = &mut self.staging {
                    Self::upsert(staging, &pod, config);
                }
                return;
            }
            Event::InitDone => {
                if let Some(staging) = self.staging.take() {
                    self.live = staging;
                    self.initialized = true;
                }
            }
            Event::Apply(pod) => Self::upsert(&mut self.live, &pod, config),
            Event::Delete(pod) => Self::remove(&mut self.live, &pod),
        }
        self.source.synced = self.initialized && self.staging.is_none();
        self.source.observed_at_ms = Some(now);
    }

    fn key(pod: &Pod) -> Option<String> {
        Some(format!(
            "{}/{}",
            pod.metadata.namespace.as_deref().unwrap_or(""),
            pod.metadata.name.as_ref()?
        ))
    }

    fn upsert(map: &mut PodMap, pod: &Pod, config: &ServiceDiscoveryConfig) {
        let Some(key) = Self::key(pod) else { return };
        if let Some(record) = PodRecord::from_raw(pod, config) {
            map.insert(key, record);
        } else {
            Self::remove(map, pod);
        }
    }

    fn remove(map: &mut PodMap, pod: &Pod) {
        if let Some(key) = Self::key(pod) {
            // A delayed deletion for the previous UID must not retire a replacement.
            if map
                .get(&key)
                .is_some_and(|entry| Some(&entry.uid) == pod.metadata.uid.as_ref())
            {
                map.remove(&key);
            }
        }
    }
}

/// The last Pod-backed registration identities per bound model. A registry
/// removal can trail the raw Pod deletion; that registration must not become a
/// second, apparently static, unit in the meantime.
type PodBindings = BTreeMap<String, BTreeMap<(Role, PdEndpoint), String>>;

#[derive(Clone, Default)]
pub struct PodInventory {
    state: Arc<RwLock<WatchState>>,
    bindings: Arc<Mutex<PodBindings>>,
}

impl PodInventory {
    pub(super) fn watch_configured(&self) {
        self.state.write().source.configured = true;
    }

    /// The caller owns this future. Dropping it closes the watcher and its Kubernetes client.
    pub async fn watch(&self, config: ServiceDiscoveryConfig, clock: Arc<dyn Clock>) {
        if !config.enabled
            || !config.pd_mode
            || (config.prefill_selector.is_empty() && config.decode_selector.is_empty())
        {
            return;
        }
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = loop {
            match Client::try_default().await {
                Ok(client) => break client,
                Err(error) => tracing::warn!(%error, "Could not initialize scaling Pod watcher"),
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
        };
        let api = match &config.namespace {
            Some(namespace) => Api::namespaced(client, namespace),
            None => Api::all(client),
        };
        // Kubernetes selectors support conjunction. Push down the common predicates;
        // the role-specific OR and relabel handling run on raw events above.
        let selectors: Vec<_> = [&config.prefill_selector, &config.decode_selector]
            .into_iter()
            .filter(|selector| !selector.is_empty())
            .collect();
        let common = selectors[0]
            .iter()
            .filter(|(k, v)| selectors.iter().all(|s| s.get(*k) == Some(*v)))
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(",");
        let watcher_config = watcher::Config::default().labels(&common);
        let refresh = config.check_interval.max(Duration::from_secs(1));
        loop {
            let events = watcher(api.clone(), watcher_config.clone()).default_backoff();
            futures::pin_mut!(events);
            loop {
                // A quiet watch emits no timestamped Pod events. Relist after an idle
                // interval so a stable deployment can supply fresh membership evidence.
                match tokio::time::timeout(refresh, events.next()).await {
                    Ok(Some(Ok(event))) => {
                        let received = clock.now_ms();
                        self.state.write().apply(event, &config, received);
                    }
                    Ok(Some(Err(error))) => {
                        self.state.write().source.synced = false;
                        tracing::warn!(%error, "Scaling Pod watch interrupted");
                    }
                    Ok(None) => {
                        self.state.write().source.synced = false;
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        break;
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

pub struct Membership {
    pub units: Vec<UnitWindow>,
    /// Coordinates of the one canonical engine slot to receive each scrape result.
    pub targets: Vec<(usize, usize, EngineTarget)>,
    pub reservations: Vec<ReservationEntry>,
    pub allowed_pairs: Option<Vec<(PdEndpoint, PdEndpoint)>>,
    pub pod_source: PodSource,
}

impl Membership {
    pub fn reservation_counts(&self) -> ByRole<u64> {
        let mut counts = ByRole {
            prefill: 0,
            decode: 0,
        };
        for row in &self.reservations {
            match row.role {
                Role::Prefill => counts.prefill += row.load.prefill_requests as u64,
                Role::Decode => {
                    counts.decode += row.load.pending_decode_requests as u64
                        + row.load.active_decode_requests as u64
                }
            }
        }
        counts
    }
}

fn pod_address(url: &str) -> Option<SocketAddr> {
    let url = reqwest::Url::parse(url).ok()?;
    if !matches!(url.path(), "" | "/") || url.query().is_some() {
        return None;
    }
    let ip = url.host_str()?.trim_matches(['[', ']']).parse().ok()?;
    Some(SocketAddr::new(ip, url.port_or_known_default()?))
}

#[derive(Default)]
struct UnitMembers {
    pod: Option<PodRecord>,
    ranks: BTreeMap<usize, RoutingMember>,
}

pub fn reconcile(
    view: PdView,
    pods: &PodInventory,
    model: &str,
    dp_size: &ByRole<NonZeroU32>,
) -> Membership {
    let (pod_map, pod_source) = {
        let state = pods.state.read();
        (state.live.clone(), state.source.clone())
    };
    let mut by_unit: BTreeMap<(Role, String), UnitMembers> = BTreeMap::new();
    let mut by_address = BTreeMap::new();
    for (id, pod) in pod_map {
        let eligible = pod.model.as_deref().is_none_or(|label| label == model);
        if let Some(address) = pod.address {
            by_address
                .entry((pod.role, address))
                .and_modify(|existing| *existing = None)
                .or_insert_with(|| eligible.then(|| id.clone()));
        }
        if eligible {
            let unit = by_unit.entry((pod.role, id)).or_default();
            unit.pod = Some(pod);
        }
    }
    let mut bindings = pods.bindings.lock();
    let model_bindings = bindings.entry(model.to_owned()).or_default();
    let previous = std::mem::take(model_bindings);
    for worker in view.members {
        let rank = worker.endpoint.dp_rank.unwrap_or(0);
        // A bad rank never determines the length of the slots array.
        let address = pod_address(&worker.endpoint.http_url);
        let pod = address.and_then(|addr| by_address.get(&(worker.role, addr)));
        let key = (worker.role, worker.endpoint.clone());
        let was_bound = previous.get(&key) == Some(&worker.incarnation);
        if pod.is_some() || was_bound {
            model_bindings.insert(key, worker.incarnation.clone());
        }
        let id = match pod {
            Some(Some(id)) => id.clone(),
            Some(None) => continue, // ambiguous reused IP or a different model's Pod
            None if was_bound => continue, // Pod retired before its Router registration
            None => worker.endpoint.http_url.clone(),
        };
        let ranks = &mut by_unit.entry((worker.role, id)).or_default().ranks;
        // Both a logical aggregate and an explicit rank 0 can name the same slot.
        // Use the admissible one while the other accounting granularity drains.
        let priority = |w: &RoutingMember| {
            (
                w.lifecycle == Lifecycle::Routable,
                w.endpoint.dp_rank.is_some(),
            )
        };
        if ranks
            .get(&rank)
            .is_none_or(|old| priority(old) < priority(&worker))
        {
            ranks.insert(rank, worker);
        }
    }
    drop(bindings);
    let mut result = Membership {
        units: Vec::with_capacity(by_unit.len()),
        targets: Vec::new(),
        reservations: view.reservations,
        allowed_pairs: view.allowed_pairs,
        pod_source,
    };
    for ((role, id), members) in by_unit {
        let configured = dp_size.get(role).get() as usize;
        let width = members
            .ranks
            .values()
            .map(|w| w.width)
            .max()
            .unwrap_or(0)
            .max(configured)
            .min(MAX_DP_SIZE);
        let mut engines = Vec::with_capacity(width);
        for rank in 0..width {
            let member = members.ranks.get(&rank);
            let pod = members.pod.as_ref();
            let lifecycle = match (pod.map(|p| p.lifecycle), member) {
                (Some(state), _) if state != Lifecycle::Routable => state,
                (_, Some(w)) => w.lifecycle,
                _ => Lifecycle::Missing,
            };
            let incarnation = match (pod, member, view.registry_revision) {
                (Some(pod), _, _) => pod.incarnation.clone(),
                (_, Some(w), Some(revision)) => format!("{}/revision/{revision}", w.incarnation),
                (_, Some(w), None) => w.incarnation.clone(),
                _ => String::new(),
            };
            if let Some(member) = member {
                result.targets.push((
                    result.units.len(),
                    engines.len(),
                    EngineTarget {
                        base_url: member.endpoint.http_url.clone(),
                        rank,
                        model: model.to_owned(),
                        incarnation: incarnation.clone(),
                    },
                ));
            }
            engines.push(EngineWindow {
                rank,
                incarnation,
                lifecycle,
                telemetry: Default::default(),
            });
        }
        result.units.push(UnitWindow { role, id, engines });
    }
    result
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use k8s_openapi::api::core::v1::{ContainerStatus, PodCondition, PodStatus};
    use std::collections::HashMap;

    fn config() -> ServiceDiscoveryConfig {
        ServiceDiscoveryConfig {
            enabled: true,
            pd_mode: true,
            prefill_selector: HashMap::from([("stage".into(), "p".into())]),
            decode_selector: HashMap::from([("stage".into(), "d".into())]),
            ..Default::default()
        }
    }

    fn pod(name: &str, uid: &str) -> Pod {
        let mut pod = Pod::default();
        pod.metadata.name = Some(name.into());
        pod.metadata.namespace = Some("models".into());
        pod.metadata.uid = Some(uid.into());
        pod.metadata.labels = Some(BTreeMap::from([("stage".into(), "p".into())]));
        pod.status = Some(PodStatus {
            phase: Some("Pending".into()),
            ..Default::default()
        });
        pod
    }

    fn event(pods: &PodInventory, event: Event<Pod>, now: u64) {
        pods.state.write().apply(event, &config(), now);
    }

    fn slot(rank: usize) -> RoutingMember {
        RoutingMember {
            endpoint: PdEndpoint {
                http_url: "http://10.0.0.1:8000".into(),
                dp_rank: Some(rank),
            },
            role: Role::Prefill,
            width: 4,
            lifecycle: Lifecycle::Routable,
            incarnation: format!("registry/{rank}"),
        }
    }

    fn snapshot(pods: &PodInventory, members: Vec<RoutingMember>) -> Membership {
        reconcile(
            PdView {
                members,
                ..Default::default()
            },
            pods,
            "model",
            &ByRole {
                prefill: NonZeroU32::new(4).unwrap(),
                decode: NonZeroU32::MIN,
            },
        )
    }

    #[test]
    fn relist_atomically_replaces_the_previous_pod_set() {
        let pods = PodInventory::default();
        event(&pods, Event::Init, 1);
        event(&pods, Event::InitApply(pod("old", "a")), 2);
        assert!(snapshot(&pods, vec![]).units.is_empty());
        event(&pods, Event::InitDone, 3);
        let first = snapshot(&pods, vec![]);
        assert_eq!(first.units[0].id, "models/old");
        assert_eq!(first.units[0].engines.len(), 4);
        assert!(first.units[0]
            .engines
            .iter()
            .all(|e| e.lifecycle == Lifecycle::Pending));
        assert!(first.targets.is_empty());
        assert!(first.pod_source.synced);
        assert_eq!(first.pod_source.observed_at_ms, Some(3));

        event(&pods, Event::Init, 4);
        event(&pods, Event::InitApply(pod("new", "b")), 5);
        let listing = snapshot(&pods, vec![]);
        assert_eq!(listing.units[0].id, "models/old");
        assert_eq!(listing.pod_source.observed_at_ms, Some(3));
        assert!(!listing.pod_source.synced);
        event(&pods, Event::InitDone, 6);
        let listed = snapshot(&pods, vec![]);
        assert_eq!(listed.units.len(), 1);
        assert_eq!(listed.units[0].id, "models/new");
    }

    #[test]
    fn starting_partial_ready_and_terminating_pod_keep_one_unit_and_fence_restarts() {
        let pods = PodInventory::default();
        let mut raw = pod("pool-0", "uid-1");
        let status = raw.status.as_mut().unwrap();
        status.phase = Some("Running".into());
        status.pod_ip = Some("10.0.0.1".into());
        status.container_statuses = Some(vec![ContainerStatus {
            name: "engine".into(),
            ..Default::default()
        }]);
        event(&pods, Event::Init, 1);
        event(&pods, Event::InitApply(raw.clone()), 1);
        event(&pods, Event::InitDone, 1);
        let starting = snapshot(&pods, vec![slot(0)]);
        assert_eq!(starting.units.len(), 1);
        assert!(starting.units[0]
            .engines
            .iter()
            .all(|e| e.lifecycle == Lifecycle::Starting));

        raw.status.as_mut().unwrap().conditions = Some(vec![PodCondition {
            type_: "Ready".into(),
            status: "True".into(),
            ..Default::default()
        }]);
        event(&pods, Event::Apply(raw.clone()), 2);
        let ready = snapshot(&pods, vec![slot(0), slot(1), slot(3)]);
        let engines = &ready.units[0].engines;
        assert_eq!(
            engines
                .iter()
                .filter(|e| e.lifecycle == Lifecycle::Routable)
                .count(),
            3
        );
        assert_eq!(engines[2].lifecycle, Lifecycle::Missing);
        assert_eq!(engines[2].rank, 2);
        assert_eq!(ready.targets.len(), 3);
        let (unit, engine, target) = &ready.targets[2];
        assert_eq!((*unit, *engine, target.rank), (0, 3, 3));
        assert_eq!(target.incarnation, "pod/uid-1/engine=0");

        raw.status
            .as_mut()
            .unwrap()
            .container_statuses
            .as_mut()
            .unwrap()[0]
            .restart_count = 1;
        event(&pods, Event::Apply(raw.clone()), 3);
        assert_eq!(
            snapshot(&pods, vec![slot(0)]).targets[0].2.incarnation,
            "pod/uid-1/engine=1"
        );
        raw.metadata.deletion_timestamp =
            Some(serde_json::from_str(r#""2026-01-01T00:00:00Z""#).unwrap());
        event(&pods, Event::Apply(raw.clone()), 4);
        let draining = snapshot(&pods, vec![slot(0)]);
        assert!(draining.units[0]
            .engines
            .iter()
            .all(|e| e.lifecycle == Lifecycle::Draining));
        event(&pods, Event::Apply(pod("pool-0", "uid-2")), 5);
        event(&pods, Event::Delete(raw), 6);
        let replacement = snapshot(&pods, vec![slot(0)]);
        assert_eq!(replacement.units.len(), 1);
        assert!(replacement.targets.is_empty());
        assert_eq!(replacement.units[0].engines[0].incarnation, "pod/uid-2");
        event(&pods, Event::Delete(pod("pool-0", "uid-2")), 7);
        assert!(snapshot(&pods, vec![slot(0)]).units.is_empty());
        let mut fresh = slot(0);
        fresh.incarnation = "new static registration".into();
        assert_eq!(
            snapshot(&pods, vec![fresh]).units[0].id,
            "http://10.0.0.1:8000"
        );
    }

    #[test]
    fn roles_relabels_and_removed_members_do_not_leak_across_namespaces() {
        let pods = PodInventory::default();
        let mut first = pod("same", "a");
        let mut second = pod("same", "b");
        second.metadata.namespace = Some("other".into());
        second
            .metadata
            .labels
            .as_mut()
            .unwrap()
            .insert("stage".into(), "d".into());
        event(&pods, Event::Init, 1);
        event(&pods, Event::InitApply(first.clone()), 1);
        event(&pods, Event::InitApply(second.clone()), 1);
        event(&pods, Event::InitDone, 2);
        assert_eq!(snapshot(&pods, vec![]).units.len(), 2);
        first.metadata.labels.as_mut().unwrap().clear();
        event(&pods, Event::Apply(first), 3);
        let live = snapshot(&pods, vec![]);
        assert_eq!(live.units.len(), 1);
        assert_eq!(live.units[0].role, Role::Decode);
        assert_eq!(live.units[0].engines.len(), 1);
        event(&pods, Event::Delete(second), 4);
        assert!(snapshot(&pods, vec![]).units.is_empty());
    }

    #[test]
    fn unhealthy_ranks_do_not_hide_other_static_slots() {
        let pods = PodInventory::default();
        let mut unhealthy = slot(2);
        unhealthy.lifecycle = Lifecycle::Unhealthy;
        let result = snapshot(&pods, vec![slot(1), unhealthy]);
        assert_eq!(result.units.len(), 1);
        let slots = &result.units[0].engines;
        assert_eq!(slots.len(), 4);
        assert_eq!(slots[0].lifecycle, Lifecycle::Missing);
        assert_eq!(slots[1].lifecycle, Lifecycle::Routable);
        assert_eq!(slots[2].lifecycle, Lifecycle::Unhealthy);
        assert_eq!(slots[3].lifecycle, Lifecycle::Missing);
        assert_eq!(result.targets.len(), 2);
    }
}
