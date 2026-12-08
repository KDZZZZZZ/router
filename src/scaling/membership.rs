//! Join either the shared Pod inventory or static registry with the live P/D rank slots.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    net::SocketAddr,
    num::NonZeroU32,
};

use super::{
    collect::EngineTarget,
    contract::{ByRole, Clock, EngineWindow, Lifecycle, Role, UnitWindow},
};
use crate::{
    routers::http::pd_types::{PdEndpoint, PdLoadSample},
    service_discovery::{DiscoveredPod, DiscoveryHandle},
};
use serde::Serialize;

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
pub struct PdView<'a> {
    pub members: Vec<RoutingMember>,
    pub other_models: BTreeSet<(Role, PdEndpoint)>,
    /// Same-URL re-registration can reuse the worker ID. Discard static
    /// counter intervals across any registry revision without a Pod fence.
    pub registry_revision: Option<u64>,
    /// None is unrestricted. An empty configured set permits no pairs.
    pub configured_pairs: Option<&'a HashMap<String, HashSet<String>>>,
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

#[derive(Default)]
pub struct Membership {
    revision: (Option<u64>, Option<u64>),
    registered_bases: BTreeSet<String>,
    pub units: Vec<UnitWindow>,
    /// Coordinates of the one canonical engine slot to receive each scrape result.
    pub targets: Vec<(usize, usize, EngineTarget)>,
    pub reservations: Vec<ReservationEntry>,
    pub static_pairs_configured: bool,
    pub pod_source: PodSource,
}

impl Membership {
    /// Keep even unmatched wildcard registrations in the pool ownership check.
    pub fn physical_keys(&self) -> impl Iterator<Item = &str> {
        self.units
            .iter()
            .map(|u| u.id.as_str())
            .chain(self.registered_bases.iter().map(String::as_str))
    }

    /// The collector reads the same inventory again after I/O. Readiness, rank,
    /// origin or incarnation drift invalidates the whole interval.
    pub fn same_basis(&self, other: &Self) -> bool {
        fn slots(m: &Membership) -> impl Iterator<Item = (Role, &str, Lifecycle)> {
            m.units.iter().flat_map(|u| {
                u.engines
                    .iter()
                    .map(move |e| (u.role, u.id.as_str(), e.lifecycle))
            })
        }
        self.revision == other.revision
            && self.registered_bases == other.registered_bases
            && self.targets == other.targets
            && self.static_pairs_configured == other.static_pairs_configured
            && self.pod_source.synced == other.pod_source.synced
            && slots(self).eq(slots(other))
    }

    // Configured edges refer to worker bases. Every live rank at either end
    // can reach every live rank of its peer. Match once per physical edge.
    fn restrict_pairs(&mut self, pairs: &HashMap<String, HashSet<String>>) {
        let mut live = ByRole::<HashMap<&str, bool>>::default();
        for (index, rank, target) in &self.targets {
            let unit = &self.units[*index];
            if unit.engines[*rank].lifecycle == Lifecycle::Routable {
                live.get_mut(unit.role).insert(&target.base_url, false);
            }
        }
        for (prefill, decodes) in pairs {
            if let Some(connected) = live.prefill.get_mut(prefill.as_str()) {
                for peer in decodes {
                    if let Some(reachable) = live.decode.get_mut(peer.as_str()) {
                        *connected = true;
                        *reachable = true;
                    }
                }
            }
        }
        for (index, rank, target) in &self.targets {
            let unit = &mut self.units[*index];
            let state = &mut unit.engines[*rank].lifecycle;
            if *state == Lifecycle::Routable
                && live.get(unit.role).get(target.base_url.as_str()) != Some(&true)
            {
                *state = Lifecycle::Unreachable;
            }
        }
    }

    pub fn reservation_counts(&self) -> ByRole<u64> {
        let mut counts = ByRole::<u64>::default();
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

fn pod_address(url: &url::Url) -> Option<SocketAddr> {
    if !matches!(url.path(), "" | "/") || url.query().is_some() {
        return None;
    }
    let ip = url.host_str()?.trim_matches(['[', ']']).parse().ok()?;
    Some(SocketAddr::new(ip, url.port_or_known_default()?))
}

#[derive(Default)]
struct UnitMembers<'a> {
    pod: Option<&'a DiscoveredPod>,
    workers: Vec<RoutingMember>,
}

pub fn reconcile(
    view: PdView<'_>,
    discovery: Option<&DiscoveryHandle>,
    model: &str,
    dp_size: &ByRole<NonZeroU32>,
    clock: &dyn Clock,
) -> Membership {
    let snapshot = discovery.map(DiscoveryHandle::snapshot);
    let mut by_unit = BTreeMap::<(Role, String), UnitMembers>::new();
    let mut by_address = BTreeMap::new();
    let mut result = Membership {
        revision: (
            view.registry_revision,
            snapshot.as_ref().map(|s| s.revision),
        ),
        static_pairs_configured: view.configured_pairs.is_some(),
        reservations: view.reservations,
        ..Default::default()
    };
    if let Some(snapshot) = &snapshot {
        let other_addresses: BTreeSet<_> = view
            .other_models
            .iter()
            .filter_map(|(role, ep)| {
                let url = url::Url::parse(&ep.http_url).ok()?;
                Some((*role, pod_address(&url)?))
            })
            .collect();
        result.pod_source = PodSource {
            configured: true,
            synced: snapshot.synced,
            observed_at_ms: snapshot
                .observed_at
                .and_then(|at| clock.monotonic_ms_at(at)),
        };
        for pod in snapshot.pods.values() {
            let belongs = match &pod.model {
                Some(name) => name == model,
                None => !pod
                    .address
                    .is_some_and(|a| other_addresses.contains(&(pod.role, a))),
            };
            if let Some(address) = pod.address {
                by_address
                    .entry(address)
                    .and_modify(|owner| *owner = None)
                    .or_insert(belongs.then_some(pod));
            }
            if belongs {
                by_unit.entry((pod.role, pod.uid.clone())).or_default().pod = Some(pod);
            }
        }
    }
    for mut worker in view.members {
        let url = &worker.endpoint.http_url;
        let parsed = url::Url::parse(url).ok();
        let base = parsed
            .as_ref()
            .map_or(url.as_str(), url::Url::as_str)
            .trim_end_matches('/');
        let id = if snapshot.is_some() {
            result.registered_bases.insert(base.to_owned());
            let owner = parsed
                .as_ref()
                .and_then(pod_address)
                .and_then(|addr| *by_address.get(&addr)?)
                .filter(|pod| pod.role == worker.role);
            let Some(pod) = owner else {
                // A deleted Pod's registration may lag discovery. Never reinterpret
                // its endpoint as an additional static replica.
                if worker.lifecycle == Lifecycle::Routable {
                    result.pod_source.synced = false;
                }
                continue;
            };
            if pod.routing_state() != Lifecycle::Routable {
                worker.lifecycle = pod.routing_state();
            }
            pod.uid.clone()
        } else {
            base.to_owned()
        };
        by_unit
            .entry((worker.role, id))
            .or_default()
            .workers
            .push(worker);
    }
    for ((role, id), members) in by_unit {
        let registered = members.workers.iter().map(|w| w.width).max().unwrap_or(0);
        let width = registered
            .max(dp_size.get(role).get() as usize)
            .min(MAX_DP_SIZE);
        let mut slots = vec![None; width];
        for worker in &members.workers {
            // An aggregate proves a slot only for a single-rank unit. During a
            // granularity change it cannot stand in for an unregistered DP rank.
            let rank = worker.endpoint.dp_rank.or((width == 1).then_some(0));
            if let Some(slot) = rank.and_then(|r| slots.get_mut(r)) {
                let priority = |w: &RoutingMember| {
                    (
                        w.lifecycle == Lifecycle::Routable,
                        w.endpoint.dp_rank.is_some(),
                    )
                };
                if slot.is_none_or(|old| priority(old) < priority(worker)) {
                    *slot = Some(worker);
                }
            }
        }
        let missing = match members.pod.map(DiscoveredPod::routing_state) {
            None | Some(Lifecycle::Routable) => Lifecycle::Missing,
            Some(state) => state,
        };
        let mut engines = Vec::with_capacity(width);
        for (rank, member) in slots.into_iter().enumerate() {
            let lifecycle = member.map_or(missing, |w| w.lifecycle);
            let incarnation = match (members.pod, member, view.registry_revision) {
                (Some(pod), _, _) => pod.incarnation.clone(),
                (_, Some(w), Some(revision)) => format!("{}/revision/{revision}", w.incarnation),
                (_, Some(w), None) => w.incarnation.clone(),
                _ => String::new(),
            };
            if let Some(worker) = member {
                result.targets.push((
                    result.units.len(),
                    rank,
                    EngineTarget {
                        base_url: worker.endpoint.http_url.clone(),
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
    if let Some(pairs) = view.configured_pairs {
        result.restrict_pairs(pairs);
    }
    result
}
