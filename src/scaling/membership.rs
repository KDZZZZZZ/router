//! Join one model's slice of the global routing inventory to its physical Pod or static rank slots.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    net::SocketAddr,
    num::NonZeroU32,
};

use super::{
    collect::EngineTarget,
    contract::{ByRole, EngineWindow, Lifecycle, Role, UnitWindow},
    k8s::{DiscoveredPod, PodSnapshot},
};
use crate::routers::http::pd_types::{PdEndpoint, PdLoadSample};
use serde::Serialize;

/// Bound allocations even if a discovery peer advertises a corrupt DP width.
pub const MAX_DP_SIZE: usize = 4096;

#[derive(Clone, Debug)]
pub(super) struct RoutingMember {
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
    #[serde(with = "EndpointFields")]
    pub endpoint: PdEndpoint,
    #[serde(with = "LoadFields")]
    pub load: PdLoadSample,
}

// The JSON representation belongs to the scaling API.
#[derive(Serialize)]
#[serde(remote = "PdEndpoint")]
struct EndpointFields {
    http_url: String,
    dp_rank: Option<usize>,
}

#[derive(Serialize)]
#[serde(remote = "PdLoadSample")]
struct LoadFields {
    prefill_requests: usize,
    active_prefill_tokens: u64,
    unknown_prefill_requests: usize,
    pending_decode_requests: usize,
    active_decode_requests: usize,
    pending_decode_tokens: u64,
    active_decode_tokens: u64,
    unknown_decode_requests: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PodSource {
    pub configured: bool,
    pub synced: bool,
    /// Only a successful, complete Pod list advances this receipt.
    pub observed_at_ms: Option<u64>,
}

#[derive(Default)]
pub struct Membership {
    revision: (Option<u64>, Option<u64>),
    pub exclusive: bool,
    pub units: Vec<UnitWindow>,
    /// Coordinates of the one canonical engine slot to receive each scrape result.
    pub targets: Vec<(usize, usize, EngineTarget)>,
    pub reservations: Vec<ReservationEntry>,
    pub static_pairs_configured: bool,
    pub pod_source: PodSource,
}

impl Membership {
    /// Numeric reservation totals can change while the workers are scraped.
    /// Only changes in membership, eligibility or identity break the interval.
    pub fn same_basis(&self, other: &Self) -> bool {
        fn slots(m: &Membership) -> impl Iterator<Item = (Role, &str, usize, &str, Lifecycle)> {
            m.units.iter().flat_map(|u| {
                u.engines.iter().map(move |e| {
                    (
                        u.role,
                        u.id.as_str(),
                        e.rank,
                        e.incarnation.as_str(),
                        e.lifecycle,
                    )
                })
            })
        }
        self.revision == other.revision
            && self.exclusive == other.exclusive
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

pub(super) fn pod_address(url: &url::Url) -> Option<SocketAddr> {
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

#[derive(Default)]
pub(super) struct Partition<'a> {
    pub members: Vec<RoutingMember>,
    pub pods: Vec<&'a DiscoveredPod>,
    pub reservations: Vec<ReservationEntry>,
    pub ambiguous: bool,
}

impl Partition<'_> {
    pub fn reconcile(
        self,
        model: &str,
        dp_size: &ByRole<NonZeroU32>,
        registry_revision: u64,
        pods: Option<&PodSnapshot>,
        pod_stamp: Option<u64>,
        pairs: Option<&HashMap<String, HashSet<String>>>,
    ) -> Membership {
        let mut by_unit = BTreeMap::<(Role, String), UnitMembers>::new();
        let mut by_address = BTreeMap::new();
        let mut roles = BTreeSet::new();
        let mut result = Membership {
            revision: (Some(registry_revision), pods.map(|p| p.revision)),
            static_pairs_configured: pairs.is_some(),
            reservations: self.reservations,
            pod_source: PodSource {
                configured: pods.is_some(),
                synced: pods.is_some_and(|p| p.synced),
                observed_at_ms: pod_stamp,
            },
            exclusive: !self.ambiguous,
            ..Default::default()
        };
        for pod in self.pods {
            roles.insert(pod.role);
            if let Some(address) = pod.address {
                by_address
                    .entry(address)
                    .and_modify(|owner| *owner = None)
                    .or_insert(Some(pod));
            }
            by_unit.entry((pod.role, pod.uid.clone())).or_default().pod = Some(pod);
        }
        for mut worker in self.members {
            roles.insert(worker.role);
            let parsed = url::Url::parse(&worker.endpoint.http_url).ok();
            let id = if pods.is_some() {
                let owner = parsed
                    .as_ref()
                    .and_then(pod_address)
                    .and_then(|addr| *by_address.get(&addr)?)
                    .filter(|pod| pod.role == worker.role);
                let Some(pod) = owner else {
                    result.pod_source.synced = false;
                    continue;
                };
                if pod.lifecycle != Lifecycle::Routable {
                    worker.lifecycle = pod.lifecycle;
                }
                pod.uid.clone()
            } else {
                parsed
                    .as_ref()
                    .map_or(worker.endpoint.http_url.as_str(), url::Url::as_str)
                    .trim_end_matches('/')
                    .to_owned()
            };
            by_unit
                .entry((worker.role, id))
                .or_default()
                .workers
                .push(worker);
        }
        result.exclusive &= roles.len() == 2;
        result
            .reservations
            .sort_unstable_by(|a, b| (a.role, &a.endpoint).cmp(&(b.role, &b.endpoint)));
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
            let missing = match members.pod.map(|p| p.lifecycle) {
                None | Some(Lifecycle::Routable) => Lifecycle::Missing,
                Some(state) => state,
            };
            let mut engines = Vec::with_capacity(width);
            for (rank, member) in slots.into_iter().enumerate() {
                let lifecycle = member.map_or(missing, |w| w.lifecycle);
                let incarnation = match (members.pod, member) {
                    (Some(pod), Some(w)) => format!("{}/{}", pod.incarnation, w.incarnation),
                    (Some(pod), None) => pod.incarnation.clone(),
                    (_, Some(w)) => format!("{}/revision/{registry_revision}", w.incarnation),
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
        if let Some(pairs) = pairs {
            result.restrict_pairs(pairs);
        }
        result
    }
}
