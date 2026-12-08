//! Partition one passive Router capture by physical owner before any worker I/O.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{
    collect::metrics_base,
    contract::{Lifecycle, Role},
    k8s::PodSnapshot,
    membership::{pod_address, Partition, ReservationEntry, RoutingMember, MAX_DP_SIZE},
};
use crate::{
    config::KvConnector,
    core::{CircuitState, WorkerType},
    routers::http::{
        dp_utils,
        pd_types::{PdEndpoint, PdRoutingSnapshot, Stage},
    },
};

pub(super) fn named(model: &str) -> bool {
    !matches!(model, "" | "*" | "unknown")
}

fn canonical(base: &str) -> String {
    url::Url::parse(base)
        .map_or_else(|_| base.to_owned(), |u| u.to_string())
        .trim_end_matches('/')
        .to_owned()
}

fn role(ty: &WorkerType) -> Option<Role> {
    match ty {
        WorkerType::Regular => None,
        WorkerType::Prefill { .. } => Some(Role::Prefill),
        WorkerType::Decode => Some(Role::Decode),
    }
}

impl From<Stage> for Role {
    fn from(stage: Stage) -> Self {
        match stage {
            Stage::Prefill => Role::Prefill,
            Stage::Decode => Role::Decode,
        }
    }
}

#[derive(Default)]
struct Claims {
    bases: BTreeSet<String>,
    owners: BTreeSet<(Option<Role>, String)>,
}

impl Claims {
    fn add(&mut self, base: &str, role: Option<Role>, model: &str) {
        self.bases.insert(base.to_owned());
        self.owners.insert((role, model.to_owned()));
    }
}

fn for_model<T>(parts: &mut BTreeMap<String, T>, model: &str, mut f: impl FnMut(&mut T)) {
    if named(model) {
        if let Some(part) = parts.get_mut(model) {
            f(part);
        }
    } else {
        for part in parts.values_mut() {
            f(part);
        }
    }
}

pub(super) fn partition<'a>(
    raw: &PdRoutingSnapshot<'_>,
    pods: Option<&'a PodSnapshot>,
    models: impl Iterator<Item = String>,
    metrics: &BTreeMap<String, String>,
) -> BTreeMap<String, Partition<'a>> {
    let mut parts: BTreeMap<_, _> = models.map(|m| (m, Partition::default())).collect();
    let active: HashSet<_> = raw
        .reservations
        .keys()
        .map(|(s, e)| (Role::from(*s), e.http_url.as_str(), e.dp_rank.is_some()))
        .collect();
    let mut physical = HashMap::<String, Claims>::new();
    let mut owners = HashMap::<(Role, String), BTreeSet<String>>::new();
    let mut at_address = HashMap::<_, BTreeSet<String>>::new();
    let mut record =
        |model: &str, role: Option<Role>, endpoint: &PdEndpoint, member: Option<RoutingMember>| {
            let base = canonical(&endpoint.http_url);
            let origin = metrics_base(&base, metrics).unwrap_or_else(|| base.clone());
            physical.entry(origin).or_default().add(&base, role, model);
            let Some(role) = role else { return };
            owners
                .entry((role, base.clone()))
                .or_default()
                .insert(model.to_owned());
            if let Some(address) = url::Url::parse(&base).ok().and_then(|u| pod_address(&u)) {
                at_address
                    .entry((role, address))
                    .or_default()
                    .insert(model.to_owned());
            }
            let Some(mut member) = member else { return };
            if member.lifecycle == Lifecycle::Routable
                && active.contains(&(role, endpoint.http_url.as_str(), endpoint.dp_rank.is_none()))
            {
                member.lifecycle = Lifecycle::Draining;
            }
            for_model(&mut parts, model, |s| {
                if !(1..=MAX_DP_SIZE).contains(&member.width)
                    || endpoint.dp_rank.is_some_and(|r| r >= member.width)
                {
                    s.ambiguous = true;
                } else {
                    s.members.push(member.clone());
                }
            });
        };
    for w in &raw.workers {
        let role = role(&w.worker_type);
        let member = role
            .filter(|_| raw.zmq.is_none())
            .map(|role| RoutingMember {
                endpoint: w.endpoint.clone(),
                role,
                width: w.width,
                incarnation: format!("registry/{}", w.id.as_str()),
                lifecycle: if w.healthy && w.circuit != CircuitState::Open {
                    Lifecycle::Routable
                } else {
                    Lifecycle::Unhealthy
                },
            });
        record(&w.model, role, &w.endpoint, member);
    }
    let mut invalid_zmq = false;
    if let Some(z) = &raw.zmq {
        for (role, registrations) in [(Role::Prefill, &z.prefill), (Role::Decode, &z.decode)] {
            for (address, zmq, reported) in registrations {
                let width = match z.connector {
                    KvConnector::MoriIO => reported.unwrap_or(1).max(1),
                    _ => reported.unwrap_or(1).max(z.configured_width).max(1),
                };
                if width > MAX_DP_SIZE {
                    invalid_zmq = true;
                    continue;
                }
                let Ok(ranks) = dp_utils::expand_dp_ranks(address, width) else {
                    invalid_zmq = true;
                    continue;
                };
                let (base, _) = dp_utils::parse_worker_url(address);
                let base = if base.starts_with("http://") || base.starts_with("https://") {
                    base
                } else {
                    format!("http://{base}")
                };
                for dp_rank in ranks {
                    let endpoint = PdEndpoint {
                        http_url: base.clone(),
                        dp_rank,
                    };
                    record(
                        "unknown",
                        Some(role),
                        &endpoint,
                        Some(RoutingMember {
                            role,
                            endpoint: endpoint.clone(),
                            width,
                            lifecycle: Lifecycle::Routable,
                            incarnation: format!("zmq/{zmq}"),
                        }),
                    );
                }
            }
        }
    }
    for claims in physical.values() {
        if claims.owners.iter().all(|(r, _)| r.is_none()) {
            continue;
        }
        let wildcard = claims.owners.iter().any(|(_, m)| !named(m));
        if wildcard || claims.owners.len() != 1 || claims.bases.len() != 1 {
            for (_, m) in &claims.owners {
                for_model(&mut parts, m, |s| s.ambiguous = true);
            }
        }
    }
    if invalid_zmq {
        for s in parts.values_mut() {
            s.ambiguous = true;
        }
    }
    if let Some(pods) = pods {
        for pod in pods.pods.values() {
            let labels = pod.address.and_then(|a| at_address.get(&(pod.role, a)));
            let sole = labels
                .filter(|ls| ls.len() == 1)
                .and_then(|ls| ls.first())
                .map(String::as_str);
            let model = pod.model.as_deref().or(sole).unwrap_or("unknown");
            // A Pod label cannot grant ownership to a differently registered pool.
            if let Some(ls) = labels.filter(|ls| ls.iter().any(|m| m != model)) {
                for other in ls {
                    for_model(&mut parts, other, |s| s.ambiguous = true);
                }
                for_model(&mut parts, model, |s| s.ambiguous = true);
            }
            for_model(&mut parts, model, |s| {
                s.pods.push(pod);
                s.ambiguous |= !named(model);
            });
        }
    }
    for ((stage, endpoint), load) in &raw.reservations {
        let role = Role::from(*stage);
        let names = owners.get(&(role, canonical(&endpoint.http_url)));
        let distribute = |s: &mut Partition| {
            s.reservations.push(ReservationEntry {
                role,
                endpoint: endpoint.clone(),
                load: *load,
            });
        };
        match names {
            Some(names) if names.iter().all(|m| named(m)) => {
                for m in names {
                    for_model(&mut parts, m, distribute);
                }
            }
            _ => {
                for part in parts.values_mut() {
                    // A removed endpoint can hold work until its last response body drops.
                    part.ambiguous = true;
                    distribute(part);
                }
            }
        }
    }
    parts
}
