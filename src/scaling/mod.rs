//! Opt-in physical P/D pool observations and bounded recommendations. See docs/scaling.md.
pub mod collect;
pub mod contract;
pub(crate) mod frames;
pub mod harness;
pub mod ingress;
mod inventory;
mod k8s;
pub mod membership;
pub(crate) mod observe;
pub mod publish;
pub mod strategy;

use parking_lot::{Mutex, RwLock};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{sync::Mutex as AsyncMutex, task::JoinHandle, time::MissedTickBehavior};
use uuid::Uuid;

use crate::{
    core::{Worker, WorkerType},
    routers::{http::vllm_pd_router::VllmPDRouter, router_manager::RouterManager, RouterTrait},
    server::AppState,
    service_discovery::{ServiceDiscoveryConfig, TrackedPodLedger},
};
use collect::WorkerCollector;
use contract::{
    Clock, Evaluation, MetricsStatus, Outcome, ScalingConfig, ScalingStrategy, ScopePolicy,
    Snapshot, StrategySpec, SystemClock,
};
use harness::ControllerHarness;
use ingress::Ingress;
use k8s::{PodCollector, PodIdentities};
use membership::Membership;
use publish::prometheus;

pub struct PublishedWindow {
    pub snapshot: Snapshot,
    pub evaluation: Evaluation,
}

struct Scope {
    policy: Arc<ScopePolicy>,
    ingress: Arc<Ingress>,
    harness: Mutex<ControllerHarness>,
    latest: RwLock<Arc<PublishedWindow>>,
    activity: Arc<Activity>,
    basis: RwLock<Option<Basis>>,
}

impl Scope {
    fn new(
        policy: ScopePolicy,
        epoch: Uuid,
        clock: Arc<dyn Clock>,
        strategy: Arc<dyn ScalingStrategy>,
    ) -> Self {
        let now = clock.now_ms();
        let snapshot = Snapshot::empty(&policy, epoch, now);
        let policy = Arc::new(policy);
        let mut harness = ControllerHarness::new(policy.clone(), epoch, strategy);
        let evaluation = harness.evaluate(&snapshot, now);
        Self {
            ingress: Ingress::new(clock, policy.slo),
            policy,
            activity: Arc::default(),
            basis: RwLock::default(),
            harness: Mutex::new(harness),
            latest: RwLock::new(Arc::new(PublishedWindow {
                snapshot,
                evaluation,
            })),
        }
    }

    fn publish(
        &self,
        membership: Membership,
        stamp: Option<u64>,
        pressure: bool,
        collection: &Collection,
    ) {
        let (end_ms, mut ingress, routes) = self.ingress.cut();
        ingress.stage_reservations_now = membership.reservation_counts();
        let prior = self.latest.read();
        // The worker interval can include completions from just before the previous ingress cut.
        ingress.prefill_offers.non_text_carry |= prior.snapshot.unattributed_capacity_pressure;
        let mut key = prior.snapshot.key.clone();
        key.sequence += 1;
        let snapshot = Snapshot {
            key,
            start_ms: prior.snapshot.end_ms,
            end_ms,
            ingress,
            routes,
            unattributed_capacity_pressure: pressure,
            exclusive: membership.exclusive,
            ingress_observed_at_ms: Some(end_ms),
            units: membership.units,
            reservations: membership.reservations,
            static_pairs_configured: membership.static_pairs_configured,
            pod_source: membership.pod_source,
            membership_observed_at_ms: stamp,
        };
        drop(prior);
        let evaluation = self
            .harness
            .lock()
            .evaluate(&snapshot, collection.clock.now_ms());
        prometheus::publish(
            &self.policy,
            &snapshot,
            &evaluation,
            collection.actuation_enabled,
            collection.clock.as_ref(),
        );
        *self.latest.write() = Arc::new(PublishedWindow {
            snapshot,
            evaluation,
        });
    }
}

pub struct ScalingRuntime {
    collection: Arc<Collection>,
    task: JoinHandle<()>,
    pod_task: Option<JoinHandle<()>>,
}

impl Drop for ScalingRuntime {
    fn drop(&mut self) {
        self.task.abort();
        if let Some(task) = &self.pod_task {
            task.abort();
        }
        *self.collection.publishing.lock() = false;
        for scope in self.collection.scopes.values() {
            prometheus::withdraw(&scope.policy);
        }
    }
}

impl ScalingRuntime {
    pub(crate) fn start(
        config: ScalingConfig,
        app: &AppState,
        discovery: Option<(ServiceDiscoveryConfig, TrackedPodLedger)>,
    ) -> Result<Option<Arc<Self>>, String> {
        if !config.enabled {
            return Ok(None);
        }
        config.validate()?;
        let clock: Arc<dyn Clock> = Arc::new(SystemClock::default());
        let manager = app.router_manager.clone();
        let router = match &manager {
            Some(manager) => manager.pd_router().ok_or("no managed P/D router")?,
            None => app.router.clone(),
        };
        if !router.as_any().is::<VllmPDRouter>() {
            return Err("enabled scaling requires a concrete vLLM P/D router".into());
        }
        let discovery = discovery.map(|(config_sd, ledger)| {
            let age = config
                .scopes
                .iter()
                .map(|s| s.observations.max_source_age_ms)
                .min()
                .unwrap();
            (
                Arc::new(PodCollector::new(config_sd, Duration::from_millis(age))),
                ledger,
            )
        });
        let pod_task = discovery.as_ref().map(|(pods, _)| {
            let pods = pods.clone();
            tokio::spawn(async move {
                pods.run().await;
            })
        });
        let epoch = Uuid::new_v4();
        let mut scopes = BTreeMap::new();
        for policy in config.scopes {
            let strategy: Arc<dyn ScalingStrategy> = match policy.strategy {
                StrategySpec::ObserveOnly => Arc::new(contract::ObserveOnly),
                StrategySpec::Reactive(params) => Arc::new(strategy::ReactiveStrategy::new(params)),
            };
            scopes.insert(
                policy.binding.model.clone(),
                Scope::new(policy, epoch, clock.clone(), strategy),
            );
        }
        let collection = Arc::new(Collection {
            scopes,
            router,
            discovery,
            manager,
            identities: Mutex::default(),
            clock: clock.clone(),
            metrics_bases: config.metrics_bases,
            workers: AsyncMutex::new(WorkerCollector::new(
                app.context.client.clone(),
                app.context.router_config.api_key.clone(),
                clock,
            )),
            actuation_enabled: config.actuation_enabled,
            publishing: Mutex::new(true),
            unassigned_pressure: AtomicBool::new(false),
            unassigned_work: AtomicU64::new(0),
        });
        publish::describe();
        for scope in collection.scopes.values() {
            prometheus::withdraw(&scope.policy);
        }
        let periodic = collection.clone();
        let task = tokio::spawn(async move {
            let mut ticks = tokio::time::interval(Duration::from_millis(config.interval_ms));
            ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                ticks.tick().await;
                let mut workers = periodic.workers.lock().await;
                periodic.tick(&mut workers).await;
            }
        });
        Ok(Some(Arc::new(Self {
            collection,
            task,
            pod_task,
        })))
    }

    fn scope(&self, id: &str) -> Option<&Scope> {
        self.collection.scopes.values().find(|s| s.policy.id == id)
    }

    pub fn evaluation(&self, scope: &str) -> Option<Arc<PublishedWindow>> {
        Some(self.scope(scope)?.latest.read().clone())
    }

    pub async fn refresh(&self, scope: &str) -> Option<Arc<PublishedWindow>> {
        let scope = self.scope(scope)?;
        let mut workers = self.collection.workers.lock().await;
        self.collection.tick(&mut workers).await;
        Some(scope.latest.read().clone())
    }

    fn selected_owner(
        &self,
        requested: Option<&str>,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Option<&str> {
        let model = prefill.model_id();
        if !inventory::named(model)
            || decode.model_id() != model
            || requested.is_some_and(|m| m != model)
            || !matches!(prefill.worker_type(), WorkerType::Prefill { .. })
            || decode.worker_type() != WorkerType::Decode
        {
            return None;
        }
        let (key, scope) = self.collection.scopes.get_key_value(model)?;
        if !self.collection.basis_current(scope) {
            return None;
        }
        // Program may retain a same-URL Arc across a live registry replacement.
        let registry = self.collection.pd().worker_registry();
        [prefill, decode]
            .iter()
            .all(|w| {
                registry
                    .get_by_url(w.url())
                    .is_some_and(|live| std::ptr::addr_eq(live.as_ref(), *w))
            })
            .then_some(key)
    }

    fn unowned_selection(
        &self,
        requested: Option<&str>,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> AmbiguousActivity {
        let names = [prefill.model_id(), decode.model_id()];
        let all = names.iter().any(|m| !inventory::named(m))
            || names
                .iter()
                .filter_map(|m| self.collection.scopes.get(*m))
                .any(|s| !self.collection.basis_current(s));
        let scopes =
            self.collection.scopes.iter().filter(|(m, _)| {
                all || names.contains(&m.as_str()) || requested == Some(m.as_str())
            });
        let guards = scopes
            .map(|(_, s)| {
                s.activity.live.fetch_add(1, Ordering::AcqRel);
                s.activity.latched.store(true, Ordering::Release);
                self.collection.withdraw_if_leased(s);
                s.activity.clone()
            })
            .collect();
        AmbiguousActivity(guards)
    }

    fn unassigned_work(&self, enter: bool) {
        let collection = &self.collection;
        if enter {
            collection
                .unassigned_pressure
                .store(true, Ordering::Relaxed);
            collection.unassigned_work.fetch_add(1, Ordering::Relaxed);
            for s in collection.scopes.values() {
                collection.withdraw_if_leased(s);
            }
        } else {
            collection.unassigned_work.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn unattributed_wait(&self, route: &'static str, enter: bool) {
        self.unassigned_work(enter);
        publish::unattributed_wait(route, enter);
    }

    fn unattributed_outcome(&self, route: &'static str, outcome: Outcome) {
        if matches!(outcome, Outcome::CapacityRejected(_) | Outcome::Timeout) {
            self.collection
                .unassigned_pressure
                .store(true, Ordering::Relaxed);
        }
        publish::unattributed_outcome(route, outcome);
    }
}

struct Collection {
    // Key by canonical model for the request path. Admin reads use the URL-safe scope ID.
    scopes: BTreeMap<String, Scope>,
    router: Arc<dyn RouterTrait>,
    discovery: Option<(Arc<PodCollector>, TrackedPodLedger)>,
    manager: Option<Arc<RouterManager>>,
    identities: Mutex<PodIdentities>,
    clock: Arc<dyn Clock>,
    metrics_bases: BTreeMap<String, String>,
    workers: AsyncMutex<WorkerCollector>,
    actuation_enabled: bool,
    publishing: Mutex<bool>,
    unassigned_pressure: AtomicBool,
    unassigned_work: AtomicU64,
}

#[derive(Default)]
struct Activity {
    live: AtomicU64,
    latched: AtomicBool,
}

struct AmbiguousActivity(Vec<Arc<Activity>>);
impl Drop for AmbiguousActivity {
    fn drop(&mut self) {
        for a in &self.0 {
            a.live.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[derive(Clone, Copy)]
struct Basis {
    registry: u64,
    pod_revision: Option<u64>,
    fresh_until: u64,
}

impl Collection {
    fn pd(&self) -> &VllmPDRouter {
        self.router
            .as_any()
            .downcast_ref()
            .expect("validated P/D router")
    }

    fn basis_current(&self, scope: &Scope) -> bool {
        scope.basis.read().is_some_and(|b| {
            self.clock.now_ms() < b.fresh_until
                && self.pd().worker_registry().revision() == b.registry
                && self.manager.as_ref().is_none_or(|m| m.router_count() == 1)
                && self.discovery.as_ref().is_none_or(|(pods, _)| {
                    let p = pods.snapshot();
                    p.synced && Some(p.revision) == b.pod_revision
                })
        })
    }

    fn withdraw_if_leased(&self, scope: &Scope) {
        let latest = scope.latest.read();
        if self.actuation_enabled
            && [
                latest.evaluation.recommendation.prefill,
                latest.evaluation.recommendation.decode,
            ]
            .iter()
            .any(|d| d.valid_until_ms.is_some())
        {
            prometheus::withdraw(&scope.policy);
        }
    }

    fn capture(&self) -> Vec<(Membership, Option<u64>, Basis)> {
        let raw = self.pd().routing_snapshot();
        let pods = self.discovery.as_ref().map(|(collector, ledger)| {
            let pods = collector.snapshot();
            let tracked = ledger.snapshot();
            self.identities.lock().join(&pods, tracked.as_ref(), &raw)
        });
        let now = self.clock.now_ms();
        let pod_stamp = pods
            .as_ref()
            .and_then(|p| p.observed_at)
            .and_then(|t| self.clock.monotonic_ms_at(t));
        let mut parts = inventory::partition(
            &raw,
            pods.as_ref(),
            self.scopes.keys().cloned(),
            &self.metrics_bases,
        );
        let (rev, end_rev) = raw.registry_revision;
        let exclusive_router = self.manager.as_ref().is_none_or(|m| m.router_count() == 1);
        self.scopes
            .iter()
            .map(|(model, scope)| {
                let mut members = parts
                    .remove(model)
                    .expect("partition for configured model")
                    .reconcile(
                        model,
                        &scope.policy.binding.dp_size,
                        rev,
                        pods.as_ref(),
                        pod_stamp,
                        raw.configured_pairs,
                    );
                members.exclusive &= exclusive_router;
                let max_age = scope.policy.observations.max_source_age_ms;
                let fresh_until = pod_stamp.unwrap_or(now).min(now).saturating_add(max_age);
                let stamp = (rev == end_rev
                    && (!members.pod_source.configured
                        || (members.pod_source.synced
                            && pod_stamp.is_some()
                            && now < fresh_until)))
                    .then_some(now);
                (
                    members,
                    stamp,
                    Basis {
                        registry: rev,
                        pod_revision: pods.as_ref().map(|p| p.revision),
                        fresh_until,
                    },
                )
            })
            .collect()
    }

    async fn tick(&self, collector: &mut WorkerCollector) {
        let before = self.capture();
        let targets: Vec<_> = before
            .iter()
            .flat_map(|(m, _, _)| m.targets.iter().map(|(_, _, e)| e.clone()))
            .collect();
        let mut batch = collector
            .collect(&targets, &self.metrics_bases)
            .await
            .into_iter();
        let after = self.capture();
        let publishing = self.publishing.lock();
        if !*publishing {
            return;
        }
        let pressure = self.unassigned_pressure.swap(false, Ordering::Relaxed)
            || self.unassigned_work.load(Ordering::Relaxed) != 0;
        for (i, (scope, (mut current, mut stamp, basis))) in
            self.scopes.values().zip(after).enumerate()
        {
            let (initial, first_stamp, _) = &before[i];
            let samples = batch.by_ref().take(initial.targets.len());
            if first_stamp.is_none() || stamp.is_none() || !initial.same_basis(&current) {
                stamp = None;
                collector.invalidate(initial.targets.iter().map(|(_, _, t)| t));
                samples.for_each(drop);
            } else {
                for ((unit, rank, _), sample) in current.targets.iter().zip(samples) {
                    current.exclusive &= sample.metrics_status != MetricsStatus::AmbiguousTarget;
                    current.units[*unit].engines[*rank].telemetry = sample;
                }
            }
            *scope.basis.write() = stamp.filter(|_| current.exclusive).map(|_| basis);
            let ambiguous = scope.activity.latched.swap(false, Ordering::AcqRel)
                || scope.activity.live.load(Ordering::Acquire) != 0;
            scope.publish(current, stamp, pressure || ambiguous, self);
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod routing_tests;
