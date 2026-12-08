//! Opt-in physical P/D pool observations and bounded recommendations. See docs/scaling.md.
pub mod collect;
pub mod contract;
pub(crate) mod frames;
pub mod harness;
pub mod ingress;
pub mod membership;
pub mod publish;
pub mod strategy;

use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use parking_lot::{Mutex, RwLock};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{sync::Mutex as AsyncMutex, task::JoinHandle, time::MissedTickBehavior};
use uuid::Uuid;

use crate::{
    routers::{http::vllm_pd_router::VllmPDRouter, RouterTrait},
    service_discovery::DiscoveryHandle,
};
use collect::WorkerCollector;
use contract::{
    Clock, Evaluation, Outcome, ScalingConfig, ScalingStrategy, ScopePolicy, Snapshot,
    StrategySpec, GENERATION_ROUTES,
};
use harness::ControllerHarness;
use ingress::Ingress;
use membership::{reconcile, Membership};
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
}

impl Drop for ScalingRuntime {
    fn drop(&mut self) {
        self.task.abort();
        *self.collection.publishing.lock() = false;
        for scope in self.collection.scopes.values() {
            prometheus::withdraw(&scope.policy);
        }
    }
}

impl ScalingRuntime {
    pub fn start(
        config: ScalingConfig,
        router: Arc<dyn RouterTrait>,
        client: reqwest::Client,
        api_key: Option<String>,
        discovery: Option<DiscoveryHandle>,
        clock: Arc<dyn Clock>,
    ) -> Result<Option<Arc<Self>>, String> {
        Self::start_with_strategies(
            config,
            router,
            client,
            api_key,
            discovery,
            clock,
            BTreeMap::new(),
        )
    }

    pub(crate) fn start_with_strategies(
        config: ScalingConfig,
        router: Arc<dyn RouterTrait>,
        client: reqwest::Client,
        api_key: Option<String>,
        discovery: Option<DiscoveryHandle>,
        clock: Arc<dyn Clock>,
        mut strategies: BTreeMap<String, Arc<dyn ScalingStrategy>>,
    ) -> Result<Option<Arc<Self>>, String> {
        config.validate()?;
        if !config.enabled {
            return Ok(None);
        }
        if !router.as_any().is::<VllmPDRouter>() {
            return Err("enabled scaling requires a concrete vLLM P/D router".into());
        }
        if let Some(handle) = &discovery {
            handle.limit_observation_age(
                config
                    .scopes
                    .iter()
                    .map(|s| s.observations.max_source_age_ms)
                    .min()
                    .unwrap(),
            );
        }
        let epoch = Uuid::new_v4();
        let mut scopes = BTreeMap::new();
        for policy in config.scopes {
            let strategy = strategies
                .remove(&policy.id)
                .unwrap_or_else(|| match policy.strategy {
                    StrategySpec::ObserveOnly => Arc::new(contract::ObserveOnly),
                    StrategySpec::Reactive(params) => {
                        Arc::new(strategy::ReactiveStrategy::new(params))
                    }
                });
            scopes.insert(
                policy.binding.model.clone(),
                Scope::new(policy, epoch, clock.clone(), strategy),
            );
        }
        if let Some((id, _)) = strategies.first_key_value() {
            return Err(format!("strategy provided for unknown scope {id}"));
        }
        let collection = Arc::new(Collection {
            scopes,
            router,
            discovery,
            clock: clock.clone(),
            metrics_bases: config.metrics_bases,
            workers: AsyncMutex::new(WorkerCollector::new(client, api_key, clock)),
            actuation_enabled: config.actuation_enabled,
            publishing: Mutex::new(true),
            unassigned_pressure: AtomicBool::new(false),
            unassigned_work: AtomicU64::new(0),
        });
        if collection.scopes.len() > 1 && !overlapping_pools(&collection.capture()).is_empty() {
            return Err(
                "scaling scopes share physical workers; configure one canonical model per pool"
                    .into(),
            );
        }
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
        Ok(Some(Arc::new(Self { collection, task })))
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

    fn unassigned_work(&self, enter: bool) {
        let collection = &self.collection;
        if enter {
            collection
                .unassigned_pressure
                .store(true, Ordering::Relaxed);
            collection.unassigned_work.fetch_add(1, Ordering::Relaxed);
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
    discovery: Option<DiscoveryHandle>,
    clock: Arc<dyn Clock>,
    metrics_bases: BTreeMap<String, String>,
    workers: AsyncMutex<WorkerCollector>,
    actuation_enabled: bool,
    publishing: Mutex<bool>,
    unassigned_pressure: AtomicBool,
    unassigned_work: AtomicU64,
}

// A wildcard registration or reused Pod must not give two scopes authority over the same replica.
fn overlapping_pools(plans: &[(Membership, Option<u64>)]) -> BTreeSet<usize> {
    let mut owners = HashMap::new();
    let mut overlaps = BTreeSet::new();
    for (i, (membership, _)) in plans.iter().enumerate() {
        for key in membership.physical_keys() {
            if let Some(prev) = owners.insert(key, i) {
                if prev != i {
                    overlaps.extend([prev, i]);
                }
            }
        }
    }
    overlaps
}

impl Collection {
    fn capture(&self) -> Vec<(Membership, Option<u64>)> {
        let pd = self
            .router
            .as_any()
            .downcast_ref::<VllmPDRouter>()
            .expect("validated P/D router");
        self.scopes
            .values()
            .map(|scope| {
                let binding = &scope.policy.binding;
                let view = pd.scaling_view(&binding.model).inspect_err(|error| {
                    tracing::warn!(%error, scope = %scope.policy.id, "Scaling membership unavailable");
                });
                let now = self.clock.now_ms();
                let stamp = view.as_ref().ok().map(|_| now);
                let members = reconcile(
                    view.unwrap_or_default(),
                    self.discovery.as_ref(),
                    &binding.model,
                    &binding.dp_size,
                    self.clock.as_ref(),
                );
                (members, stamp)
            })
            .collect()
    }

    async fn tick(&self, collector: &mut WorkerCollector) {
        let before = self.capture();
        let targets: Vec<_> = before
            .iter()
            .flat_map(|(m, _)| m.targets.iter().map(|(_, _, e)| e.clone()))
            .collect();
        let mut batch = collector
            .collect(&targets, &self.metrics_bases)
            .await
            .into_iter();
        let after = self.capture();
        let mut conflicts = overlapping_pools(&before);
        conflicts.extend(overlapping_pools(&after));
        let publishing = self.publishing.lock();
        if !*publishing {
            return;
        }
        let pressure = self.unassigned_pressure.swap(false, Ordering::Relaxed)
            || self.unassigned_work.load(Ordering::Relaxed) != 0;
        for (i, (scope, (mut current, mut stamp))) in self.scopes.values().zip(after).enumerate() {
            let (initial, first_stamp) = &before[i];
            let samples = batch.by_ref().take(initial.targets.len());
            if conflicts.contains(&i)
                || first_stamp.is_none()
                || stamp.is_none()
                || !initial.same_basis(&current)
            {
                stamp = None;
                collector.invalidate(initial.targets.iter().map(|(_, _, t)| t));
                samples.for_each(drop);
            } else {
                for ((unit, rank, _), sample) in current.targets.iter().zip(samples) {
                    current.units[*unit].engines[*rank].telemetry = sample;
                }
            }
            scope.publish(current, stamp, pressure, self);
        }
    }
}

pub(crate) async fn observe_ingress(
    State(runtime): State<Arc<ScalingRuntime>>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() == http::Method::POST {
        if let Some(route) = GENERATION_ROUTES
            .into_iter()
            .find(|r| *r == request.uri().path())
        {
            return ingress::observe_routed(runtime, route, request, next).await;
        }
    }
    next.run(request).await
}
