//! Opt-in observations and actuator publication for a disaggregated vLLM router.
//!
//! Set `VLLM_ROUTER_SCALING_CONFIG` to a JSON file. For a dedicated model
//! listener, a minimal config is
//! `{"scopes":[{"id":"chat","binding":{"model":"served-model"}}]}`.
//! Bind shared listeners explicitly with disjoint routes or authorities.
//!
//! `ScalingRuntime::start_with_strategies` accepts a strategy per scope.
//! The default `ObserveOnly` strategy recommends holding. In shadow mode
//! GET exposes the full decision. Pull and operator consumers can read the
//! current evaluation's time-limited actuation lease.
//! Removal requires `bounds.drain_supported` and a stable observation window.
//! A deployment with hard endpoint pairs must describe its legal future
//! unit counts with `bounds.topology` (a fixed ratio or explicit pairs).
pub mod collect;
pub mod contract;
pub(crate) mod frames;
pub mod harness;
pub mod ingress;
pub mod membership;
pub mod publish;

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod app_tests;

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use parking_lot::{Mutex, RwLock};
use tokio::{sync::Mutex as AsyncMutex, task::JoinHandle, time::MissedTickBehavior};
use uuid::Uuid;

use crate::{
    routers::{http::vllm_pd_router::VllmPDRouter, RouterTrait},
    service_discovery::ServiceDiscoveryConfig,
};
use collect::WorkerCollector;
use contract::{
    BlockReason, Clock, ControlInput, Decision, EngineTelemetry, IngressWindow, Intent,
    ObserveOnly, OperatorToken, PublicationMode, RolloutStatus, ScalingConfig, ScalingStrategy,
    ScopePolicy, Snapshot, SnapshotKey, StrategySpec,
};
use harness::ControllerHarness;
use ingress::Ingress;
use membership::{reconcile, Membership, PdView, PodInventory};

pub struct Evaluation {
    pub snapshot: Arc<Snapshot>,
    pub mode: PublicationMode,
    pub decision: Decision,
    pub rollout: RolloutStatus,
    pub diagnostics: Vec<BlockReason>,
    pub control: ControlInput,
    metrics: publish::ObservationMetrics,
    operator_feedback: Option<Arc<publish::FeedbackReceipt>>,
}

impl Evaluation {
    fn new(
        snapshot: Arc<Snapshot>,
        mode: PublicationMode,
        harness: &mut ControllerHarness,
        control: ControlInput,
        metrics: publish::ObservationMetrics,
        operator_feedback: Option<Arc<publish::FeedbackReceipt>>,
        now: u64,
    ) -> Arc<Self> {
        let decision = harness.evaluate_at(&snapshot, &control, now);
        Arc::new(Self {
            snapshot,
            mode,
            decision,
            rollout: harness.rollout(),
            diagnostics: harness.diagnostics().to_vec(),
            control,
            metrics,
            operator_feedback,
        })
    }

    /// An external reader checks the lease against the current time in this
    /// router epoch, even if the collector has stopped publishing snapshots.
    pub fn actuation_lease(&self, now_ms: u64) -> Option<&Intent> {
        match (self.mode, &self.decision) {
            (PublicationMode::Pull | PublicationMode::Operator, Decision::Recommend(intent))
                if intent.is_valid_at(now_ms) =>
            {
                Some(intent)
            }
            _ => None,
        }
    }
}

struct Scope {
    policy: Arc<ScopePolicy>,
    ingress: Arc<Ingress>,
    // Serializes every read-modify-publish operation, including feedback during a scrape.
    harness: Mutex<ControllerHarness>,
    latest: RwLock<Arc<Evaluation>>,
}

impl Scope {
    fn new(
        policy: ScopePolicy,
        mode: PublicationMode,
        epoch: Uuid,
        clock: Arc<dyn Clock>,
        strategy: Arc<dyn ScalingStrategy>,
    ) -> Self {
        let now = clock.now_ms();
        let snapshot = Snapshot {
            key: SnapshotKey {
                scope: policy.id.clone(),
                router_epoch: epoch,
                sequence: 0,
            },
            start_ms: now,
            end_ms: now,
            ingress_observed_at_ms: None,
            ingress: IngressWindow::empty(policy.slo),
            units: Vec::new(),
            reservations: Vec::new(),
            allowed_pairs: None,
            pod_source: Default::default(),
            membership_observed_at_ms: None,
        };
        let policy = Arc::new(policy);
        let mut harness = ControllerHarness::new(policy.clone(), epoch, clock.clone(), strategy);
        let latest = Evaluation::new(
            Arc::new(snapshot),
            mode,
            &mut harness,
            ControlInput::default(),
            Default::default(),
            None,
            now,
        );
        Self {
            ingress: Ingress::new(clock, policy.slo),
            policy,
            harness: Mutex::new(harness),
            latest: RwLock::new(latest),
        }
    }

    fn latest(&self) -> Arc<Evaluation> {
        self.latest.read().clone()
    }

    fn publish(
        &self,
        mut membership: Membership,
        stamp: Option<u64>,
        measurements: &mut impl Iterator<Item = EngineTelemetry>,
        update: Option<(&SnapshotKey, &ControlInput)>,
        clock: &dyn Clock,
    ) -> Result<(), RefreshError> {
        for (unit_index, engine_index, _) in &membership.targets {
            let unit = &mut membership.units[*unit_index];
            let mut telemetry = measurements.next().expect("one measurement per target");
            if let Some(profile) = &self.policy.capacity_profile {
                telemetry.apply_profile(profile.limits.get(unit.role));
            }
            unit.engines[*engine_index].telemetry = telemetry;
        }
        let mut harness = self.harness.lock();
        let previous = self.latest();
        // A writer may have advanced while this batch was in flight. Keep its
        // newer control state and still publish every collected counter interval.
        let validated = update.map_or(Ok(()), |(basis, input)| {
            Self::validate_update(&previous, &harness, basis, input, clock.now_ms())
        });
        let (end_ms, mut ingress) = self.ingress.cut();
        ingress.stage_reservations_now = membership.reservation_counts();
        let mut key = previous.snapshot.key.clone();
        key.sequence += 1;
        let snapshot = Snapshot {
            key,
            start_ms: previous.snapshot.end_ms,
            end_ms,
            ingress_observed_at_ms: Some(end_ms),
            ingress,
            units: membership.units,
            reservations: membership.reservations,
            allowed_pairs: membership.allowed_pairs,
            pod_source: membership.pod_source,
            membership_observed_at_ms: stamp,
        };
        let mut control = previous.control.clone();
        if let Some((_, update)) = update.filter(|_| validated.is_ok()) {
            if update.platform.is_some() {
                control.platform.clone_from(&update.platform);
            }
            if update.feedback.is_some() {
                control.feedback.clone_from(&update.feedback);
            }
        }
        let metrics = publish::ObservationMetrics::from_snapshot(
            &snapshot,
            &self.policy.observations,
            previous.metrics,
        );
        let next = Evaluation::new(
            Arc::new(snapshot),
            previous.mode,
            &mut harness,
            control,
            metrics,
            previous.operator_feedback.clone(),
            clock.now_ms(),
        );
        *self.latest.write() = next;
        validated
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RefreshError {
    #[error("unknown scaling scope")]
    UnknownScope,
    #[error("snapshot basis belongs to another router epoch or a future collection")]
    InvalidBasis,
    #[error("control observation is from the future or conflicts with a newer receipt")]
    InvalidReceipt,
    #[error("feedback does not refer to the active intent")]
    IntentMismatch,
}

impl Scope {
    fn validate_update(
        latest: &Evaluation,
        harness: &ControllerHarness,
        basis: &SnapshotKey,
        update: &ControlInput,
        now: u64,
    ) -> Result<(), RefreshError> {
        let current = &latest.snapshot.key;
        if current.router_epoch != basis.router_epoch || basis.sequence > current.sequence {
            return Err(RefreshError::InvalidBasis);
        }
        if update
            .platform
            .as_ref()
            .is_some_and(|p| !harness.accepts_platform(p, now))
        {
            return Err(RefreshError::InvalidReceipt);
        }
        if let Some(feedback) = &update.feedback {
            let last = latest.control.feedback.as_ref();
            if (latest.operator_feedback.is_some() && last != Some(feedback))
                || feedback.observed_at_ms > now
                || last.is_some_and(|previous| {
                    feedback.observed_at_ms < previous.observed_at_ms
                        || feedback.observed_at_ms == previous.observed_at_ms
                            && feedback != previous
                })
            {
                return Err(RefreshError::InvalidReceipt);
            }
            if last != Some(feedback)
                && !harness.active_intent().is_some_and(|intent| {
                    feedback.router_epoch == current.router_epoch
                        && feedback.intent_id == intent.intent_id
                        && feedback.sequence == intent.sequence
                        && intent.is_valid_at(feedback.observed_at_ms)
                        && intent.is_valid_at(now)
                })
            {
                return Err(RefreshError::IntentMismatch);
            }
        }
        Ok(())
    }
}

/// Task ownership follows the mounted app. Collection futures and Pod watches
/// are cancelled together when the last application owner is dropped.
pub struct ScalingRuntime {
    scopes: Arc<BTreeMap<String, Scope>>,
    collection: Arc<Collection>,
    tasks: Vec<JoinHandle<()>>,
    pub(crate) operator_bearer_token: Option<OperatorToken>,
    feedback_max_skew_ms: u64,
}

impl Drop for ScalingRuntime {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

impl ScalingRuntime {
    pub fn start(
        config: ScalingConfig,
        router: Arc<dyn RouterTrait>,
        client: reqwest::Client,
        api_key: Option<String>,
        discovery: Option<ServiceDiscoveryConfig>,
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

    /// An embedder can supply a strategy independently for each configured scope.
    pub fn start_with_strategies(
        config: ScalingConfig,
        router: Arc<dyn RouterTrait>,
        client: reqwest::Client,
        api_key: Option<String>,
        discovery: Option<ServiceDiscoveryConfig>,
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
        let watch = pod_watch_config(
            config.pod_watch.map(Into::into).or(discovery),
            &config.scopes,
        );
        let epoch = Uuid::new_v4();
        let scopes = Arc::new(
            config
                .scopes
                .into_iter()
                .map(|policy| {
                    let strategy =
                        strategies
                            .remove(&policy.id)
                            .unwrap_or_else(|| match policy.strategy {
                                StrategySpec::ObserveOnly => Arc::new(ObserveOnly),
                            });
                    (
                        policy.id.clone(),
                        Scope::new(
                            policy,
                            config.publication_mode,
                            epoch,
                            clock.clone(),
                            strategy,
                        ),
                    )
                })
                .collect::<BTreeMap<_, _>>(),
        );
        if let Some((id, _)) = strategies.first_key_value() {
            return Err(format!("strategy provided for unknown scope {id}"));
        }
        let pods = PodInventory::default();
        let mut tasks = Vec::new();
        if let Some(config) = watch {
            pods.watch_configured();
            let inventory = pods.clone();
            let clock = clock.clone();
            tasks.push(tokio::spawn(
                async move { inventory.watch(config, clock).await },
            ));
        }
        let collection = Arc::new(Collection {
            router,
            pods,
            clock: clock.clone(),
            metrics_bases: config.metrics_bases,
            workers: AsyncMutex::new(WorkerCollector::new(client, api_key, clock)),
        });
        let periodic = collection.clone();
        let observed = scopes.clone();
        tasks.push(tokio::spawn(async move {
            let mut ticks = tokio::time::interval(Duration::from_millis(config.interval_ms));
            ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                ticks.tick().await;
                let mut workers = periodic.workers.lock().await;
                periodic
                    .tick(&observed, &mut workers, None)
                    .await
                    .expect("collection without a control update cannot be rejected");
            }
        }));
        Ok(Some(Arc::new(Self {
            scopes,
            collection,
            tasks,
            operator_bearer_token: config.operator_bearer_token,
            feedback_max_skew_ms: config.feedback_max_skew_ms,
        })))
    }

    pub fn evaluation(&self, scope: &str) -> Option<Arc<Evaluation>> {
        Some(self.scopes.get(scope)?.latest())
    }

    /// Collect a fresh observation batch and return this scope's evaluation
    /// from that batch. Shared metrics endpoints and counter baselines are
    /// collected together, just as they are on a periodic tick.
    pub async fn refresh(&self, scope: &str) -> Result<Arc<Evaluation>, RefreshError> {
        self.refresh_scope(scope, None).await
    }

    /// Apply independently timestamped platform and actuator observations to
    /// the named epoch and publish them together with the next fresh snapshot.
    /// After the first HTTP feedback receipt, actuator status follows that
    /// writer's sequence. Independent platform observations can still advance.
    pub async fn refresh_with_control(
        &self,
        basis: &SnapshotKey,
        update: ControlInput,
    ) -> Result<Arc<Evaluation>, RefreshError> {
        self.refresh_scope(&basis.scope, Some((basis, &update)))
            .await
    }

    async fn refresh_scope(
        &self,
        id: &str,
        update: Option<(&SnapshotKey, &ControlInput)>,
    ) -> Result<Arc<Evaluation>, RefreshError> {
        let scope = self.scopes.get(id).ok_or(RefreshError::UnknownScope)?;
        let mut workers = self.collection.workers.lock().await;
        if let Some((basis, control)) = update {
            let harness = scope.harness.lock();
            Scope::validate_update(
                &scope.latest(),
                &harness,
                basis,
                control,
                self.collection.clock.now_ms(),
            )?;
        }
        self.collection
            .tick(&self.scopes, &mut workers, update)
            .await?;
        Ok(scope.latest())
    }
}

fn pod_watch_config(
    watch: Option<ServiceDiscoveryConfig>,
    scopes: &[ScopePolicy],
) -> Option<ServiceDiscoveryConfig> {
    let mut watch = watch.filter(|d| {
        d.enabled && d.pd_mode && !(d.prefill_selector.is_empty() && d.decode_selector.is_empty())
    })?;
    let max_age_ms = scopes
        .iter()
        .map(|s| s.observations.max_source_age_ms)
        .min()?;
    // Relist quiet pools before the strictest scope's membership expires.
    // The Pod watcher applies a one-second floor. Shorter freshness limits
    // conservatively block actions between successful observations.
    watch.check_interval = watch
        .check_interval
        .min(Duration::from_millis(max_age_ms.div_ceil(2)));
    Some(watch)
}

struct Collection {
    router: Arc<dyn RouterTrait>,
    pods: PodInventory,
    clock: Arc<dyn Clock>,
    metrics_bases: BTreeMap<String, String>,
    // One writer owns both the counter baselines and the order of publication.
    workers: AsyncMutex<WorkerCollector>,
}

impl Collection {
    async fn tick(
        &self,
        scopes: &BTreeMap<String, Scope>,
        collector: &mut WorkerCollector,
        update: Option<(&SnapshotKey, &ControlInput)>,
    ) -> Result<(), RefreshError> {
        let pd = self
            .router
            .as_any()
            .downcast_ref::<VllmPDRouter>()
            .expect("validated router");
        let mut plans = Vec::with_capacity(scopes.len());
        let mut targets = Vec::new();
        for scope in scopes.values() {
            let binding = &scope.policy.binding;
            let (view, stamp) = match pd.scaling_view(&binding.model) {
                Ok(view) => (view, Some(self.clock.now_ms())),
                Err(error) => {
                    tracing::warn!(%error, scope=%scope.policy.id, "Scaling membership unavailable");
                    (PdView::default(), None)
                }
            };
            let membership = reconcile(view, &self.pods, &binding.model, &binding.dp_size);
            targets.extend(
                membership
                    .targets
                    .iter()
                    .map(|(_, _, target)| target.clone()),
            );
            plans.push((scope, membership, stamp));
        }
        let batch = collector.collect(&targets, &self.metrics_bases, None).await;
        let mut measurements = batch.into_iter();
        let mut result = Ok(());
        for (scope, membership, stamp) in plans {
            let control = update.filter(|(key, _)| key.scope == scope.policy.id);
            let published = scope.publish(
                membership,
                stamp,
                &mut measurements,
                control,
                self.clock.as_ref(),
            );
            result = result.and(published);
        }
        result
    }
}

pub(crate) async fn observe_ingress(
    State(runtime): State<Arc<ScalingRuntime>>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    let authority = request
        .uri()
        .authority()
        .map(|v| v.as_str())
        .or_else(|| request.headers().get(http::header::HOST)?.to_str().ok());
    let scope = runtime.scopes.values().find(|scope| {
        let b = &scope.policy.binding;
        request.method() == http::Method::POST
            && b.routes.iter().any(|r| r == path)
            && b.authority
                .as_deref()
                .is_none_or(|a| authority.is_some_and(|v| a.eq_ignore_ascii_case(v)))
    });
    if let Some(scope) = scope {
        scope.ingress.observe_service(request, next).await
    } else {
        next.run(request).await
    }
}
