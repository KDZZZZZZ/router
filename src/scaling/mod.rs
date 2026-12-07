//! Opt-in, read-only observations for a disaggregated vLLM router.
//!
//! Set `VLLM_ROUTER_SCALING_CONFIG` to a JSON file. For a dedicated model
//! listener, a minimal config is
//! `{"scopes":[{"id":"chat","binding":{"model":"served-model"}}]}`.
//! Bind shared listeners explicitly with disjoint routes or authorities.
pub mod collect;
pub mod contract;
pub(crate) mod frames;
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
use parking_lot::RwLock;
use tokio::{task::JoinHandle, time::MissedTickBehavior};
use uuid::Uuid;

use crate::{
    routers::{http::vllm_pd_router::VllmPDRouter, RouterTrait},
    service_discovery::ServiceDiscoveryConfig,
};
use collect::WorkerCollector;
use contract::{
    Clock, Decision, EngineTelemetry, IngressWindow, ObserveOnly, Proposal, RoleProposal,
    ScalingConfig, ScalingStrategy, ScopePolicy, Snapshot, SnapshotKey,
};
use ingress::Ingress;
use membership::{reconcile, Membership, PdView, PodInventory};

pub struct Evaluation {
    pub snapshot: Snapshot,
    pub decision: Decision,
}

impl Evaluation {
    fn observe(snapshot: Snapshot, policy: &ScopePolicy) -> Self {
        let decision = match ObserveOnly.propose(&snapshot, policy) {
            Proposal::Independent(roles)
                if roles.prefill == RoleProposal::Hold && roles.decode == RoleProposal::Hold =>
            {
                Decision::Hold
            }
            _ => Decision::Blocked("observe_only".into()),
        };
        Self { snapshot, decision }
    }
}

struct Scope {
    policy: ScopePolicy,
    ingress: Arc<Ingress>,
    latest: RwLock<Arc<Evaluation>>,
}

impl Scope {
    fn new(policy: ScopePolicy, epoch: Uuid, clock: Arc<dyn Clock>) -> Self {
        let now = clock.now_ms();
        let snapshot = Snapshot {
            key: SnapshotKey {
                scope: policy.id.clone(),
                router_epoch: epoch,
                sequence: 0,
            },
            start_ms: now,
            end_ms: now,
            ingress: IngressWindow::empty(policy.slo),
            units: Vec::new(),
            reservations: Vec::new(),
            allowed_pairs: None,
            pod_source: Default::default(),
            membership_observed_at_ms: None,
        };
        let latest = RwLock::new(Arc::new(Evaluation::observe(snapshot, &policy)));
        Self {
            ingress: Ingress::new(clock, policy.slo),
            policy,
            latest,
        }
    }

    fn publish(
        &self,
        mut membership: Membership,
        stamp: Option<u64>,
        measurements: &mut impl Iterator<Item = EngineTelemetry>,
    ) {
        for (unit_index, engine_index, _) in &membership.targets {
            let unit = &mut membership.units[*unit_index];
            let mut telemetry = measurements.next().expect("one measurement per target");
            if let Some(profile) = &self.policy.capacity_profile {
                telemetry.apply_profile(profile.limits.get(unit.role));
            }
            unit.engines[*engine_index].telemetry = telemetry;
        }
        let (end_ms, mut ingress) = self.ingress.cut();
        ingress.stage_reservations_now = membership.reservation_counts();
        let previous = self.latest.read().clone();
        let mut key = previous.snapshot.key.clone();
        key.sequence += 1;
        let snapshot = Snapshot {
            key,
            start_ms: previous.snapshot.end_ms,
            end_ms,
            ingress,
            units: membership.units,
            reservations: membership.reservations,
            allowed_pairs: membership.allowed_pairs,
            pod_source: membership.pod_source,
            membership_observed_at_ms: stamp,
        };
        *self.latest.write() = Arc::new(Evaluation::observe(snapshot, &self.policy));
    }
}

/// Task ownership follows the mounted app. Collection futures and Pod watches
/// are cancelled together when the last application owner is dropped.
pub struct ScalingRuntime {
    scopes: Arc<BTreeMap<String, Scope>>,
    tasks: Vec<JoinHandle<()>>,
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
        config.validate()?;
        if !config.enabled {
            return Ok(None);
        }
        if !router.as_any().is::<VllmPDRouter>() {
            return Err("enabled scaling requires a concrete vLLM P/D router".into());
        }
        let epoch = Uuid::new_v4();
        let scopes = Arc::new(
            config
                .scopes
                .into_iter()
                .map(|policy| (policy.id.clone(), Scope::new(policy, epoch, clock.clone())))
                .collect::<BTreeMap<_, _>>(),
        );
        let pods = PodInventory::default();
        let mut tasks = Vec::new();
        let watch = config.pod_watch.map(Into::into).or(discovery);
        if let Some(config) = watch.filter(|d| d.enabled && d.pd_mode) {
            let inventory = pods.clone();
            let clock = clock.clone();
            tasks.push(tokio::spawn(
                async move { inventory.watch(config, clock).await },
            ));
        }
        let observed = scopes.clone();
        tasks.push(tokio::spawn(async move {
            let pd = router
                .as_any()
                .downcast_ref::<VllmPDRouter>()
                .expect("validated router");
            let mut collector = WorkerCollector::new(client, api_key, clock.clone());
            let mut ticks = tokio::time::interval(Duration::from_millis(config.interval_ms));
            ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                ticks.tick().await;
                collect_tick(
                    &observed,
                    pd,
                    &pods,
                    clock.as_ref(),
                    &mut collector,
                    &config.metrics_bases,
                )
                .await;
            }
        }));
        Ok(Some(Arc::new(Self { scopes, tasks })))
    }

    pub fn evaluation(&self, scope: &str) -> Option<Arc<Evaluation>> {
        Some(self.scopes.get(scope)?.latest.read().clone())
    }
}

async fn collect_tick(
    scopes: &BTreeMap<String, Scope>,
    pd: &VllmPDRouter,
    pods: &PodInventory,
    clock: &dyn Clock,
    collector: &mut WorkerCollector,
    metrics_bases: &BTreeMap<String, String>,
) {
    let mut plans = Vec::with_capacity(scopes.len());
    let mut targets = Vec::new();
    for scope in scopes.values() {
        let binding = &scope.policy.binding;
        let (view, stamp) = match pd.scaling_view(&binding.model) {
            Ok(view) => (view, Some(clock.now_ms())),
            Err(error) => {
                tracing::warn!(%error, scope=%scope.policy.id, "Scaling membership unavailable");
                (PdView::default(), None)
            }
        };
        let membership = reconcile(view, pods, &binding.model, &binding.dp_size);
        targets.extend(
            membership
                .targets
                .iter()
                .map(|(_, _, target)| target.clone()),
        );
        plans.push((scope, membership, stamp));
    }
    let batch = collector.collect(&targets, metrics_bases, None).await;
    let mut measurements = batch.into_iter();
    for (scope, membership, stamp) in plans {
        scope.publish(membership, stamp, &mut measurements);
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
