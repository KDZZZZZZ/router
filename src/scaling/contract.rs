//! The observation and recommendation wire contract. Times are monotonic
//! milliseconds relative to a router epoch. An absent measurement is unknown.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

mod engine;
use super::membership::{PodSource, ReservationEntry};
pub use engine::*;

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;

    /// Convert the discovery owner's receipt instant to this clock's epoch.
    fn monotonic_ms_at(&self, _receipt: Instant) -> Option<u64> {
        None
    }

    /// Map this router epoch's monotonic time to Unix milliseconds. A clock
    /// without a wall-time anchor can observe and replay, but cannot publish
    /// an external actuation deadline.
    fn unix_timestamp_ms(&self, _monotonic_ms: u64) -> Option<u64> {
        None
    }
}

pub struct SystemClock {
    boot: Instant,
    unix_boot_ms: Option<u64>,
}

impl Default for SystemClock {
    fn default() -> Self {
        Self {
            boot: Instant::now(),
            unix_boot_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|elapsed| u64::try_from(elapsed.as_millis()).ok()),
        }
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        self.boot.elapsed().as_millis() as u64
    }

    fn monotonic_ms_at(&self, receipt: Instant) -> Option<u64> {
        u64::try_from(receipt.checked_duration_since(self.boot)?.as_millis()).ok()
    }

    fn unix_timestamp_ms(&self, monotonic_ms: u64) -> Option<u64> {
        self.unix_boot_ms?.checked_add(monotonic_ms)
    }
}

#[derive(Default)]
pub struct FakeClock(AtomicU64);

impl FakeClock {
    pub fn advance(&self, millis: u64) {
        self.0.fetch_add(millis, Ordering::SeqCst);
    }
}

impl Clock for FakeClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }

    fn unix_timestamp_ms(&self, monotonic_ms: u64) -> Option<u64> {
        1_700_000_000_000_u64.checked_add(monotonic_ms)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Prefill,
    Decode,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByRole<T> {
    pub prefill: T,
    pub decode: T,
}

impl<T> ByRole<T> {
    pub(crate) fn from_fn(mut value: impl FnMut(Role) -> T) -> Self {
        Self {
            prefill: value(Role::Prefill),
            decode: value(Role::Decode),
        }
    }
    pub fn get(&self, role: Role) -> &T {
        match role {
            Role::Prefill => &self.prefill,
            Role::Decode => &self.decode,
        }
    }
    pub fn get_mut(&mut self, role: Role) -> &mut T {
        match role {
            Role::Prefill => &mut self.prefill,
            Role::Decode => &mut self.decode,
        }
    }
}

/// Capacities of one homogeneous deployment replica, measured at its SLO.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapacityProfile {
    pub prefill_tps_capacity: f64,
    pub decode_tps_capacity: f64,
    pub decode_conc_capacity: f64,
    pub target_kv_util: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactiveConfig {
    pub capacity: CapacityProfile,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StrategySpec {
    #[default]
    ObserveOnly,
    Reactive(ReactiveConfig),
}

fn default_dp_size() -> ByRole<NonZeroU32> {
    ByRole {
        prefill: NonZeroU32::MIN,
        decode: NonZeroU32::MIN,
    }
}

pub(crate) const GENERATION_ROUTES: [&str; 5] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/generate",
    "/inference/v1/generate",
];
/// The canonical served model identifies one physical worker pool.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopeBinding {
    pub model: String,
    #[serde(default = "default_dp_size")]
    pub dp_size: ByRole<NonZeroU32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SloSpec {
    pub ttft_ms: u64,
    pub itl_ms: u64,
}

impl Default for SloSpec {
    fn default() -> Self {
        Self {
            ttft_ms: 1000,
            itl_ms: 100,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObservationPolicy {
    pub max_source_age_ms: u64,
    pub min_coverage: f64,
    pub quantile: f64,
    pub min_samples: u64,
}

impl Default for ObservationPolicy {
    fn default() -> Self {
        Self {
            max_source_age_ms: 30_000,
            min_coverage: 1.0,
            quantile: 0.95,
            min_samples: 1,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DirectionTiming {
    /// Defaults to zero for growth and the scope's settle_ms for removal.
    pub stabilization_ms: Option<u64>,
    /// Minimum interval since the last change of this role.
    pub cooldown_ms: u64,
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoleTiming {
    pub up: DirectionTiming,
    pub down: DirectionTiming,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControllerBounds {
    pub min_units: ByRole<u32>,
    pub max_units: ByRole<u32>,
    #[serde(alias = "max_up_step")]
    pub max_step_up: u32,
    #[serde(alias = "max_down_step")]
    pub max_step_down: u32,
    pub settle_ms: u64,
    pub intent_ttl_ms: u64,
    pub timing: ByRole<RoleTiming>,
    /// Operator assertion that the actuator coordinates removal of live units.
    pub drain_supported: bool,
}

impl Default for ControllerBounds {
    fn default() -> Self {
        Self {
            min_units: ByRole {
                prefill: 1,
                decode: 1,
            },
            max_units: ByRole {
                prefill: u32::MAX,
                decode: u32::MAX,
            },
            max_step_up: 1,
            max_step_down: 1,
            settle_ms: 60_000,
            intent_ttl_ms: 30_000,
            timing: ByRole::default(),
            drain_supported: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopePolicy {
    pub id: String,
    pub binding: ScopeBinding,
    #[serde(default)]
    pub slo: SloSpec,
    #[serde(default)]
    pub observations: ObservationPolicy,
    #[serde(default)]
    pub bounds: ControllerBounds,
    #[serde(default)]
    pub strategy: StrategySpec,
}

impl ScopePolicy {
    pub fn validate(&self) -> Result<(), String> {
        let binding = &self.binding;
        if self.id.is_empty()
            || matches!(self.id.as_str(), "." | "..")
            || self.id.len() > 128
            || !self
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            return Err("invalid scaling scope id".into());
        }
        if binding.model.is_empty() || binding.model.trim() != binding.model {
            return Err(format!("invalid canonical model for {}", self.id));
        }
        let obs = &self.observations;
        if self.slo.ttft_ms == 0
            || self.slo.itl_ms == 0
            || obs.max_source_age_ms == 0
            || obs.min_samples == 0
            || !(0.0 < obs.quantile
                && obs.quantile <= 1.0
                && 0.0 < obs.min_coverage
                && obs.min_coverage <= 1.0)
        {
            return Err(format!("invalid SLO or observation policy for {}", self.id));
        }
        let b = &self.bounds;
        for role in [Role::Prefill, Role::Decode] {
            if binding.dp_size.get(role).get() as usize > super::membership::MAX_DP_SIZE
                || *b.min_units.get(role) == 0
                || b.min_units.get(role) > b.max_units.get(role)
            {
                return Err(format!(
                    "invalid {role:?} unit bounds or DP width for {}",
                    self.id
                ));
            }
        }
        if b.max_step_up == 0 || b.max_step_down == 0 || b.intent_ttl_ms == 0 {
            return Err(format!(
                "invalid step limits or intent lifetime for {}",
                self.id
            ));
        }
        if let StrategySpec::Reactive(config) = self.strategy {
            let cap = config.capacity;
            if ![
                cap.prefill_tps_capacity,
                cap.decode_tps_capacity,
                cap.decode_conc_capacity,
                cap.target_kv_util,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
                || cap.target_kv_util > 1.0
            {
                return Err(format!("invalid calibrated capacity for {}", self.id));
            }
        }
        Ok(())
    }
}

fn enabled() -> bool {
    true
}
fn schema_version() -> String {
    "v1".to_owned()
}
fn collection_interval() -> u64 {
    5_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalingConfig {
    #[serde(default = "enabled")]
    pub enabled: bool,
    #[serde(default = "schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub actuation_enabled: bool,
    #[serde(default = "collection_interval")]
    pub interval_ms: u64,
    /// Keys are worker base URLs (without a DP suffix). gRPC workers must
    /// explicitly name their HTTP metrics origin.
    #[serde(default)]
    pub metrics_bases: BTreeMap<String, String>,
    #[serde(default)]
    pub scopes: Vec<ScopePolicy>,
}

impl ScalingConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.schema_version != "v1" || self.interval_ms == 0 || self.scopes.is_empty() {
            return Err(
                "scaling needs schema v1, a positive collection interval and at least one scope"
                    .into(),
            );
        }
        for (worker, metrics) in &self.metrics_bases {
            for (value, schemes) in [
                (worker, &["grpc", "http", "https"][..]),
                (metrics, &["http", "https"][..]),
            ] {
                if !url::Url::parse(value).is_ok_and(|u| {
                    schemes.contains(&u.scheme())
                        && u.host().is_some()
                        && u.username().is_empty()
                        && u.password().is_none()
                        && u.query().is_none()
                        && u.fragment().is_none()
                }) {
                    return Err("invalid worker or HTTP metrics base URL".into());
                }
            }
        }
        let mut ids = BTreeSet::new();
        let mut models = BTreeSet::new();
        for scope in &self.scopes {
            scope.validate()?;
            if !ids.insert(&scope.id) || !models.insert(&scope.binding.model) {
                return Err(format!(
                    "duplicate scope id or physical model pool: {}",
                    scope.id
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SloVerdict {
    Met,
    Violated,
    Unobservable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Attribution {
    Prefill,
    Decode,
    Unattributed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Ok(SloVerdict),
    CapacityRejected(Attribution),
    Timeout,
    Cancelled,
    OtherFailure,
    /// A stream was opaque or lacked enough terminal evidence to prove completion.
    Indeterminate,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct Outcomes {
    pub met: u64,
    pub violated: u64,
    pub unobservable: u64,
    pub capacity_prefill: u64,
    pub capacity_decode: u64,
    pub capacity_unattributed: u64,
    pub timeout: u64,
    pub cancelled: u64,
    pub other_failure: u64,
    pub indeterminate: u64,
}

impl Outcomes {
    fn leaf(&mut self, outcome: Outcome) -> &mut u64 {
        match outcome {
            Outcome::Ok(SloVerdict::Met) => &mut self.met,
            Outcome::Ok(SloVerdict::Violated) => &mut self.violated,
            Outcome::Ok(SloVerdict::Unobservable) => &mut self.unobservable,
            Outcome::CapacityRejected(Attribution::Prefill) => &mut self.capacity_prefill,
            Outcome::CapacityRejected(Attribution::Decode) => &mut self.capacity_decode,
            Outcome::CapacityRejected(Attribution::Unattributed) => &mut self.capacity_unattributed,
            Outcome::Timeout => &mut self.timeout,
            Outcome::Cancelled => &mut self.cancelled,
            Outcome::OtherFailure => &mut self.other_failure,
            Outcome::Indeterminate => &mut self.indeterminate,
        }
    }
    pub(crate) fn record(&mut self, outcome: Outcome) {
        *self.leaf(outcome) += 1;
    }
    pub fn count(&self, outcome: Outcome) -> u64 {
        *self.clone().leaf(outcome)
    }
    pub(crate) fn series(&self) -> [(&'static str, u64); 10] {
        [
            ("met", self.met),
            ("violated", self.violated),
            ("unobservable", self.unobservable),
            ("capacity_prefill", self.capacity_prefill),
            ("capacity_decode", self.capacity_decode),
            ("capacity_unattributed", self.capacity_unattributed),
            ("timeout", self.timeout),
            ("cancelled", self.cancelled),
            ("other_failure", self.other_failure),
            ("indeterminate", self.indeterminate),
        ]
    }

    pub fn total(&self) -> u64 {
        self.series().iter().map(|(_, count)| count).sum()
    }

    pub(crate) fn attainment(&self) -> Option<f64> {
        let judged = self.met + self.violated;
        (judged > 0).then(|| self.met as f64 / judged as f64)
    }

    pub(crate) fn goodput_rps(&self, elapsed_ms: u64) -> Option<f64> {
        (elapsed_ms > 0).then(|| self.met as f64 * 1000.0 / elapsed_ms as f64)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PrefillOfferWindow {
    pub exact_requests: u64,
    pub exact_prompt_tokens: u64,
    pub pure_text_requests: u64,
    pub non_text_carry: bool,
    pub unknown_requests: u64,
}

impl PrefillOfferWindow {
    pub fn requests(&self) -> u64 {
        self.exact_requests + self.pure_text_requests + self.unknown_requests
    }
}

/// Disjoint right-closed bins. The final count has no upper bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HistogramBins {
    pub upper_bounds_ms: Vec<u64>,
    pub counts: Vec<u64>,
    pub slo_ms: u64,
}

impl HistogramBins {
    pub fn new(slo_ms: u64) -> Self {
        let mut bounds = vec![
            1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000, slo_ms,
        ];
        bounds.sort_unstable();
        bounds.dedup();
        Self {
            counts: vec![0; bounds.len() + 1],
            upper_bounds_ms: bounds,
            slo_ms,
        }
    }
    pub fn record(&mut self, ms: u64) {
        self.counts[self.upper_bounds_ms.partition_point(|&bound| bound < ms)] += 1;
    }
    pub fn sample_count(&self) -> u64 {
        self.counts.iter().sum()
    }
    pub fn within(&self) -> u64 {
        self.counts[..self.upper_bounds_ms.partition_point(|&b| b <= self.slo_ms)]
            .iter()
            .sum()
    }
    pub fn over(&self) -> u64 {
        self.sample_count() - self.within()
    }
    pub fn quantile_seconds(&self, q: f64, min_samples: u64) -> Option<f64> {
        engine::bucket_quantile(
            self.upper_bounds_ms.iter().map(|&ms| ms as f64 / 1000.0),
            &self.counts,
            q,
            min_samples,
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct IngressWindow {
    pub live_start: u64,
    pub arrivals: u64,
    pub queued_now: u64,
    pub stage_reservations_now: ByRole<u64>,
    pub outcomes: Outcomes,
    pub prefill_offers: PrefillOfferWindow,
    pub first_output: HistogramBins,
    pub output_gap: HistogramBins,
    pub overdue_first_output_now: u64,
    pub overdue_output_gap_now: u64,
}

pub type RouteWindows = BTreeMap<&'static str, IngressWindow>;

impl IngressWindow {
    pub fn empty(slo: SloSpec) -> Self {
        Self {
            live_start: 0,
            arrivals: 0,
            queued_now: 0,
            stage_reservations_now: ByRole::default(),
            outcomes: Outcomes::default(),
            prefill_offers: PrefillOfferWindow::default(),
            first_output: HistogramBins::new(slo.ttft_ms),
            output_gap: HistogramBins::new(slo.itl_ms),
            overdue_first_output_now: 0,
            overdue_output_gap_now: 0,
        }
    }
    pub fn live_end(&self) -> u64 {
        self.live_start + self.arrivals - self.outcomes.total()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lifecycle {
    Pending,
    Starting,
    Routable,
    Draining,
    Unhealthy,
    Missing,
    Unreachable,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineWindow {
    pub rank: usize,
    pub incarnation: String,
    pub lifecycle: Lifecycle,
    #[serde(flatten)]
    pub telemetry: EngineTelemetry,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnitWindow {
    pub id: String,
    pub role: Role,
    pub engines: Vec<EngineWindow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SnapshotKey {
    pub scope: String,
    pub router_epoch: uuid::Uuid,
    pub sequence: u64,
}

#[derive(Debug, Serialize)]
pub struct Snapshot {
    pub key: SnapshotKey,
    pub start_ms: u64,
    pub end_ms: u64,
    pub ingress: IngressWindow,
    pub routes: RouteWindows,
    pub unattributed_capacity_pressure: bool,
    /// All physical workers in the scope have a single verified role and owner.
    pub exclusive: bool,
    /// Receipt from the Router ingress window cut. Empty observed windows
    /// can prove idle; a missing heartbeat cannot.
    pub ingress_observed_at_ms: Option<u64>,
    pub units: Vec<UnitWindow>,
    pub membership_observed_at_ms: Option<u64>,
    pub pod_source: PodSource,
    pub reservations: Vec<ReservationEntry>,
    pub static_pairs_configured: bool,
}

impl Snapshot {
    pub(crate) fn empty(policy: &ScopePolicy, epoch: uuid::Uuid, now: u64) -> Self {
        Self {
            key: SnapshotKey {
                scope: policy.id.clone(),
                router_epoch: epoch,
                sequence: 0,
            },
            start_ms: now,
            end_ms: now,
            ingress: IngressWindow::empty(policy.slo),
            routes: BTreeMap::new(),
            unattributed_capacity_pressure: false,
            exclusive: false,
            ingress_observed_at_ms: None,
            units: vec![],
            reservations: vec![],
            static_pairs_configured: false,
            pod_source: Default::default(),
            membership_observed_at_ms: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockReason {
    InvalidSnapshot,
    StaleMembership,
    StaleIngress,
    PartialUnit,
    InsufficientEvidence,
    InsufficientHeadroom,
    DrainUnsupported,
    Stabilizing,
    Cooldown,
    UnitBounds,
    PairReachabilityUnknown,
    AmbiguousOwnership,
    Expired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    ObserveOnly,
    Hold,
    Demand,
    CapacityPressure,
    TtftBurn,
    Headroom,
    Blocked(BlockReason),
}

/// Absolute physical units. A missing target withdraws the role's recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RoleRecommendation {
    pub target_units: Option<u32>,
    pub reason: Reason,
}

impl RoleRecommendation {
    pub fn hold(reason: Reason) -> Self {
        Self {
            target_units: None,
            reason,
        }
    }
}

pub trait ScalingStrategy: Send + Sync {
    /// Each strategy establishes workload headroom for its scale-in proposals.
    fn propose(&self, snapshot: &Snapshot, policy: &ScopePolicy) -> ByRole<RoleRecommendation>;
}

pub struct ObserveOnly;
impl ScalingStrategy for ObserveOnly {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> ByRole<RoleRecommendation> {
        let hold = RoleRecommendation::hold(Reason::ObserveOnly);
        ByRole {
            prefill: hold,
            decode: hold,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RoleDecision {
    #[serde(flatten)]
    pub recommendation: RoleRecommendation,
    pub base_routable: Option<u32>,
    pub valid_until_ms: Option<u64>,
}

impl RoleDecision {
    pub(crate) fn blocked(reason: BlockReason) -> Self {
        Self::hold(Reason::Blocked(reason))
    }
    pub(crate) fn hold(reason: Reason) -> Self {
        Self {
            recommendation: RoleRecommendation::hold(reason),
            base_routable: None,
            valid_until_ms: None,
        }
    }

    pub fn at(self, now_ms: u64) -> Self {
        if self.valid_until_ms.is_some_and(|until| now_ms >= until) {
            Self::hold(Reason::Blocked(BlockReason::Expired))
        } else {
            self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReplicaChange {
    pub previous_inventory_units: u32,
    pub previous_routable_units: u32,
    pub observed_at_ms: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct UnitObservation {
    pub inventory_units: u32,
    pub routable_units: u32,
    pub observed_at_ms: Option<u64>,
    pub last_change: Option<ReplicaChange>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Evaluation {
    pub recommendation: ByRole<RoleDecision>,
    pub observed: ByRole<UnitObservation>,
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
