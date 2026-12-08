//! The observation and recommendation wire contract. Times are monotonic
//! milliseconds relative to a router epoch. An absent measurement is unknown.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    num::NonZeroU32,
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

mod engine;
mod topology;
use super::membership::{PodSource, ReservationEntry};
use crate::routers::http::pd_types::PdEndpoint;
pub use engine::*;
pub use topology::Topology;

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StrategySpec {
    #[default]
    ObserveOnly,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublicationMode {
    #[default]
    Shadow,
    Pull,
    Operator,
}

fn default_dp_size() -> ByRole<NonZeroU32> {
    ByRole {
        prefill: NonZeroU32::MIN,
        decode: NonZeroU32::MIN,
    }
}

const GENERATION_ROUTES: [&str; 5] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/generate",
    "/inference/v1/generate",
];
fn generation_routes() -> Vec<String> {
    GENERATION_ROUTES.map(str::to_owned).to_vec()
}

/// Trusted deployment binding. Ingress is identifiable *before* admission
/// from the listener's configured generation routes and optional HTTP authority.
/// Overlapping bindings are rejected instead of counting a request twice.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopeBinding {
    pub model: String,
    #[serde(default)]
    pub authority: Option<String>,
    #[serde(default = "generation_routes")]
    pub routes: Vec<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuBudgetBounds {
    pub gpus_per_unit: ByRole<NonZeroU32>,
    pub min_total_gpus: u64,
    pub max_total_gpus: u64,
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
    pub gpu_budget: Option<GpuBudgetBounds>,
    pub settle_ms: u64,
    pub intent_ttl_ms: u64,
    pub timing: ByRole<RoleTiming>,
    pub error_backoff_ms: u64,
    /// Operator assertion that the actuator coordinates removal of live units.
    pub drain_supported: bool,
    pub topology: Topology,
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
            gpu_budget: None,
            settle_ms: 60_000,
            intent_ttl_ms: 30_000,
            timing: ByRole::default(),
            error_backoff_ms: 30_000,
            drain_supported: false,
            topology: Topology::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapacityProfile {
    pub revision: String,
    pub model: String,
    pub limits: ByRole<EngineLimits>,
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
    #[serde(default)]
    pub capacity_profile: Option<CapacityProfile>,
}

impl ScopePolicy {
    pub fn validate(&self) -> Result<(), String> {
        let binding = &self.binding;
        if self.id.is_empty()
            || self.id.len() > 128
            || !self
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            return Err("invalid scaling scope id".into());
        }
        if binding.model.trim().is_empty()
            || binding.routes.is_empty()
            || binding
                .routes
                .iter()
                .any(|r| !GENERATION_ROUTES.contains(&r.as_str()))
            || binding.routes.iter().collect::<BTreeSet<_>>().len() != binding.routes.len()
            || binding.authority.as_deref().is_some_and(|host| {
                host.parse::<http::uri::Authority>().is_err() || host.contains('@')
            })
        {
            return Err(format!("invalid ingress binding for {}", self.id));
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
        if let Some(gpu) = &b.gpu_budget {
            let total = |units: ByRole<u32>| {
                u128::from(units.prefill) * u128::from(gpu.gpus_per_unit.prefill.get())
                    + u128::from(units.decode) * u128::from(gpu.gpus_per_unit.decode.get())
            };
            if gpu.min_total_gpus > gpu.max_total_gpus
                || total(b.min_units) > u128::from(gpu.max_total_gpus)
                || total(b.max_units) < u128::from(gpu.min_total_gpus)
            {
                return Err(format!("infeasible GPU budget for {}", self.id));
            }
        }
        if self.capacity_profile.as_ref().is_some_and(|profile| {
            profile.revision.trim().is_empty() || profile.model != binding.model
        }) {
            return Err(format!(
                "capacity profile must match scope model for {}",
                self.id
            ));
        }
        b.topology.validate(b)?;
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

fn feedback_max_skew_ms() -> u64 {
    30_000
}

/// Only the digest is retained. The credential is omitted from serialized config.
#[derive(Clone)]
pub struct OperatorToken([u8; 32]);

impl std::fmt::Debug for OperatorToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OperatorToken([redacted])")
    }
}

impl std::str::FromStr for OperatorToken {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        use sha2::{Digest, Sha256};
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("operator_bearer_token must be a nonempty bearer credential");
        }
        Ok(Self(Sha256::digest(value.as_bytes()).into()))
    }
}

impl<'de> Deserialize<'de> for OperatorToken {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl OperatorToken {
    pub(crate) fn matches(&self, candidate: &str) -> bool {
        use sha2::{Digest, Sha256};
        self.0 == <[u8; 32]>::from(Sha256::digest(candidate.as_bytes()))
    }
}

/// Explicit selectors also permit observing Pods when routing uses static
/// registration or ZMQ discovery. The scaling watcher never registers workers.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PodWatchConfig {
    pub namespace: Option<String>,
    pub port: Option<std::num::NonZeroU16>,
    pub prefill_selector: HashMap<String, String>,
    pub decode_selector: HashMap<String, String>,
}

impl From<PodWatchConfig> for crate::service_discovery::ServiceDiscoveryConfig {
    fn from(config: PodWatchConfig) -> Self {
        let defaults = Self::default();
        Self {
            enabled: true,
            pd_mode: true,
            namespace: config.namespace,
            port: config.port.map_or(defaults.port, |port| port.get()),
            prefill_selector: config.prefill_selector,
            decode_selector: config.decode_selector,
            ..defaults
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalingConfig {
    #[serde(default = "enabled")]
    pub enabled: bool,
    #[serde(default = "schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub publication_mode: PublicationMode,
    /// When present, only this credential may write operator feedback.
    #[serde(default, skip_serializing)]
    pub operator_bearer_token: Option<OperatorToken>,
    #[serde(default = "feedback_max_skew_ms")]
    pub feedback_max_skew_ms: u64,
    #[serde(default = "collection_interval")]
    pub interval_ms: u64,
    /// Keys are worker base URLs (without a DP suffix). gRPC workers must
    /// explicitly name their HTTP metrics origin.
    #[serde(default)]
    pub metrics_bases: BTreeMap<String, String>,
    #[serde(default)]
    pub pod_watch: Option<PodWatchConfig>,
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
        if self.pod_watch.as_ref().is_some_and(|watch| {
            (watch.prefill_selector.is_empty() && watch.decode_selector.is_empty())
                || watch
                    .namespace
                    .as_deref()
                    .is_some_and(|ns| ns.trim().is_empty())
                || watch
                    .prefill_selector
                    .keys()
                    .chain(watch.decode_selector.keys())
                    .any(|key| key.trim().is_empty())
        }) {
            return Err("pod_watch requires a role selector and valid selector keys".into());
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
        for (i, scope) in self.scopes.iter().enumerate() {
            scope.validate()?;
            for other in &self.scopes[..i] {
                let same_authority = match (&scope.binding.authority, &other.binding.authority) {
                    (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                    _ => true,
                };
                if scope.id == other.id
                    || (same_authority
                        && scope
                            .binding
                            .routes
                            .iter()
                            .any(|r| other.binding.routes.contains(r)))
                {
                    return Err(format!(
                        "duplicate id or overlapping ingress bindings: {}, {}",
                        scope.id, other.id
                    ));
                }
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
    pub fn total(&self) -> u64 {
        self.met
            + self.violated
            + self.unobservable
            + self.capacity_prefill
            + self.capacity_decode
            + self.capacity_unattributed
            + self.timeout
            + self.cancelled
            + self.other_failure
            + self.indeterminate
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PrefillOfferWindow {
    pub exact_requests: u64,
    pub exact_prompt_tokens: u64,
    pub byte_proxy_requests: u64,
    pub prompt_utf8_bytes: u64,
    pub unknown_requests: u64,
}

impl PrefillOfferWindow {
    pub fn requests(&self) -> u64 {
        self.exact_requests + self.byte_proxy_requests + self.unknown_requests
    }
}

/// Disjoint right-closed bins. The final count has no upper bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HistogramBins {
    pub upper_bounds_ms: Vec<u64>,
    pub counts: Vec<u64>,
    pub slo_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Quantile {
    pub lower_ms: u64,
    pub upper_ms: Option<u64>,
    pub estimate_ms: Option<f64>,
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
    pub fn quantile(&self, q: f64) -> Option<Quantile> {
        let count = self.sample_count();
        if count == 0 || !(0.0 < q && q <= 1.0) {
            return None;
        }
        let rank = (q * count as f64).ceil() as u64;
        let mut prior = 0;
        for (i, &n) in self.counts.iter().enumerate() {
            if prior + n >= rank {
                let lower = i.checked_sub(1).map_or(0, |j| self.upper_bounds_ms[j]);
                let upper = self.upper_bounds_ms.get(i).copied();
                return Some(Quantile {
                    lower_ms: lower,
                    upper_ms: upper,
                    estimate_ms: upper.map(|u| {
                        lower as f64 + (u - lower) as f64 * (rank - prior) as f64 / n as f64
                    }),
                });
            }
            prior += n;
        }
        None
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
    /// Receipt from the Router ingress window cut. Empty observed windows
    /// can prove idle; a missing heartbeat cannot.
    pub ingress_observed_at_ms: Option<u64>,
    pub units: Vec<UnitWindow>,
    pub membership_observed_at_ms: Option<u64>,
    pub pod_source: PodSource,
    pub reservations: Vec<ReservationEntry>,
    pub allowed_pairs: Option<Vec<(PdEndpoint, PdEndpoint)>>,
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Coverage {
    pub numerator: u64,
    pub denominator: u64,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct RoleSummary {
    pub complete_units: u64,
    pub partial_units: u64,
    pub routable: Coverage,
    pub fresh_metrics: Coverage,
    pub fresh_capabilities: Coverage,
    pub oldest_metrics_age_ms: Option<u64>,
    pub oldest_capabilities_age_ms: Option<u64>,
    /// Each rate is the sum over the slots with a fresh, aligned counter
    /// interval. Missing deltas do not contribute zero throughput.
    pub prompt_rate_coverage: Coverage,
    pub generation_rate_coverage: Coverage,
    pub prompt_tokens_per_second: Option<f64>,
    pub generation_tokens_per_second: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct ScopeSummary<'a> {
    pub start_ms: u64,
    pub end_ms: u64,
    pub live_end: u64,
    pub ingress: &'a IngressWindow,
    pub ingress_age_ms: Option<u64>,
    pub units: ByRole<RoleSummary>,
    pub membership_age_ms: Option<u64>,
    pub pod_age_ms: Option<u64>,
    pub observed_goodput_per_second: Option<f64>,
    pub arrivals_per_second: Option<f64>,
    pub first_output_quantile: Option<Quantile>,
    pub output_gap_quantile: Option<Quantile>,
}

impl Snapshot {
    pub fn summary(&self, policy: &ObservationPolicy) -> ScopeSummary<'_> {
        let mut units = ByRole::<RoleSummary>::default();
        for unit in &self.units {
            let summary = units.get_mut(unit.role);
            if !unit.engines.is_empty()
                && unit.engines.iter().all(|e| {
                    e.lifecycle == Lifecycle::Routable
                        && e.telemetry.model_eligible != Some(false)
                        && self
                            .age(e.telemetry.observed_at_ms)
                            .is_some_and(|age| age <= policy.max_source_age_ms)
                })
            {
                summary.complete_units += 1;
            } else {
                summary.partial_units += 1;
            }
            for engine in &unit.engines {
                summary.routable.denominator += 1;
                summary.routable.numerator += u64::from(
                    engine.lifecycle == Lifecycle::Routable
                        && engine.telemetry.model_eligible != Some(false),
                );
                let t = &engine.telemetry;
                let fresh = |stamp| {
                    self.age(stamp)
                        .is_some_and(|age| age <= policy.max_source_age_ms)
                };
                summary.fresh_metrics.denominator += 1;
                summary.prompt_rate_coverage.denominator += 1;
                summary.generation_rate_coverage.denominator += 1;
                summary.fresh_metrics.numerator += u64::from(fresh(t.observed_at_ms));
                summary.fresh_capabilities.denominator += 1;
                summary.fresh_capabilities.numerator +=
                    u64::from(fresh(t.capabilities_observed_at_ms()));
                summary.oldest_metrics_age_ms = summary
                    .oldest_metrics_age_ms
                    .max(self.age(t.observed_at_ms));
                summary.oldest_capabilities_age_ms = summary
                    .oldest_capabilities_age_ms
                    .max(self.age(t.capabilities_observed_at_ms()));
                if let (Some(d), Some(elapsed)) = (
                    &t.token_deltas,
                    t.observed_at_ms
                        .zip(t.interval_start_ms)
                        .and_then(|(end, start)| end.checked_sub(start)),
                ) {
                    if elapsed > 0 && fresh(t.observed_at_ms) {
                        for (rate, coverage, delta) in [
                            (
                                &mut summary.prompt_tokens_per_second,
                                &mut summary.prompt_rate_coverage,
                                d.prompt_total_delta,
                            ),
                            (
                                &mut summary.generation_tokens_per_second,
                                &mut summary.generation_rate_coverage,
                                d.generation_delta,
                            ),
                        ] {
                            if let Some(n) = delta {
                                coverage.numerator += 1;
                                *rate.get_or_insert(0.0) += n as f64 * 1000.0 / elapsed as f64;
                            }
                        }
                    }
                }
            }
        }
        let elapsed = self.end_ms - self.start_ms;
        let rate = |count: u64| (elapsed > 0).then(|| count as f64 * 1000.0 / elapsed as f64);
        ScopeSummary {
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            ingress: &self.ingress,
            ingress_age_ms: self.age(self.ingress_observed_at_ms),
            live_end: self.ingress.live_end(),
            units,
            membership_age_ms: self.age(self.membership_observed_at_ms),
            pod_age_ms: self.age(self.pod_source.observed_at_ms),
            observed_goodput_per_second: rate(self.ingress.outcomes.met),
            arrivals_per_second: rate(self.ingress.arrivals),
            first_output_quantile: self.ingress.first_output.quantile(policy.quantile),
            output_gap_quantile: self.ingress.output_gap.quantile(policy.quantile),
        }
    }
    fn age(&self, stamp: Option<u64>) -> Option<u64> {
        self.end_ms.checked_sub(stamp?)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RoleProposal {
    Hold,
    Insufficient,
    Delta(i32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Proposal {
    Independent(ByRole<RoleProposal>),
    JointExact(ByRole<u32>),
}

pub trait ScalingStrategy: Send + Sync {
    fn propose(&self, snapshot: &Snapshot, policy: &ScopePolicy) -> Proposal;
}

pub struct ObserveOnly;
impl ScalingStrategy for ObserveOnly {
    fn propose(&self, _: &Snapshot, _: &ScopePolicy) -> Proposal {
        Proposal::Independent(ByRole {
            prefill: RoleProposal::Hold,
            decode: RoleProposal::Hold,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Intent {
    pub intent_id: uuid::Uuid,
    /// Monotonic per scope and epoch. Renewals retain this sequence.
    pub sequence: u64,
    /// Latest snapshot that warranted this lease.
    pub basis: SnapshotKey,
    pub base_units: ByRole<u32>,
    pub target_units: ByRole<u32>,
    pub issued_at_ms: u64,
    pub valid_until_ms: u64,
}

impl Intent {
    pub fn is_valid_at(&self, now_ms: u64) -> bool {
        self.issued_at_ms <= now_ms && now_ms < self.valid_until_ms
    }
}

/// A read-only desired count, independent of how many units are routable.
/// A missing role carries no update. Each known count retains its own receipt time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlatformObservation {
    pub desired_units: ByRole<Option<u32>>,
    pub observed_at_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActuatorStatus {
    Accepted,
    Applied,
    Failed,
    Conflict,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActuatorFeedback {
    pub router_epoch: uuid::Uuid,
    pub intent_id: uuid::Uuid,
    pub sequence: u64,
    pub observed_at_ms: u64,
    pub status: ActuatorStatus,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ControlInput {
    pub platform: Option<PlatformObservation>,
    pub feedback: Option<ActuatorFeedback>,
}

/// Physical readiness and inventory are independent of scrape coverage. The
/// effective pair also accounts for the platform and outstanding intent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct RolloutStatus {
    pub ready_units: ByRole<u32>,
    pub observed_units: ByRole<u32>,
    pub desired_units: ByRole<Option<u32>>,
    pub effective_units: ByRole<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "reason", content = "role", rename_all = "snake_case")]
pub enum BlockReason {
    InvalidSnapshot,
    AwaitingObservation,
    StaleMembership,
    StaleIngress,
    StalePlatform(Role),
    PartialUnit(Role),
    RolloutInFlight(Role),
    InsufficientEvidence(Role),
    InsufficientDemand(Role),
    InsufficientHeadroom(Role),
    IncompleteTelemetry(Role),
    IdleUnconfirmed,
    DrainUnsupported(Role),
    Stabilizing(Role),
    Cooldown(Role),
    ActuatorBackoff,
    ActiveIntent,
    UnitBounds,
    StepLimit,
    GpuBudget,
    Topology,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum Decision {
    Hold,
    Blocked(BlockReason),
    Recommend(Intent),
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
