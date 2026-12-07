use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitSource {
    CacheConfig,
    GrpcControl,
    ServerInfo,
    #[default]
    Profile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limit {
    pub value: NonZeroU64,
    #[serde(default)]
    pub source: LimitSource,
    /// Monotonic worker receipt time. A configured profile has no worker receipt.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub observed_at_ms: Option<u64>,
}

impl Limit {
    pub(in crate::scaling) fn new(value: u64, source: LimitSource) -> Option<Self> {
        Some(Self {
            value: NonZeroU64::new(value)?,
            source,
            observed_at_ms: None,
        })
    }

    pub(in crate::scaling) fn received(mut self, ms: u64) -> Self {
        self.observed_at_ms = Some(ms);
        self
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineLimits {
    pub max_kv_tokens: Option<Limit>,
    pub max_num_batched_tokens: Option<Limit>,
}

/// Counts between two valid receipts from the same engine incarnation.
/// Absent series stay unknown even when other counters were measured.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TokenDeltas {
    pub prompt_total_delta: Option<u64>,
    pub prompt_cached_delta: Option<u64>,
    pub prompt_external_kv_delta: Option<u64>,
    pub generation_delta: Option<u64>,
    pub finished_requests_delta: Option<u64>,
}

impl TokenDeltas {
    pub fn local_compute(&self) -> Option<u64> {
        self.prompt_total_delta?
            .checked_sub(self.prompt_cached_delta?)
    }

    pub fn local_cache_hit(&self) -> Option<u64> {
        self.prompt_cached_delta?
            .checked_sub(self.prompt_external_kv_delta?)
    }
}

/// Native worker bounds are in seconds. The last count covers +Inf.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NativeHistogram {
    pub upper_bounds_seconds: Vec<f64>,
    pub counts: Vec<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricsStatus {
    #[default]
    Unobserved,
    Observed,
    Unavailable,
    NoMetricsMapping,
    AmbiguousTarget,
    MissingRankOrModel,
    InvalidSample,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalStatus {
    #[default]
    Unobserved,
    Baseline,
    Observed,
    ResetOrInconsistent,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeStatus {
    #[default]
    Unobserved,
    Observed,
    Unsupported,
    Unavailable,
    InvalidResponse,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ProbeReceipt {
    pub status: ProbeStatus,
    pub observed_at_ms: Option<u64>,
}

impl ProbeReceipt {
    pub(in crate::scaling) fn observed(ms: u64) -> Self {
        Self {
            status: ProbeStatus::Observed,
            observed_at_ms: Some(ms),
        }
    }

    pub(in crate::scaling) fn missing(status: ProbeStatus) -> Self {
        Self {
            status,
            observed_at_ms: None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CapabilityStatus {
    pub models: ProbeReceipt,
    pub version: ProbeReceipt,
    pub kv_layout: ProbeReceipt,
    pub server_info: ProbeReceipt,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct EngineTelemetry {
    pub metrics_status: MetricsStatus,
    pub observed_at_ms: Option<u64>,
    pub interval_status: IntervalStatus,
    pub interval_start_ms: Option<u64>,
    pub running: Option<u64>,
    pub waiting_total: Option<u64>,
    pub waiting_capacity: Option<u64>,
    pub kv_used_fraction: Option<f64>,
    pub token_deltas: Option<TokenDeltas>,
    pub spec_accept_length: Option<f64>,
    pub native_ttft: Option<NativeHistogram>,
    pub native_itl: Option<NativeHistogram>,
    pub limits: EngineLimits,
    pub limits_revision: Option<String>,
    pub capability_status: CapabilityStatus,
    pub model_eligible: Option<bool>,
    pub engine_version: Option<String>,
    pub server_instance_id: Option<String>,
    pub kv_layout_schema: Option<u64>,
}

impl EngineTelemetry {
    /// A combined capability age is determined by its oldest successful source.
    pub fn capabilities_observed_at_ms(&self) -> Option<u64> {
        let sources = &self.capability_status;
        [
            sources.models,
            sources.version,
            sources.kv_layout,
            sources.server_info,
        ]
        .iter()
        .filter_map(|receipt| receipt.observed_at_ms)
        .min()
    }

    pub fn waiting_other(&self) -> Option<u64> {
        self.waiting_total?.checked_sub(self.waiting_capacity?)
    }

    /// A profile fills only limits the worker could not supply.
    pub fn apply_profile(&mut self, profile: &EngineLimits) {
        for (limit, fallback) in [
            (&mut self.limits.max_kv_tokens, profile.max_kv_tokens),
            (
                &mut self.limits.max_num_batched_tokens,
                profile.max_num_batched_tokens,
            ),
        ] {
            if limit.is_none() {
                *limit = fallback.map(|value| Limit {
                    observed_at_ms: None,
                    source: LimitSource::Profile,
                    ..value
                });
            }
        }
        self.refresh_revision();
    }

    pub(in crate::scaling) fn refresh_revision(&mut self) {
        fn component(limit: Option<Limit>) -> String {
            limit.map_or_else(|| "-".to_owned(), |v| format!("{:?}:{}", v.source, v.value))
        }
        self.limits_revision = (self.limits.max_kv_tokens.is_some()
            || self.limits.max_num_batched_tokens.is_some())
        .then(|| {
            format!(
                "{}/{}",
                component(self.limits.max_kv_tokens),
                component(self.limits.max_num_batched_tokens)
            )
        });
    }
}
