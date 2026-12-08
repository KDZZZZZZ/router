use serde::Serialize;

/// Counts between two valid receipts from the same engine incarnation.
/// Absent series stay unknown even when other counters were measured.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TokenDeltas {
    pub prompt_total_delta: Option<u64>,
    pub prompt_cached_delta: Option<u64>,
    pub prompt_local_compute_delta: Option<u64>,
    pub prefix_hits_delta: Option<u64>,
    pub prefix_queries_delta: Option<u64>,
    pub generation_delta: Option<u64>,
    pub finished_requests_delta: Option<u64>,
}

impl TokenDeltas {
    pub fn local_compute(&self) -> Option<u64> {
        self.prompt_local_compute_delta.or_else(|| {
            self.prompt_total_delta?
                .checked_sub(self.prompt_cached_delta?)
        })
    }
}

/// Native worker bounds are in seconds. The last count covers +Inf.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NativeHistogram {
    pub upper_bounds_seconds: Vec<f64>,
    pub counts: Vec<u64>,
}

impl NativeHistogram {
    /// Pool compatible, disjoint bucket deltas before interpolating the rank.
    pub fn pooled_quantile<'a>(
        histograms: impl IntoIterator<Item = &'a Self>,
        q: f64,
        min_samples: u64,
    ) -> Option<f64> {
        let mut iter = histograms.into_iter();
        let first = iter.next()?;
        let bounds = &first.upper_bounds_seconds;
        if first.counts.len() != bounds.len() + 1
            || bounds.iter().any(|v| !v.is_finite() || *v < 0.0)
            || bounds.windows(2).any(|w| w[0] >= w[1])
        {
            return None;
        }
        let mut counts = first.counts.clone();
        for next in iter {
            if next.upper_bounds_seconds != *bounds || next.counts.len() != counts.len() {
                return None;
            }
            for (sum, count) in counts.iter_mut().zip(&next.counts) {
                *sum = sum.checked_add(*count)?;
            }
        }
        bucket_quantile(bounds.iter().copied(), &counts, q, min_samples)
    }
}

/// Interpolate a quantile of right-closed disjoint buckets. Counts include an overflow bin.
pub(super) fn bucket_quantile(
    bounds: impl Iterator<Item = f64>,
    counts: &[u64],
    q: f64,
    min_samples: u64,
) -> Option<f64> {
    let total = counts.iter().try_fold(0_u64, |a, n| a.checked_add(*n))?;
    if total < min_samples.max(1) || !(0.0 < q && q <= 1.0) {
        return None;
    }
    let rank = (q * total as f64).ceil() as u64;
    let (mut prior, mut lower) = (0, 0.0);
    for (upper, &count) in bounds.zip(counts) {
        if rank <= prior + count {
            return Some(lower + (upper - lower) * (rank - prior) as f64 / count as f64);
        }
        prior += count;
        lower = upper;
    }
    None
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

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct EngineTelemetry {
    pub metrics_status: MetricsStatus,
    pub observed_at_ms: Option<u64>,
    pub process_started: Option<f64>,
    pub interval_status: IntervalStatus,
    pub interval_start_ms: Option<u64>,
    pub running: Option<u64>,
    pub waiting_total: Option<u64>,
    pub waiting_capacity: Option<u64>,
    pub kv_used_fraction: Option<f64>,
    pub token_deltas: Option<TokenDeltas>,
    pub native_itl: Option<NativeHistogram>,
}
