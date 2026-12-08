//! One publication per closed observation window. The exclusive Unix deadline
//! also expires the last sampled target when collection stops.

use metrics::{counter, describe_counter, describe_gauge, gauge, Label};

use crate::scaling::{
    contract::{Clock, Evaluation, HistogramBins, IngressWindow, Role, ScopePolicy, Snapshot},
    harness::evidence::Pool,
};

const TARGET: &str = "vllm_router_scaling_recommended_units";
const DEADLINE: &str = "vllm_router_scaling_valid_until_timestamp_seconds";
const ROUTABLE: &str = "vllm_router_scaling_routable_units";
const FRESH: &str = "vllm_router_scaling_signal_fresh";
const OBSERVED: &str = "vllm_router_scaling_observed_timestamp_seconds";
const COVERAGE: &str = "vllm_router_scaling_coverage_ratio";
const OUTCOMES: &str = "vllm_router_scaling_outcomes_total";
const ATTAINMENT: &str = "vllm_router_scaling_slo_attainment_ratio";
const GOODPUT: &str = "vllm_router_scaling_goodput_rps";
const TTFT: &str = "vllm_router_scaling_ttft_quantile_seconds";
const GAP: &str = "vllm_router_scaling_output_gap_quantile_seconds";
const INGRESS_QUEUE: &str = "vllm_router_scaling_ingress_queued_requests";
const ITL: &str = "vllm_router_scaling_itl_quantile_seconds";
const QUEUE: &str = "vllm_router_scaling_queue_requests";
const KV: &str = "vllm_router_scaling_kv_usage_ratio";
const PREFIX: &str = "vllm_router_scaling_prefix_cache_hit_ratio";
const ROLES: [(Role, &str); 2] = [(Role::Prefill, "prefill"), (Role::Decode, "decode")];

pub(in crate::scaling) fn describe() {
    describe_gauge!(
        TARGET,
        "Absolute recommended units, including shadow targets."
    );
    describe_gauge!(
        DEADLINE,
        "Exclusive Unix deadline in seconds. Zero withdraws the target."
    );
    describe_gauge!(ROUTABLE, "Complete reachable physical units.");
    describe_gauge!(FRESH, "Whether the signal was fresh at collection.");
    describe_gauge!(OBSERVED, "Oldest required signal receipt in Unix seconds.");
    describe_gauge!(COVERAGE, "Fraction of expected ranks with fresh metrics.");
    describe_gauge!(
        ATTAINMENT,
        "Fraction meeting SLOs among latency-observable outcomes."
    );
    describe_gauge!(GOODPUT, "Requests meeting latency SLOs per second.");
    describe_gauge!(TTFT, "Ingress time-to-first-output quantile in seconds.");
    describe_gauge!(GAP, "Ingress inter-output-event gap quantile in seconds.");
    describe_gauge!(
        INGRESS_QUEUE,
        "Logical requests waiting at router admission."
    );
    describe_gauge!(
        ITL,
        "Pooled native worker inter-token latency quantile in seconds."
    );
    describe_gauge!(QUEUE, "Worker requests summed across ranks.");
    describe_gauge!(KV, "Mean occupied fraction of worker KV capacity.");
    describe_gauge!(PREFIX, "Worker prefix cache hit-to-query ratio.");
    describe_counter!(
        OUTCOMES,
        "Logical requests by terminal outcome, route and canonical model."
    );
}

fn labels(policy: &ScopePolicy, key: &'static str, value: &'static str) -> [Label; 3] {
    [
        Label::new("scope", policy.id.clone()),
        Label::new("model", policy.binding.model.clone()),
        Label::from_static_parts(key, value),
    ]
}

fn tagged(labels: &[Label], key: &'static str, value: &'static str) -> Vec<Label> {
    let mut tagged = labels.to_vec();
    tagged.push(Label::new(key, value));
    tagged
}

fn target(labels: &[Label], units: Option<u32>, deadline_seconds: Option<f64>) {
    let deadline = gauge!(DEADLINE, labels.iter());
    deadline.set(0.0);
    let valid = gauge!(FRESH, tagged(labels, "signal", "actuation"));
    if deadline_seconds.is_none() {
        valid.set(0.0);
    }
    gauge!(TARGET, labels.iter()).set(units.map_or(f64::NAN, f64::from));
    if let Some(until) = deadline_seconds {
        deadline.set(until);
        valid.set(1.0);
    }
}

pub(in crate::scaling) fn withdraw(policy: &ScopePolicy) {
    for (_, role) in ROLES {
        target(&labels(policy, "role", role), None, None);
    }
}

fn route_metrics(
    policy: &ScopePolicy,
    route: &'static str,
    window: &IngressWindow,
    elapsed_ms: u64,
    fresh: bool,
) {
    let labels = labels(policy, "route", route);
    let o = &window.outcomes;
    for (outcome, count) in o.series() {
        counter!(OUTCOMES, tagged(&labels, "outcome", outcome)).increment(count);
    }
    let obs = &policy.observations;
    let quantile = |bins: &HistogramBins| bins.quantile_seconds(obs.quantile, obs.min_samples);
    for (name, value) in [
        (ATTAINMENT, o.attainment()),
        (GOODPUT, o.goodput_rps(elapsed_ms)),
        (TTFT, quantile(&window.first_output)),
        (GAP, quantile(&window.output_gap)),
        (INGRESS_QUEUE, Some(window.queued_now as f64)),
    ] {
        gauge!(name, labels.iter()).set(value.filter(|_| fresh).unwrap_or(f64::NAN));
    }
}

fn worker_metrics(
    labels: &[Label],
    pool: &Pool<'_>,
    policy: &ScopePolicy,
    current: bool,
    intervals: bool,
) {
    for (state, total) in [
        ("running", pool.sum(|e| Some(e.running? as f64))),
        ("waiting", pool.sum(|e| Some(e.waiting_total? as f64))),
    ] {
        gauge!(QUEUE, tagged(labels, "state", state))
            .set(total.filter(|_| current).unwrap_or(f64::NAN));
    }
    let mean_kv = pool
        .sum(|e| e.kv_used_fraction)
        .map(|sum| sum / pool.slots as f64);
    let hits = pool.sum(|e| Some(e.token_deltas.as_ref()?.prefix_hits_delta? as f64));
    let queries = pool.sum(|e| Some(e.token_deltas.as_ref()?.prefix_queries_delta? as f64));
    let ratio = hits
        .zip(queries)
        .filter(|(_, q)| *q > 0.0)
        .map(|(h, q)| h / q);
    let itl = pool.itl(
        policy.observations.quantile,
        policy.observations.min_samples,
    );
    for (name, value, valid) in [
        (KV, mean_kv, current),
        (PREFIX, ratio, intervals),
        (ITL, itl, intervals),
    ] {
        gauge!(name, labels.iter()).set(value.filter(|_| valid).unwrap_or(f64::NAN));
    }
}

pub(in crate::scaling) fn publish(
    policy: &ScopePolicy,
    snapshot: &Snapshot,
    evaluation: &Evaluation,
    actuation_enabled: bool,
    clock: &dyn Clock,
) {
    let now = clock.now_ms();
    let fresh = |stamp: Option<u64>| {
        stamp.is_some_and(|s| {
            s <= snapshot.end_ms && s <= now && now - s < policy.observations.max_source_age_ms
        })
    };
    let seconds = |stamp| clock.unix_timestamp_ms(stamp).map(|ms| ms as f64 / 1000.0);
    let membership_stamp = snapshot.membership_stamp(policy, now);
    let pools = Pool::both(snapshot, policy);
    let ingress_fresh = fresh(snapshot.ingress_observed_at_ms);
    for (role, name) in ROLES {
        let labels = labels(policy, "role", name);
        let decision = evaluation.recommendation.get(role);
        let expiry = decision.valid_until_ms.filter(|until| now < *until);
        let units = expiry.and(decision.recommendation.target_units);
        let deadline = expiry
            .filter(|_| actuation_enabled && units.is_some())
            .and_then(seconds);
        target(
            &labels,
            units.filter(|_| !actuation_enabled || deadline.is_some()),
            deadline,
        );

        let pool = pools.get(role);
        gauge!(ROUTABLE, labels.iter())
            .set(membership_stamp.map_or(f64::NAN, |_| f64::from(pool.routable)));
        let covered = pool
            .samples
            .iter()
            .filter(|e| fresh(e.observed_at_ms))
            .count();
        let all = membership_stamp.is_some() && pool.slots > 0 && covered == pool.slots;
        let oldest = snapshot
            .units
            .iter()
            .filter(|u| u.role == role)
            .flat_map(|u| &u.engines)
            .filter_map(|e| e.telemetry.observed_at_ms)
            .min();
        let coverage = (membership_stamp.is_some() && pool.slots > 0)
            .then(|| covered as f64 / pool.slots as f64);
        gauge!(COVERAGE, labels.iter()).set(coverage.unwrap_or(f64::NAN));
        for (signal, stamp, valid) in [
            ("membership", membership_stamp, membership_stamp.is_some()),
            ("ingress", snapshot.ingress_observed_at_ms, ingress_fresh),
            ("worker_metrics", oldest, all),
        ] {
            let labels = tagged(&labels, "signal", signal);
            gauge!(FRESH, labels.iter()).set(f64::from(valid));
            gauge!(OBSERVED, labels).set(stamp.and_then(seconds).unwrap_or(f64::NAN));
        }
        let intervals = all && pool.samples.iter().all(|t| fresh(pool.interval_start(t)));
        worker_metrics(&labels, pool, policy, all, intervals);
    }
    for (&route, window) in &snapshot.routes {
        route_metrics(
            policy,
            route,
            window,
            snapshot.end_ms.saturating_sub(snapshot.start_ms),
            ingress_fresh,
        );
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
