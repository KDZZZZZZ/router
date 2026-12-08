//! Prometheus text exposition for external P/D actuators.
//!
//! Select **one router writer** and one role for each HPA external metric or
//! KEDA Prometheus trigger. The following query returns an absolute decode unit count.
//!
//! ```promql
//! (
//!   vllm_router_scaling_target_units{instance="router:29000",scope="chat",role="decode"}
//!   and
//!   (vllm_router_scaling_valid_until_timestamp_seconds{instance="router:29000",scope="chat",role="decode"} > time())
//! )
//! or vllm_router_scaling_base_units{instance="router:29000",scope="chat",role="decode"}
//! ```
//!
//! Use the same selector on all three series. Default vector matching also
//! preserves scrape labels such as job, instance and cluster. The comparison
//! filters expired rows, including equality at the deadline. The intersection
//! keeps the target's value, and the union supplies the base for a missing
//! target. See the [PromQL operators](https://prometheus.io/docs/prometheus/latest/querying/operators/).
//!
//! In shadow mode the actuation target equals the base and expiry is zero.
//! GET on the scope still shows the strategy recommendation. A reported
//! platform desire is the fallback throughout a rollout. Otherwise the
//! fallback is the intent's issue base or the last observed pool size.
//! When no positive base is known the query returns an empty vector. Configure
//! KEDA with `ignoreNullValues: "false"` so a missing result is a metric error.
//! For a workload with one replica per unit, use an HPA external target of
//! `AverageValue: 1` (KEDA `metricType: AverageValue`, `threshold: "1"`)
//! and set its minimum replica count to the scope's role minimum.

use std::{collections::BTreeMap, fmt::Write};

use crate::scaling::{
    contract::{
        Attribution, ByRole, Clock, Coverage, Decision, ObservationPolicy, Outcome, Role,
        SloVerdict, Snapshot,
    },
    Evaluation, ScalingRuntime, Scope,
};

const ROLES: [(Role, &str); 2] = [(Role::Prefill, "prefill"), (Role::Decode, "decode")];
const OUTCOMES: [(&str, Outcome); 10] = [
    ("met", Outcome::Ok(SloVerdict::Met)),
    ("violated", Outcome::Ok(SloVerdict::Violated)),
    ("unobservable", Outcome::Ok(SloVerdict::Unobservable)),
    (
        "capacity_prefill",
        Outcome::CapacityRejected(Attribution::Prefill),
    ),
    (
        "capacity_decode",
        Outcome::CapacityRejected(Attribution::Decode),
    ),
    (
        "capacity_unattributed",
        Outcome::CapacityRejected(Attribution::Unattributed),
    ),
    ("timeout", Outcome::Timeout),
    ("cancelled", Outcome::Cancelled),
    ("other_failure", Outcome::OtherFailure),
    ("indeterminate", Outcome::Indeterminate),
];

/// Count closed ingress windows once. Feedback reuses these measurements.
#[derive(Default, Clone, Copy)]
pub(in crate::scaling) struct ObservationMetrics {
    last_observed_units: ByRole<Option<u32>>,
    fresh_metrics: ByRole<Coverage>,
    outcomes: [u64; OUTCOMES.len()],
}

impl ObservationMetrics {
    pub(in crate::scaling) fn from_snapshot(
        snapshot: &Snapshot,
        policy: &ObservationPolicy,
        mut previous: Self,
    ) -> Self {
        let fresh = |stamp| {
            snapshot
                .end_ms
                .checked_sub(stamp)
                .is_some_and(|age| age <= policy.max_source_age_ms)
        };
        let pods = &snapshot.pod_source;
        let known_membership = snapshot.membership_observed_at_ms.is_some_and(fresh)
            && (!pods.configured || (pods.synced && pods.observed_at_ms.is_some_and(fresh)));
        let units = snapshot.summary(policy).units;
        for (role, _) in ROLES {
            let summary = units.get(role);
            *previous.fresh_metrics.get_mut(role) = summary.fresh_metrics;
            if known_membership {
                let count = u32::try_from(summary.complete_units + summary.partial_units).ok();
                *previous.last_observed_units.get_mut(role) = count.filter(|&count| count > 0);
            }
        }
        for (total, (_, outcome)) in previous.outcomes.iter_mut().zip(OUTCOMES) {
            *total = total.saturating_add(snapshot.ingress.outcomes.count(outcome));
        }
        previous
    }
}

struct RoleSamples {
    base: Option<u32>,
    target: Option<u32>,
    deadline_seconds: f64,
}

struct ScopeSamples {
    id: String,
    units: ByRole<RoleSamples>,
    routable: ByRole<u32>,
    measurements: ObservationMetrics,
    state: &'static str,
}

impl ScopeSamples {
    fn new(eval: &Evaluation, now: u64, clock: &dyn Clock) -> Self {
        let intent = match &eval.decision {
            Decision::Recommend(intent) => Some(intent),
            _ => None,
        };
        let lease = eval
            .actuation_lease(now)
            .and_then(|intent| Some((intent, clock.unix_timestamp_ms(intent.valid_until_ms)?)));
        let samples = |role| {
            // The harness's effective count can include its own unacted
            // recommendation. Only a platform report or physical baseline
            // can authorize the fallback.
            let base = eval
                .rollout
                .desired_units
                .get(role)
                .or_else(|| intent.map(|i| *i.base_units.get(role)))
                .or(*eval.metrics.last_observed_units.get(role))
                .filter(|&count| count > 0);
            let active = lease.filter(|_| base.is_some());
            RoleSamples {
                base,
                target: active.map(|(i, _)| *i.target_units.get(role)).or(base),
                deadline_seconds: active.map_or(0.0, |(_, end)| end as f64 / 1000.0),
            }
        };
        Self {
            id: escape_label(&eval.snapshot.key.scope),
            units: ByRole {
                prefill: samples(Role::Prefill),
                decode: samples(Role::Decode),
            },
            routable: eval.rollout.ready_units,
            measurements: eval.metrics,
            state: match eval.decision {
                Decision::Hold => "hold",
                Decision::Blocked(_) => "blocked",
                Decision::Recommend(_) => "recommend",
            },
        }
    }
}

fn escape_label(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

impl ScalingRuntime {
    pub(crate) fn append_prometheus(&self, output: &mut String) {
        append_scopes(output, &self.scopes, self.collection.clock.as_ref());
    }
}

fn append_scopes(output: &mut String, scopes: &BTreeMap<String, Scope>, clock: &dyn Clock) {
    // Freeze both roles of every scope before rendering the metric families.
    let scopes: Vec<_> = scopes
        .values()
        .map(|scope| {
            let evaluation = scope.latest();
            ScopeSamples::new(&evaluation, clock.now_ms(), clock)
        })
        .collect();
    if scopes.is_empty() {
        return;
    }
    if !output.is_empty() && !output.ends_with('\n') {
        output.push('\n');
    }
    role_gauge(
        output,
        &scopes,
        "base_units",
        "Fallback scale units.",
        |s, r| s.units.get(r).base.map(f64::from),
    );
    role_gauge(
        output,
        &scopes,
        "target_units",
        "Scale units requested by the external lease.",
        |s, r| s.units.get(r).target.map(f64::from),
    );
    role_gauge(
        output,
        &scopes,
        "valid_until_timestamp_seconds",
        "Exclusive Unix expiry of the published actuation lease, or zero.",
        |s, r| Some(s.units.get(r).deadline_seconds),
    );
    role_gauge(
        output,
        &scopes,
        "routable_units",
        "Complete routable scale units at observation.",
        |s, r| Some(f64::from(*s.routable.get(r))),
    );
    role_gauge(
        output,
        &scopes,
        "coverage_ratio",
        "Fraction of engine slots with a fresh metrics receipt at observation.",
        |s, r| {
            let coverage = s.measurements.fresh_metrics.get(r);
            (coverage.denominator != 0)
                .then(|| coverage.numerator as f64 / coverage.denominator as f64)
        },
    );
    family(
        output,
        "decision_state",
        "Controller decision in the latest evaluation.",
        "gauge",
    );
    for scope in &scopes {
        for state in ["hold", "blocked", "recommend"] {
            writeln!(
                output,
                "vllm_router_scaling_decision_state{{scope=\"{}\",state=\"{state}\"}} {}",
                scope.id,
                u8::from(scope.state == state)
            )
            .unwrap();
        }
    }
    family(
        output,
        "outcomes_total",
        "Completed logical requests by outcome in this router epoch.",
        "counter",
    );
    for scope in &scopes {
        for ((outcome, _), total) in OUTCOMES.into_iter().zip(scope.measurements.outcomes) {
            writeln!(
                output,
                "vllm_router_scaling_outcomes_total{{scope=\"{}\",outcome=\"{outcome}\"}} {total}",
                scope.id
            )
            .unwrap();
        }
    }
}

fn role_gauge(
    output: &mut String,
    scopes: &[ScopeSamples],
    name: &str,
    help: &str,
    sample: impl Fn(&ScopeSamples, Role) -> Option<f64>,
) {
    family(output, name, help, "gauge");
    for scope in scopes {
        for (role, label) in ROLES {
            if let Some(value) = sample(scope, role) {
                writeln!(
                    output,
                    "vllm_router_scaling_{name}{{scope=\"{}\",role=\"{label}\"}} {value}",
                    scope.id
                )
                .unwrap();
            }
        }
    }
}

fn family(output: &mut String, name: &str, help: &str, kind: &str) {
    writeln!(
        output,
        "# HELP vllm_router_scaling_{name} {help}\n# TYPE vllm_router_scaling_{name} {kind}"
    )
    .unwrap();
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
