//! An authenticated reader sees one immutable collection and its current expiry.
pub(crate) mod prometheus;

use super::{
    contract::{ByRole, Outcome},
    ScalingRuntime,
};
use axum::{
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;

pub(crate) fn get(runtime: &ScalingRuntime, id: &str, view: Option<&str>) -> Response {
    let Some(scope) = runtime.scope(id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let latest = scope.latest.read().clone();
    let snapshot = &latest.snapshot;
    let decisions = latest.evaluation.recommendation;
    let now = runtime.collection.clock.now_ms();
    let recommendation = ByRole {
        prefill: decisions.prefill.at(now),
        decode: decisions.decode.at(now),
    };
    let outcomes = &snapshot.ingress.outcomes;
    let judged = outcomes.met + outcomes.violated;
    let elapsed = snapshot.end_ms.saturating_sub(snapshot.start_ms);
    let ratio = |n: u64, d: u64| (d > 0).then(|| n as f64 / d as f64);
    let mut status = json!({
        "schema_version":"v1", "model":scope.policy.binding.model,
        "actuation_enabled":runtime.collection.actuation_enabled,
        "snapshot_key": snapshot.key, "router_epoch_unix_timestamp_ms":runtime.collection.clock.unix_timestamp_ms(0),
        "recommendation":recommendation, "requested_units":Option::<ByRole<u32>>::None,
        "observed":latest.evaluation.observed,
        "achieved_slo": {
            "start_ms":snapshot.start_ms, "end_ms":snapshot.end_ms, "objectives":scope.policy.slo,
            "outcomes":outcomes, "coverage":ratio(judged, outcomes.total()), "slo_attainment_ratio":outcomes.attainment(),
            "goodput_rps":outcomes.goodput_rps(elapsed),
        }
    });
    match view {
        Some("units") => status["units"] = json!(snapshot.units),
        None | Some("summary") => (),
        Some(_) => {
            return (
                StatusCode::BAD_REQUEST,
                "expected view=summary or view=units",
            )
                .into_response()
        }
    }
    Json(status).into_response()
}

pub(crate) fn no_store(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

const UNASSIGNED_QUEUE: &str = "vllm_router_scaling_unattributed_queued_requests";
const UNASSIGNED_OUTCOMES: &str = "vllm_router_scaling_unattributed_outcomes_total";

pub(super) fn describe() {
    prometheus::describe();
    metrics::describe_gauge!(
        UNASSIGNED_QUEUE,
        "Requests queued before a physical model pool is known."
    );
    metrics::describe_counter!(
        UNASSIGNED_OUTCOMES,
        "Terminal failures before P/D pool attribution."
    );
}

pub(super) fn unattributed_wait(route: &'static str, enter: bool) {
    let gauge = metrics::gauge!(UNASSIGNED_QUEUE, "route" => route);
    if enter {
        gauge.increment(1.0);
    } else {
        gauge.decrement(1.0);
    }
}

pub(super) fn unattributed_outcome(route: &'static str, outcome: Outcome) {
    let kind = match outcome {
        Outcome::CapacityRejected(_) => "capacity_unattributed",
        Outcome::Timeout => "timeout",
        Outcome::Cancelled => "cancelled",
        _ => "other_failure",
    };
    metrics::counter!(UNASSIGNED_OUTCOMES,"route"=>route,"outcome"=>kind).increment(1);
}
