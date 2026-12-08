//! An authenticated reader sees one immutable collection and its current expiry.
pub(crate) mod prometheus;

use super::{
    contract::{BlockReason, ByRole, Outcome, RoleDecision},
    ScalingRuntime, Scope,
};
use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get as get_route,
    Json, Router,
};
use serde_json::json;

use crate::server::{authorize_request, AppState};
use serde::Deserialize;
use std::sync::{atomic::Ordering, Arc};

#[derive(Deserialize)]
struct ScopeQuery {
    view: Option<String>,
}

pub(crate) fn routes(runtime: Arc<ScalingRuntime>) -> Router<Arc<AppState>> {
    let list = runtime.clone();
    Router::new()
        .route(
            "/",
            get_route(
                move |State(app): State<Arc<AppState>>, headers: HeaderMap| async move {
                    let response = match authorize_request(&app, &headers).await {
                        Err(denied) => denied,
                        Ok(()) => {
                            let _publishing = list.collection.publishing.lock();
                            let scopes: Vec<_> = list
                                .collection
                                .scopes
                                .values()
                                .map(|s| status(&list, s, false))
                                .collect();
                            Json(json!({"scopes": scopes})).into_response()
                        }
                    };
                    no_store(response)
                },
            ),
        )
        .route(
            "/{id}",
            get_route(
                move |State(app): State<Arc<AppState>>,
                      id: Result<Path<String>, axum::extract::rejection::PathRejection>,
                      query: Result<
                    Query<ScopeQuery>,
                    axum::extract::rejection::QueryRejection,
                >,
                      headers: HeaderMap| async move {
                    let response = match authorize_request(&app, &headers).await {
                        Err(denied) => denied,
                        Ok(()) => match (id, query) {
                            (Ok(Path(id)), Ok(Query(q))) => get(&runtime, &id, q.view.as_deref()),
                            (Err(error), _) => error.into_response(),
                            (_, Err(error)) => error.into_response(),
                        },
                    };
                    no_store(response)
                },
            ),
        )
        .fallback(|| async { StatusCode::NOT_FOUND })
        .method_not_allowed_fallback(|| async { StatusCode::NOT_FOUND })
}

fn get(runtime: &ScalingRuntime, id: &str, view: Option<&str>) -> Response {
    let Some(scope) = runtime.scope(id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let units = match view {
        None | Some("summary") => false,
        Some("units") => true,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "expected view=summary or view=units",
            )
                .into_response()
        }
    };
    let _publishing = runtime.collection.publishing.lock();
    Json(status(runtime, scope, units)).into_response()
}

fn status(runtime: &ScalingRuntime, scope: &Scope, units: bool) -> serde_json::Value {
    let latest = scope.latest.read().clone();
    let snapshot = &latest.snapshot;
    let decisions = latest.evaluation.recommendation;
    let collection = &runtime.collection;
    let now = collection.clock.now_ms();
    let decision = |role, d: RoleDecision| {
        let mut d = d.at(now);
        if d.recommendation.target_units.is_some()
            && (!collection.basis_current(scope)
                || scope.activity.latched.load(Ordering::Acquire)
                || scope.activity.live.load(Ordering::Acquire) != 0
                || collection.unassigned_pressure.load(Ordering::Acquire)
                || collection.unassigned_work.load(Ordering::Acquire) != 0)
        {
            d = RoleDecision::blocked(BlockReason::AmbiguousOwnership);
        }
        let mut record = json!(d);
        record["role"] = json!(role);
        record["scope"] = json!(snapshot.key.scope);
        record["router_epoch"] = json!(snapshot.key.router_epoch);
        record["sequence"] = json!(snapshot.key.sequence);
        record["expires_at_ms"] = json!(d
            .valid_until_ms
            .and_then(|t| collection.clock.unix_timestamp_ms(t)));
        record
    };
    let recommendation = json!({"prefill": decision("prefill",decisions.prefill), "decode": decision("decode",decisions.decode)});
    let outcomes = &snapshot.ingress.outcomes;
    let judged = outcomes.met + outcomes.violated;
    let elapsed = snapshot.end_ms.saturating_sub(snapshot.start_ms);
    let ratio = |n: u64, d: u64| (d > 0).then(|| n as f64 / d as f64);
    let mut status = json!({
        "schema_version":"v1", "model":scope.policy.binding.model,
        "actuation_enabled":runtime.collection.actuation_enabled,
        "snapshot_key": snapshot.key, "router_epoch_unix_timestamp_ms":runtime.collection.clock.unix_timestamp_ms(0),
        "recommendation":recommendation, "requested_units":Option::<ByRole<u32>>::None,
        "observed":latest.evaluation.observed, "exclusive":snapshot.exclusive,
        "pod_source":snapshot.pod_source, "unattributed_capacity_pressure":snapshot.unattributed_capacity_pressure,
        "achieved_slo": {
            "start_ms":snapshot.start_ms, "end_ms":snapshot.end_ms, "objectives":scope.policy.slo,
            "outcomes":outcomes, "coverage":ratio(judged, outcomes.total()), "slo_attainment_ratio":outcomes.attainment(),
            "goodput_rps":outcomes.goodput_rps(elapsed),
        }
    });
    if units {
        status["units"] = json!(snapshot.units);
    }
    status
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
