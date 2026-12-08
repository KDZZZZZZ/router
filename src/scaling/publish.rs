//! Actuator publication for a single immutable evaluation.
//!
//! An operator reads the scope's `router_epoch` from GET and maintains one
//! increasing feedback `sequence` per scope and epoch. For example
//! `PUT /scaling/v1/scopes/chat/feedback` with a bearer token and JSON body
//! `{"router_epoch":"<UUID from GET>","sequence":1,"observed_at_ms":4200,"desired_units":{"prefill":6,"decode":4}}`.
//! Times in the body are milliseconds since that router epoch. GET includes
//! `router_epoch_unix_timestamp_ms` for observers using a wall clock.
//! `feedback_max_skew_ms` defaults to 30000. Receipts cap evidence timestamps
//! at local receipt time and retain the observer's original timestamp.
//!
//! A status report names the active `intent_id` separately from the writer
//! sequence. It can omit the ID if its sequence is also the active intent's
//! sequence. Subsequent status transitions for the same intent use newer writer
//! sequences and its ID. A report can carry a status, a complete desired pair,
//! or both. Identical retries return the original receipt even after expiry.
//! A configured `operator_bearer_token` is the exclusive writer credential.
//! Otherwise the router API key or its validation URLs authenticate the writer.
pub mod prometheus;
pub(super) use prometheus::ObservationMetrics;

use std::{cmp::Ordering, sync::Arc};

use axum::{
    extract::{FromRequest, Request},
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{
    contract::{
        ActuatorFeedback, ActuatorStatus, BlockReason, ByRole, PlatformObservation,
        PublicationMode, Role, RolloutStatus, ScopeSummary, SnapshotKey, UnitWindow,
    },
    membership::{PodSource, ReservationEntry},
    Evaluation, ScalingRuntime, Scope,
};
use crate::routers::http::pd_types::PdEndpoint;

#[derive(Serialize)]
struct Detail<'a> {
    units: &'a [UnitWindow],
    reservations: &'a [ReservationEntry],
    allowed_pairs: &'a Option<Vec<(PdEndpoint, PdEndpoint)>>,
    pod_source: &'a PodSource,
}

#[derive(Serialize)]
struct Publication<'a> {
    schema_version: &'static str,
    mode: PublicationMode,
    router_epoch: uuid::Uuid,
    router_epoch_unix_timestamp_ms: Option<u64>,
    snapshot_key: &'a SnapshotKey,
    summary: ScopeSummary<'a>,
    decision: &'a super::contract::Decision,
    rollout: &'a RolloutStatus,
    diagnostics: &'a [BlockReason],
    feedback: Option<PublishedFeedback<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    platform: Option<&'a PlatformObservation>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    detail: Option<Detail<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum PublishedFeedback<'a> {
    Operator(&'a FeedbackReceipt),
    Embedded(&'a ActuatorFeedback),
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatorFeedback {
    router_epoch: Uuid,
    sequence: u64,
    observed_at_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    intent_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<ActuatorStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    desired_units: Option<ByRole<u32>>,
}

#[derive(Debug, Serialize)]
pub(super) struct FeedbackReceipt {
    #[serde(flatten)]
    report: OperatorFeedback,
    received_at_ms: u64,
}

/// The HTTP writer holds only this scope's publication lock. A collector may
/// be awaiting any number of remote workers while a receipt withdraws a lease.
fn accept_feedback(
    runtime: &ScalingRuntime,
    scope: &Scope,
    mut report: OperatorFeedback,
) -> Result<Arc<FeedbackReceipt>, (StatusCode, &'static str)> {
    const INVALID: StatusCode = StatusCode::UNPROCESSABLE_ENTITY;
    const CONFLICT: StatusCode = StatusCode::CONFLICT;
    if report
        .scope
        .as_deref()
        .is_some_and(|id| id != scope.policy.id)
    {
        return Err((INVALID, "feedback scope differs from the request path"));
    }
    report.scope.get_or_insert_with(|| scope.policy.id.clone());
    let mut harness = scope.harness.lock();
    let latest = scope.latest();
    if report.router_epoch != latest.snapshot.key.router_epoch {
        return Err((CONFLICT, "feedback belongs to a different router epoch"));
    }
    if let Some(prior) = &latest.operator_feedback {
        match report.sequence.cmp(&prior.report.sequence) {
            Ordering::Equal if report == prior.report => return Ok(prior.clone()),
            Ordering::Less | Ordering::Equal => {
                return Err((CONFLICT, "stale or conflicting feedback sequence"))
            }
            Ordering::Greater if report.observed_at_ms < prior.report.observed_at_ms => {
                return Err((INVALID, "feedback observation time regressed"));
            }
            Ordering::Greater => {}
        }
    }
    let now = runtime.collection.clock.now_ms();
    if report.observed_at_ms.abs_diff(now) > runtime.feedback_max_skew_ms {
        return Err((INVALID, "feedback exceeds the configured clock skew"));
    }
    if report.status.is_none() && report.desired_units.is_none() {
        return Err((INVALID, "expected a status or desired pair"));
    }
    let observed_at_ms = report.observed_at_ms.min(now);
    let mut control = latest.control.clone();
    if report.intent_id.is_some() || report.status.is_some() {
        let active = harness
            .active_intent()
            .filter(|intent| {
                report
                    .intent_id
                    .map_or(report.sequence == intent.sequence, |id| {
                        id == intent.intent_id
                    })
                    && intent.is_valid_at(observed_at_ms)
                    && intent.is_valid_at(now)
            })
            .ok_or((
                INVALID,
                "feedback does not bind to a live intent for this scope",
            ))?;
        if let Some(status) = report.status {
            control.feedback = Some(ActuatorFeedback {
                router_epoch: report.router_epoch,
                intent_id: active.intent_id,
                sequence: active.sequence,
                observed_at_ms,
                status,
            });
        }
    }
    if let Some(units) = report.desired_units {
        let bounds = &scope.policy.bounds;
        if [Role::Prefill, Role::Decode].into_iter().any(|role| {
            !(bounds.min_units.get(role)..=bounds.max_units.get(role)).contains(&units.get(role))
        }) || !bounds.topology.admits(units)
            || bounds.gpu_budget.as_ref().is_some_and(|b| !b.admits(units))
        {
            return Err((
                INVALID,
                "desired pair violates unit, GPU or topology bounds",
            ));
        }
        let platform = PlatformObservation {
            desired_units: ByRole {
                prefill: Some(units.prefill),
                decode: Some(units.decode),
            },
            observed_at_ms,
        };
        if !harness.apply_writer_platform(&platform, now) {
            return Err((INVALID, "platform observation predates known desired units"));
        }
        control.platform = Some(platform);
    }
    let receipt = Arc::new(FeedbackReceipt {
        report,
        received_at_ms: now,
    });
    *scope.latest.write() = Evaluation::new(
        latest.snapshot.clone(),
        latest.mode,
        &mut harness,
        control,
        latest.metrics,
        Some(receipt.clone()),
        now,
    );
    Ok(receipt)
}

pub(crate) async fn put(runtime: &ScalingRuntime, id: &str, request: Request) -> Response {
    let Some(scope) = runtime.scopes.get(id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let report = match Json::<OperatorFeedback>::from_request(request, &()).await {
        Ok(Json(report)) => report,
        Err(error) if error.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return error.into_response()
        }
        Err(_) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid scaling feedback JSON",
            )
                .into_response()
        }
    };
    match accept_feedback(runtime, scope, report) {
        Ok(receipt) => Json(receipt.as_ref()).into_response(),
        Err(error) => error.into_response(),
    }
}

pub(crate) fn get(runtime: &ScalingRuntime, id: &str, view: Option<&str>) -> Response {
    let Some(scope) = runtime.scopes.get(id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let evaluation = scope.latest();
    let snapshot = &evaluation.snapshot;
    let detail = match view {
        None | Some("summary") => None,
        Some("units") => Some(Detail {
            units: &snapshot.units,
            reservations: &snapshot.reservations,
            allowed_pairs: &snapshot.allowed_pairs,
            pod_source: &snapshot.pod_source,
        }),
        Some(_) => {
            return (
                StatusCode::BAD_REQUEST,
                "expected view=summary or view=units",
            )
                .into_response()
        }
    };
    Json(Publication {
        schema_version: "v1",
        mode: evaluation.mode,
        router_epoch: snapshot.key.router_epoch,
        router_epoch_unix_timestamp_ms: runtime.collection.clock.unix_timestamp_ms(0),
        snapshot_key: &snapshot.key,
        summary: snapshot.summary(&scope.policy.observations),
        decision: &evaluation.decision,
        rollout: &evaluation.rollout,
        diagnostics: &evaluation.diagnostics,
        feedback: evaluation
            .operator_feedback
            .as_deref()
            .map(PublishedFeedback::Operator)
            .or_else(|| {
                evaluation
                    .control
                    .feedback
                    .as_ref()
                    .map(PublishedFeedback::Embedded)
            }),
        platform: evaluation.control.platform.as_ref(),
        detail,
    })
    .into_response()
}

pub(crate) fn no_store(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}
