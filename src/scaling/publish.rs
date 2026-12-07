//! HTTP projection of exactly one immutable evaluation.
use axum::{
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;

use super::{
    contract::{PublicationMode, ScopeSummary, SnapshotKey, UnitWindow},
    membership::{PodSource, ReservationEntry},
    ScalingRuntime,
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
    snapshot_key: &'a SnapshotKey,
    summary: ScopeSummary<'a>,
    decision: &'a super::contract::Decision,
    feedback: Option<()>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    detail: Option<Detail<'a>>,
}

pub(crate) fn get(runtime: &ScalingRuntime, id: &str, view: Option<&str>) -> Response {
    let Some(scope) = runtime.scopes.get(id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let evaluation = scope.latest.read().clone();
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
        mode: PublicationMode::Shadow,
        router_epoch: snapshot.key.router_epoch,
        snapshot_key: &snapshot.key,
        summary: snapshot.summary(&scope.policy.observations),
        decision: &evaluation.decision,
        feedback: None,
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
