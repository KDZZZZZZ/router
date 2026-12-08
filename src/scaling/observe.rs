//! Adapter from passive router events to per-request measurements.

use std::sync::Arc;

use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use http::{header, HeaderMap, StatusCode};
use serde_json::Value;

use super::{
    contract::{Attribution, Outcome, GENERATION_ROUTES},
    frames::{prompt_measure, DecodeFrameTap, FrameEvent, PromptMeasure},
    ingress::{self, Binding, RequestHandle},
    ScalingRuntime,
};
use crate::{
    core::Worker,
    observe::{
        DecodeObserver, Failure, ProducerFailure, ProducerObserver, QueueRejection,
        RequestObserver, Stage,
    },
    program_scheduling::ScheduleError,
};

pub(crate) async fn middleware(
    State(runtime): State<Arc<ScalingRuntime>>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() == http::Method::POST {
        if let Some(route) = GENERATION_ROUTES
            .into_iter()
            .find(|r| *r == request.uri().path())
        {
            return ingress::observe_routed(runtime, route, request, next).await;
        }
    }
    next.run(request).await
}

fn attribution(stage: Stage) -> Attribution {
    match stage {
        Stage::Prefill => Attribution::Prefill,
        Stage::Decode => Attribution::Decode,
    }
}

fn grpc_outcome(stage: Stage, code: tonic::Code) -> Outcome {
    match code {
        tonic::Code::ResourceExhausted => Outcome::CapacityRejected(attribution(stage)),
        tonic::Code::DeadlineExceeded => Outcome::Timeout,
        _ => Outcome::OtherFailure,
    }
}

impl RequestObserver for Binding {
    fn requested_model(&self, model: Option<&str>) {
        self.requested(model);
    }

    fn bind_selected(&self, prefill: &dyn Worker, decode: &dyn Worker) {
        self.selected(prefill, decode);
    }

    fn enqueued(&self) -> Box<dyn Send> {
        Box::new(self.enqueued())
    }

    fn failure(&self, cause: Failure<'_>) {
        let outcome = match cause {
            Failure::Program(ScheduleError::QueueTimeout)
            | Failure::Queue(QueueRejection::Status(StatusCode::REQUEST_TIMEOUT)) => {
                Outcome::Timeout
            }
            Failure::Program(_)
            | Failure::Queue(QueueRejection::Closed | QueueRejection::Status(_)) => {
                Outcome::OtherFailure
            }
            Failure::Queue(QueueRejection::Full | QueueRejection::Disabled) => {
                Outcome::CapacityRejected(Attribution::Unattributed)
            }
            Failure::Stage(stage, StatusCode::TOO_MANY_REQUESTS) => {
                Outcome::CapacityRejected(attribution(stage))
            }
            Failure::Stage(_, _) => return,
            Failure::Grpc(stage, code) => grpc_outcome(stage, code),
        };
        self.record_failure(outcome);
    }

    fn prefill_offer(&self, tokens: Option<usize>, request: Option<&Value>) {
        self.offer(|| {
            tokens
                .map(PromptMeasure::Tokens)
                .or_else(|| request.map(prompt_measure))
                .unwrap_or(PromptMeasure::Unknown)
        });
    }

    fn decode(&self, headers: &HeaderMap, echo: bool) -> Option<Box<dyn DecodeObserver>> {
        let handle = self.current()?.clone();
        let sse = headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"));
        let plain = headers
            .get_all(header::CONTENT_ENCODING)
            .iter()
            .all(|value| {
                value
                    .to_str()
                    .is_ok_and(|v| v.trim().eq_ignore_ascii_case("identity"))
            });
        Some(Box::new(Decode {
            handle,
            frames: (plain && sse).then(|| DecodeFrameTap::new(echo)),
            staged: Vec::new(),
        }))
    }

    fn producer(&self, streaming: bool) -> Option<Box<dyn ProducerObserver>> {
        let handle = self.current()?.clone();
        if streaming {
            handle.stream_started();
        }
        Some(Box::new(handle))
    }
}

struct Decode {
    handle: RequestHandle,
    frames: Option<DecodeFrameTap>,
    staged: Vec<(FrameEvent, u64)>,
}

impl DecodeObserver for Decode {
    fn stage(&mut self, bytes: &[u8]) {
        if let Some(frames) = &mut self.frames {
            let at = self.handle.now_ms();
            frames.observe(bytes, |event| self.staged.push((event, at)));
        }
    }

    fn accept(&mut self) -> bool {
        if self.frames.is_none() {
            self.handle.indeterminate();
            return false;
        }
        self.handle.stream_started();
        for (event, at) in self.staged.drain(..) {
            event.record(&self.handle, at);
        }
        true
    }

    fn chunk(&mut self, bytes: &[u8]) {
        if let Some(frames) = &mut self.frames {
            let at = self.handle.now_ms();
            frames.observe(bytes, |event| event.record(&self.handle, at));
        }
    }
}

impl ProducerObserver for RequestHandle {
    fn now_ms(&self) -> u64 {
        self.now_ms()
    }

    fn output(&self, received_ms: u64) {
        self.generated_output_at(received_ms);
    }

    fn failure(&self, cause: ProducerFailure) {
        let outcome = match cause {
            ProducerFailure::Timeout => Outcome::Timeout,
            ProducerFailure::Error => Outcome::OtherFailure,
            ProducerFailure::Status(code) => grpc_outcome(Stage::Decode, code),
        };
        self.outcome(outcome);
        self.stream_error(outcome);
    }

    fn completed(&self) {
        self.stream_completed();
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::sync::Arc;

    use axum::{body::Body, response::Response};
    use bytes::Bytes;
    use futures_util::{stream, StreamExt};
    use http::{header, HeaderMap, StatusCode};
    use http_body_util::BodyExt;

    use crate::{
        observe,
        scaling::{
            contract::{FakeClock, SloSpec},
            ingress::Ingress,
        },
    };

    #[tokio::test]
    async fn scaling_disabled_observation_never_reads_optional_request_facts() {
        observe::requested_model(|| panic!("requested model evaluated without an observer"));
        observe::prefill_offer(
            || panic!("prompt evaluated without an observer"),
            &serde_json::Value::Null,
        );
        let result =
            observe::program_wait(async { Ok::<_, crate::program_scheduling::ScheduleError>(19) })
                .await;
        assert_eq!(result.unwrap(), 19);
    }

    #[tokio::test]
    async fn scaling_staged_prefix_disappears_on_retry_and_cancel_releases_ingress() {
        let ingress = Ingress::new(Arc::new(FakeClock::default()), SloSpec::default());
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        let event = Bytes::from_static(b"data: {\"choices\":[{\"text\":\"generated\"}]}\n\n");
        let response = ingress
            .observe(async {
                let mut discarded = observe::gated_decode(&headers, false);
                discarded.stage(&event);
                drop(discarded);
                let upstream =
                    stream::once(async { Ok::<_, reqwest::Error>(event) }).chain(stream::pending());
                let body =
                    observe::decode_stream!(StatusCode::OK, &headers, false, upstream, |stream| {
                        Body::from_stream(stream)
                    });
                Response::new(body)
            })
            .await;
        let first = ingress.rotate();
        assert_eq!(first.first_output.sample_count(), 0);
        let mut body = response.into_body();
        assert!(body
            .frame()
            .await
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap()
            .starts_with(b"data:"));
        drop(body);
        let last = ingress.rotate();
        assert_eq!(last.first_output.sample_count(), 1);
        assert_eq!(
            (last.live_end(), last.queued_now, last.outcomes.cancelled),
            (0, 0, 1)
        );
    }
}
