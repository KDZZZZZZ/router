//! Passive request events. A scoped listener can record a dispatch, but cannot
//! select workers, retain permits, change response bytes, or influence retries.
use std::{
    future::{poll_fn, Future},
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::Poll,
};

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use http::{HeaderMap, StatusCode};
use serde_json::Value;
use tokio::sync::mpsc::error::TrySendError;

pub(crate) use crate::routers::http::pd_types::Stage;
use crate::{core::Worker, program_scheduling::ScheduleError};

pub(crate) trait RequestObserver: Send + Sync {
    fn requested_model(&self, model: Option<&str>);
    fn bind_selected(&self, prefill: &dyn Worker, decode: &dyn Worker);
    fn enqueued(&self) -> Box<dyn Send>;
    fn failure(&self, cause: Failure<'_>);
    fn prefill_offer(&self, tokens: Option<usize>, request: Option<&Value>);
    fn decode(&self, headers: &HeaderMap, echo: bool) -> Option<Box<dyn DecodeObserver>>;
    fn producer(&self, streaming: bool) -> Option<Box<dyn ProducerObserver>>;
}

tokio::task_local! { static REQUEST: Arc<dyn RequestObserver>; }
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

pub(crate) async fn scope<F: Future>(observer: Arc<dyn RequestObserver>, future: F) -> F::Output {
    struct Active;
    impl Drop for Active {
        fn drop(&mut self) {
            ACTIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
    ACTIVE.fetch_add(1, Ordering::Relaxed);
    let _active = Active;
    REQUEST.scope(observer, future).await
}

#[inline]
fn with<T>(f: impl FnOnce(&Arc<dyn RequestObserver>) -> T) -> Option<T> {
    if ACTIVE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    REQUEST.try_with(f).ok()
}

pub(crate) fn requested_model<'a>(model: impl FnOnce() -> Option<&'a str>) {
    with(|o| o.requested_model(model()));
}

pub(crate) fn bind_selected(prefill: &dyn Worker, decode: &dyn Worker) {
    with(|o| o.bind_selected(prefill, decode));
}

pub(crate) async fn queued<F: Future>(permit: F) -> F::Output {
    let _wait = with(|o| o.enqueued());
    permit.await
}

pub(crate) async fn program_wait<T>(
    future: impl Future<Output = Result<T, ScheduleError>>,
) -> Result<T, ScheduleError> {
    let Some(observer) = with(Arc::clone) else {
        return future.await;
    };
    let mut wait = None;
    tokio::pin!(future);
    poll_fn(|cx| match future.as_mut().poll(cx) {
        Poll::Pending => {
            wait.get_or_insert_with(|| observer.enqueued());
            Poll::Pending
        }
        ready => ready,
    })
    .await
    .inspect_err(|err| observer.failure(Failure::Program(err)))
}

pub(crate) enum QueueRejection {
    Full,
    Closed,
    Disabled,
    Status(StatusCode),
}

impl<T> From<&TrySendError<T>> for QueueRejection {
    fn from(error: &TrySendError<T>) -> Self {
        match error {
            TrySendError::Full(_) => Self::Full,
            TrySendError::Closed(_) => Self::Closed,
        }
    }
}

pub(crate) enum Failure<'a> {
    Queue(QueueRejection),
    Program(&'a ScheduleError),
    Stage(Stage, StatusCode),
    Grpc(Stage, tonic::Code),
}

pub(crate) fn queue_rejected(cause: impl Into<QueueRejection>) {
    with(|o| o.failure(Failure::Queue(cause.into())));
}

pub(crate) fn stage_status(stage: Stage, status: StatusCode) {
    with(|o| o.failure(Failure::Stage(stage, status)));
}

pub(crate) fn prefill_offer(tokens: impl FnOnce() -> Option<usize>, body: &Value) {
    with(|o| o.prefill_offer(tokens(), Some(body)));
}

pub(crate) fn prefill_tokens(tokens: usize) {
    with(|o| o.prefill_offer(Some(tokens), None));
}

pub(crate) trait DecodeObserver: Send {
    fn stage(&mut self, bytes: &[u8]);
    fn accept(&mut self) -> bool;
    fn chunk(&mut self, bytes: &[u8]);
}

pub(crate) struct GatedDecode(Option<Box<dyn DecodeObserver>>);
type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

impl GatedDecode {
    pub(crate) fn stage(&mut self, bytes: &[u8]) {
        if let Some(tap) = &mut self.0 {
            tap.stage(bytes);
        }
    }

    pub(crate) fn accept(self, stream: ByteStream) -> ByteStream {
        match self.accepted() {
            Some(tap) => Box::pin(attach(tap, stream)),
            None => stream,
        }
    }

    fn accepted(self) -> Option<Box<dyn DecodeObserver>> {
        let mut tap = self.0?;
        tap.accept().then_some(tap)
    }
}

pub(crate) fn gated_decode(headers: &HeaderMap, echo: bool) -> GatedDecode {
    GatedDecode(with(|o| o.decode(headers, echo)).flatten())
}

pub(crate) fn stream_tap(
    status: StatusCode,
    headers: &HeaderMap,
    echo: impl FnOnce() -> bool,
) -> Option<Box<dyn DecodeObserver>> {
    if !status.is_success() {
        return None;
    }
    GatedDecode(with(|o| o.decode(headers, echo())).flatten()).accepted()
}

pub(crate) fn attach<S, E>(
    mut tap: Box<dyn DecodeObserver>,
    stream: S,
) -> impl Stream<Item = Result<Bytes, E>>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    stream.inspect(move |item| {
        if let Ok(bytes) = item {
            tap.chunk(bytes);
        }
    })
}

// Construct the original body with its original concrete stream type when
// observation is off. Choosing a stream enum here would branch on every poll.
macro_rules! decode_stream {
    ($status:expr, $headers:expr, $echo:expr, $upstream:expr, |$stream:ident| $body:expr) => {{
        match $crate::observe::stream_tap($status, $headers, || $echo) {
            Some(tap) => {
                let $stream = $crate::observe::attach(tap, $upstream);
                $body
            }
            None => {
                let $stream = $upstream;
                $body
            }
        }
    }};
}
pub(crate) use decode_stream;

pub(crate) fn grpc_status(stage: Stage, status: &tonic::Status) {
    with(|o| o.failure(Failure::Grpc(stage, status.code())));
}

pub(crate) enum ProducerFailure {
    Timeout,
    Error,
    Status(tonic::Code),
}

pub(crate) trait ProducerObserver: Send + Sync {
    fn now_ms(&self) -> u64;
    fn output(&self, received_ms: u64);
    fn failure(&self, cause: ProducerFailure);
    fn completed(&self);
}

pub(crate) struct GrpcProducer(Option<Box<dyn ProducerObserver>>);

pub(crate) fn grpc_producer(streaming: bool) -> GrpcProducer {
    GrpcProducer(with(|o| o.producer(streaming)).flatten())
}

impl GrpcProducer {
    pub(crate) fn received(&self) -> u64 {
        self.0.as_ref().map_or(0, |producer| producer.now_ms())
    }

    pub(crate) fn output(&self, at: u64, generated: impl FnOnce() -> bool) {
        if let Some(producer) = &self.0 {
            if generated() {
                producer.output(at);
            }
        }
    }

    pub(crate) fn failed(&self, cause: ProducerFailure) {
        if let Some(producer) = &self.0 {
            producer.failure(cause);
        }
    }

    pub(crate) fn premature_eof(&self, consumer_closed: impl FnOnce() -> bool) {
        if let Some(producer) = &self.0 {
            if !consumer_closed() {
                producer.failure(ProducerFailure::Error);
            }
        }
    }

    pub(crate) fn finished(&self, succeeded: bool) {
        if let Some(producer) = &self.0 {
            if succeeded {
                producer.completed();
            } else {
                producer.failure(ProducerFailure::Error);
            }
        }
    }
}
