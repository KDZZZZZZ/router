//! One logical request spans admission, all dispatch attempts, and the client
//! body. Producers may hold a handle, but only the ingress guard ends a request.
use std::{
    collections::HashMap,
    convert::Infallible,
    future::Future,
    sync::{
        atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::Duration,
};

use axum::{
    body::{Body, Bytes, HttpBody},
    response::Response,
};
use http::{HeaderMap, Request, StatusCode};
use tower::{service_fn, Service, ServiceExt};
use tower_http::{
    classify::{ClassifiedResponse, ClassifyEos, ClassifyResponse, SharedClassifier},
    trace::Trace,
};
use tracing::Span;

use super::{
    contract::{
        Clock, IngressWindow, Outcome, RouteWindows, SloSpec, SloVerdict, GENERATION_ROUTES,
    },
    frames::PromptMeasure,
    AmbiguousActivity, ScalingRuntime,
};
use crate::{core::Worker, observe as passive};
use parking_lot::Mutex;

struct Admission {
    runtime: Arc<ScalingRuntime>,
    route: &'static str,
    arrived_ms: u64,
    requested: OnceLock<String>,
    pending: AtomicBool,
    ambiguous: Mutex<Option<AmbiguousActivity>>,
}
impl Admission {
    fn end_pending(&self, terminal: bool) {
        if self.pending.swap(false, Ordering::Relaxed) {
            if terminal {
                self.runtime
                    .collection
                    .unassigned_pressure
                    .store(true, Ordering::Relaxed);
            }
            self.runtime
                .collection
                .unassigned_work
                .fetch_sub(1, Ordering::Relaxed);
        }
    }
}

pub(super) struct Binding {
    handle: OnceLock<RequestHandle>,
    admission: Option<Admission>,
    early_failure: Mutex<Option<Outcome>>,
    offer: OnceLock<PromptMeasure>,
}

impl Binding {
    pub(super) fn requested(&self, model: Option<&str>) {
        if let (Some(a), Some(model)) = (&self.admission, model) {
            a.requested.get_or_init(|| model.to_owned());
        }
    }

    pub(super) fn selected(&self, prefill: &dyn Worker, decode: &dyn Worker) {
        let Some(a) = &self.admission else { return };
        let mut ambiguous = a.ambiguous.lock();
        if ambiguous.is_some() {
            return;
        }
        let requested = a.requested.get().map(String::as_str);
        let owner = a.runtime.selected_owner(requested, prefill, decode);
        let scope = owner.and_then(|m| a.runtime.collection.scopes.get(m));
        if let Some(scope) = scope.filter(|scope| {
            self.handle
                .get()
                .is_none_or(|h| Arc::ptr_eq(&h.ingress, &scope.ingress))
        }) {
            self.handle.get_or_init(|| {
                let handle = scope.ingress.begin(a.route, a.arrived_ms);
                if let Some(measure) = self.offer.get() {
                    handle.offer(*measure);
                }
                if let Some(failure) = self.early_failure.lock().take() {
                    handle.outcome(failure);
                }
                handle
            });
        } else {
            let prior = self.handle.get();
            if let Some(handle) = prior {
                handle.indeterminate();
            }
            // A retry may select a different pool after an earlier owned
            // attempt. Include the first pool even on a model-less request.
            let affected = requested.or_else(|| {
                prior.and_then(|h| {
                    a.runtime
                        .collection
                        .scopes
                        .iter()
                        .find(|(_, scope)| Arc::ptr_eq(&h.ingress, &scope.ingress))
                        .map(|(model, _)| model.as_str())
                })
            });
            *ambiguous = Some(a.runtime.unowned_selection(affected, prefill, decode));
        }
        a.end_pending(false);
    }

    pub(super) fn current(&self) -> Option<&RequestHandle> {
        if self
            .admission
            .as_ref()
            .is_some_and(|a| a.ambiguous.lock().is_some())
        {
            return None;
        }
        self.handle.get()
    }

    pub(super) fn record_failure(&self, outcome: Outcome) {
        match self.current() {
            Some(handle) => handle.outcome(outcome),
            None => *self.early_failure.lock() = Some(outcome),
        }
    }

    pub(super) fn offer(&self, measure: impl FnOnce() -> PromptMeasure) {
        let offer = self.offer.get_or_init(measure);
        if let Some(handle) = self.current() {
            handle.offer(*offer);
        }
    }
}

/// Observe transport EOF/errors regardless of HTTP or application-level headers.
#[derive(Clone, Copy)]
struct BodyEnd;
impl ClassifyResponse for BodyEnd {
    type FailureClass = ();
    type ClassifyEos = Self;
    fn classify_response<B>(self, _: &http::Response<B>) -> ClassifiedResponse<(), Self> {
        ClassifiedResponse::RequiresEos(self)
    }
    fn classify_error<E: std::fmt::Display + 'static>(self, _: &E) {}
}
impl ClassifyEos for BodyEnd {
    type FailureClass = ();
    fn classify_eos(self, _: Option<&HeaderMap>) -> Result<(), ()> {
        Ok(())
    }
    fn classify_error<E: std::fmt::Display + 'static>(self, _: &E) {}
}

#[derive(Clone, Copy, Default)]
enum StreamState {
    #[default]
    Unary,
    Open,
    Complete,
    Opaque,
    Failed(Outcome),
}

#[derive(Default)]
struct LiveRequest {
    route: &'static str,
    started_ms: u64,
    last_output_ms: Option<u64>,
    violated: bool,
    offered: Option<PromptMeasure>,
    waiters: usize,
    stream: StreamState,
    failure: Option<Outcome>,
}

struct State {
    next_id: u64,
    live: HashMap<u64, LiveRequest>,
    window: IngressWindow,
    routes: RouteWindows,
}
impl State {
    fn windows(&mut self, route: &str) -> impl Iterator<Item = &mut IngressWindow> {
        std::iter::once(&mut self.window).chain(self.routes.get_mut(route))
    }
}

fn empty_routes(slo: SloSpec) -> RouteWindows {
    GENERATION_ROUTES
        .into_iter()
        .map(|route| (route, IngressWindow::empty(slo)))
        .collect()
}

pub struct Ingress {
    clock: Arc<dyn Clock>,
    slo: SloSpec,
    state: Mutex<State>,
}

impl Ingress {
    pub fn new(clock: Arc<dyn Clock>, slo: SloSpec) -> Arc<Self> {
        Arc::new(Self {
            clock,
            slo,
            state: Mutex::new(State {
                next_id: 0,
                live: HashMap::new(),
                window: IngressWindow::empty(slo),
                routes: empty_routes(slo),
            }),
        })
    }

    fn begin(self: &Arc<Self>, route: &'static str, started_ms: u64) -> RequestHandle {
        let mut state = self.state.lock();
        let id = state.next_id;
        state.next_id += 1;
        for window in state.windows(route) {
            window.arrivals += 1;
        }
        state.live.insert(
            id,
            LiveRequest {
                started_ms,
                route,
                ..Default::default()
            },
        );
        RequestHandle {
            ingress: self.clone(),
            id,
            route,
        }
    }

    /// Cut one interval with a single lock. A live request can start in one
    /// window and finish in another. Open stalls are gauges at the right edge.
    pub fn rotate(&self) -> IngressWindow {
        self.cut().1
    }

    pub(crate) fn cut(&self) -> (u64, IngressWindow, RouteWindows) {
        let mut state = self.state.lock();
        let now = self.clock.now_ms();
        let mut window = std::mem::replace(&mut state.window, IngressWindow::empty(self.slo));
        let mut routes = std::mem::replace(&mut state.routes, empty_routes(self.slo));
        for live in state.live.values() {
            for window in std::iter::once(&mut window).chain(routes.get_mut(live.route)) {
                window.queued_now += u64::from(live.waiters > 0);
                if matches!(
                    live.stream,
                    StreamState::Complete | StreamState::Failed(_) | StreamState::Opaque
                ) {
                    continue;
                }
                if let Some(last) = live.last_output_ms {
                    window.overdue_output_gap_now +=
                        u64::from(now.saturating_sub(last) > self.slo.itl_ms);
                } else {
                    window.overdue_first_output_now +=
                        u64::from(now.saturating_sub(live.started_ms) > self.slo.ttft_ms);
                }
            }
        }
        // The worker scrape can finish before the ingress cut. Carry both recent
        // non-text offers and older P-sends still in flight into the next cohort.
        state.window.prefill_offers.non_text_carry = window.prefill_offers.exact_requests > 0
            || window.prefill_offers.unknown_requests > 0
            || state.live.values().any(|r| {
                matches!(
                    r.offered,
                    Some(PromptMeasure::Tokens(_) | PromptMeasure::Unknown)
                )
            });
        for (route, closed) in &routes {
            state.routes.get_mut(route).expect("fixed route").live_start = closed.live_end();
        }
        state.window.live_start = state.live.len() as u64;
        debug_assert_eq!(window.live_end(), state.window.live_start);
        (now, window, routes)
    }

    pub async fn observe(self: &Arc<Self>, future: impl Future<Output = Response>) -> Response {
        let binding = Binding {
            handle: self.begin("", self.clock.now_ms()).into(),
            admission: None,
            early_failure: Default::default(),
            offer: OnceLock::new(),
        };
        let mut once = Some(future);
        let service = service_fn(move |_: Request<Body>| {
            let call = once.take().expect("one ingress service call");
            async move { Ok::<_, Infallible>(call.await) }
        });
        observe(binding, Request::new(Body::empty()), service).await
    }
}

pub(crate) async fn observe_routed(
    runtime: Arc<ScalingRuntime>,
    route: &'static str,
    request: Request<Body>,
    next: axum::middleware::Next,
) -> Response {
    let arrived_ms = runtime.collection.clock.now_ms();
    // Until physical dispatch, an in-flight request could belong to any
    // pool. A successful binding clears this gauge without latching pressure.
    runtime
        .collection
        .unassigned_work
        .fetch_add(1, Ordering::Relaxed);
    let binding = Binding {
        handle: OnceLock::new(),
        admission: Some(Admission {
            runtime,
            route,
            arrived_ms,
            requested: OnceLock::new(),
            pending: AtomicBool::new(true),
            ambiguous: Mutex::new(None),
        }),
        early_failure: Default::default(),
        offer: OnceLock::new(),
    };
    observe(binding, request, next).await
}

async fn observe<S>(binding: Binding, request: Request<Body>, next: S) -> Response
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    let binding = Arc::new(binding);
    let completion = Arc::new(Completion {
        binding: binding.clone(),
        finished: false.into(),
        status: 0.into(),
        remaining: u64::MAX.into(),
    });
    // Tower's body observer forwards data, trailers, size hints and stream
    // errors. Its cloned callbacks own the guard even before the first poll.
    let headers = completion.clone();
    let chunks = completion.clone();
    let eof = completion.clone();
    let error = completion;
    let service = Trace::new(next, SharedClassifier::new(BodyEnd))
        .make_span_with(|_: &Request<Body>| Span::none())
        .on_request(())
        .on_response(move |response: &Response, _: Duration, _: &Span| {
            // An ordinary unary reply has finished generating at headers.
            // Its body can still be live while the client consumes it.
            let eof = response.body().is_end_stream();
            if let Some(handle) = headers.binding.handle.get() {
                handle.update(|live| {
                    if matches!(live.stream, StreamState::Unary) {
                        live.stream = StreamState::Complete;
                    }
                });
            }
            headers
                .status
                .store(response.status().as_u16(), Ordering::Relaxed);
            headers.remaining.store(
                if eof {
                    0
                } else {
                    response.body().size_hint().exact().unwrap_or(u64::MAX)
                },
                Ordering::Relaxed,
            );
        })
        .on_body_chunk(move |bytes: &Bytes, _: Duration, _: &Span| {
            if chunks.remaining.load(Ordering::Relaxed) != u64::MAX {
                let _ = chunks
                    .remaining
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                        n.checked_sub(bytes.len() as u64)
                    });
            }
        })
        .on_eos(move |_: Option<&HeaderMap>, _: Duration, _: &Span| eof.finish(End::Eof))
        .on_failure(move |(): (), _: Duration, _: &Span| error.finish(End::Error));
    let Ok(response) = passive::scope(binding, service.oneshot(request)).await;
    response.map(Body::new)
}

#[derive(Clone)]
pub(crate) struct RequestHandle {
    route: &'static str,
    ingress: Arc<Ingress>,
    id: u64,
}

impl RequestHandle {
    fn update(&self, f: impl FnOnce(&mut LiveRequest)) {
        if let Some(live) = self.ingress.state.lock().live.get_mut(&self.id) {
            f(live);
        }
    }

    pub(crate) fn outcome(&self, value: Outcome) {
        self.update(|live| live.failure = Some(value));
    }
    pub(crate) fn now_ms(&self) -> u64 {
        self.ingress.clock.now_ms()
    }

    pub(crate) fn offer(&self, measure: PromptMeasure) {
        let mut state = self.ingress.state.lock();
        let Some(live) = state.live.get_mut(&self.id) else {
            return;
        };
        if live.offered.is_some() {
            return;
        }
        live.offered = Some(measure);
        for window in state.windows(self.route) {
            let offered = &mut window.prefill_offers;
            match measure {
                PromptMeasure::Tokens(n) => {
                    offered.exact_requests += 1;
                    offered.exact_prompt_tokens += n as u64;
                }
                PromptMeasure::PureText => offered.pure_text_requests += 1,
                PromptMeasure::Unknown => offered.unknown_requests += 1,
            }
        }
    }
    pub(crate) fn generated_output_at(&self, at: u64) {
        let mut state = self.ingress.state.lock();
        let Some(live) = state.live.get_mut(&self.id) else {
            return;
        };
        let previous = live.last_output_ms.unwrap_or(live.started_ms);
        let Some(elapsed) = at.checked_sub(previous) else {
            live.stream = StreamState::Opaque;
            return;
        };
        let first = live.last_output_ms.replace(at).is_none();
        let slo = self.ingress.slo;
        live.violated |= elapsed > if first { slo.ttft_ms } else { slo.itl_ms };
        for window in state.windows(self.route) {
            if first {
                &mut window.first_output
            } else {
                &mut window.output_gap
            }
            .record(elapsed);
        }
    }

    pub(crate) fn stream_started(&self) {
        self.update(|live| live.stream = StreamState::Open);
    }
    pub(crate) fn stream_error(&self, outcome: Outcome) {
        self.update(|live| live.stream = StreamState::Failed(outcome));
    }
    pub(crate) fn stream_completed(&self) {
        self.update(|live| {
            if matches!(live.stream, StreamState::Open | StreamState::Unary) {
                live.stream = StreamState::Complete;
            }
        });
    }
    pub(crate) fn indeterminate(&self) {
        self.update(|live| {
            if !matches!(live.stream, StreamState::Failed(_)) {
                live.stream = StreamState::Opaque;
            }
        });
    }

    fn finish(&self, status: u16, end: End) {
        let mut state = self.ingress.state.lock();
        let Some(live) = state.live.remove(&self.id) else {
            return;
        };
        let outcome = if status != 0 && !(200..300).contains(&status) {
            live.failure
                .unwrap_or_else(|| match StatusCode::from_u16(status) {
                    Ok(StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT) => {
                        Outcome::Timeout
                    }
                    _ => Outcome::OtherFailure,
                })
        } else if let StreamState::Failed(outcome) = live.stream {
            outcome
        } else {
            match end {
                End::Dropped => Outcome::Cancelled,
                End::Error => Outcome::OtherFailure,
                End::Eof => match live.stream {
                    StreamState::Open | StreamState::Opaque => Outcome::Indeterminate,
                    _ if live.violated => Outcome::Ok(SloVerdict::Violated),
                    _ if live.last_output_ms.is_some() => Outcome::Ok(SloVerdict::Met),
                    _ => Outcome::Ok(SloVerdict::Unobservable),
                },
            }
        };
        for window in state.windows(self.route) {
            window.outcomes.record(outcome);
        }
    }
}

enum End {
    Eof,
    Error,
    Dropped,
}

struct Completion {
    binding: Arc<Binding>,
    finished: AtomicBool,
    status: AtomicU16,
    remaining: AtomicU64,
}
impl Completion {
    fn finish(&self, end: End) {
        if self.finished.swap(true, Ordering::Relaxed) {
            return;
        }
        let binding = &self.binding;
        let status = self.status.load(Ordering::Relaxed);
        if let Some(pending) = &binding.admission {
            pending.end_pending(true);
            pending.ambiguous.lock().take();
        }
        if let Some(handle) = binding.handle.get() {
            handle.finish(status, end);
        } else if let Some(pending) = &binding.admission {
            let outcome = binding.early_failure.lock().or(match (status, end) {
                (408 | 504, _) => Some(Outcome::Timeout),
                (400..=599, _) | (_, End::Error) => Some(Outcome::OtherFailure),
                (_, End::Dropped) => Some(Outcome::Cancelled),
                _ => None,
            });
            if let Some(outcome) = outcome {
                pending.runtime.unattributed_outcome(pending.route, outcome);
            }
        }
    }
}
impl Drop for Completion {
    fn drop(&mut self) {
        // Hyper can use an exact size hint to finish without an extra EOF poll.
        let completed = *self.remaining.get_mut() == 0;
        self.finish(if completed { End::Eof } else { End::Dropped });
    }
}

pub(crate) enum WaitGuard {
    Bound(RequestHandle),
    Unbound(Arc<ScalingRuntime>, &'static str),
}
impl WaitGuard {
    fn new(handle: RequestHandle) -> Self {
        handle.update(|live| live.waiters += 1);
        Self::Bound(handle)
    }
}
impl Drop for WaitGuard {
    fn drop(&mut self) {
        match self {
            Self::Bound(h) => h.update(|live| live.waiters -= 1),
            Self::Unbound(runtime, route) => runtime.unattributed_wait(route, false),
        }
    }
}

impl Binding {
    pub(super) fn enqueued(&self) -> WaitGuard {
        if let Some(handle) = self.current() {
            return WaitGuard::new(handle.clone());
        }
        let pending = self.admission.as_ref().expect("a bound or routed request");
        pending.runtime.unattributed_wait(pending.route, true);
        WaitGuard::Unbound(pending.runtime.clone(), pending.route)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::scaling::contract::FakeClock;
    use axum::body::to_bytes;
    use futures::{future, stream};
    use http_body_util::BodyExt;

    #[tokio::test]
    async fn scaling_body_guard_holds_unpolled_bodies_and_finishes_exactly_once() {
        let clock = Arc::new(FakeClock::default());
        let ingress = Ingress::new(
            clock.clone(),
            SloSpec {
                ttft_ms: 8,
                itl_ms: 3,
            },
        );
        let body = Body::from_stream(stream::pending::<Result<Bytes, std::io::Error>>());
        let response = ingress
            .observe(async {
                passive::grpc_producer(true);
                Response::new(body)
            })
            .await;
        clock.advance(9);
        let window = ingress.rotate();
        assert_eq!(
            (
                window.arrivals,
                window.live_end(),
                window.overdue_first_output_now
            ),
            (1, 1, 1)
        );
        drop(response);
        let window = ingress.rotate();
        assert_eq!(
            (
                window.live_start,
                window.live_end(),
                window.outcomes.cancelled
            ),
            (1, 0, 1)
        );

        let response = ingress
            .observe(async {
                let producer = passive::grpc_producer(true);
                passive::prefill_tokens(9);
                passive::prefill_offer(|| None, &serde_json::json!({"prompt": "second offer"}));
                clock.advance(8);
                producer.output(producer.received(), || true);
                clock.advance(4);
                let closed = ingress.rotate();
                assert_eq!(closed.overdue_output_gap_now, 1);
                assert_eq!(closed.prefill_offers.requests(), 1);
                assert_eq!(closed.prefill_offers.exact_prompt_tokens, 9);
                producer.output(producer.received(), || true);
                producer.finished(true);
                let mut trailers = HeaderMap::new();
                trailers.insert("x-trailer", "kept".parse().unwrap());
                let body = Body::from("bytes").with_trailers(future::ready(Some(Ok(trailers))));
                Response::new(Body::new(body))
            })
            .await;
        let body = response.into_body().collect().await.unwrap();
        assert_eq!(body.trailers().unwrap()["x-trailer"], "kept");
        assert_eq!(body.to_bytes(), "bytes");
        let window = ingress.rotate();
        assert_eq!(window.outcomes.violated, 1);
        assert!(window.prefill_offers.non_text_carry);
        assert!(!ingress.rotate().prefill_offers.non_text_carry);
        assert_eq!(window.output_gap.over(), 1);
        assert_eq!(window.live_end(), 0);

        // A wire error remains a failure even if the upstream sent misleading
        // protocol headers. Polling the response forwards the original error.
        let response = ingress
            .observe(async {
                Response::builder()
                    .header("grpc-status", "0")
                    .body(Body::from_stream(stream::once(async {
                        Err::<Bytes, _>(std::io::Error::other("broken response"))
                    })))
                    .unwrap()
            })
            .await;
        assert!(to_bytes(response.into_body(), 1024).await.is_err());
        assert_eq!(ingress.rotate().outcomes.other_failure, 1);
    }

    #[tokio::test]
    async fn scaling_wait_occupancy_tracks_only_pending_futures_and_unwinds_on_drop() {
        let ingress = Ingress::new(Arc::new(FakeClock::default()), SloSpec::default());
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let mut call = Box::pin(ingress.observe(async {
            passive::program_wait(future::ready(Ok(()))).await.unwrap();
            assert_eq!(ingress.rotate().queued_now, 0);
            passive::program_wait(async {
                rx.await.unwrap();
                Ok(())
            })
            .await
            .unwrap();
            assert_eq!(ingress.rotate().queued_now, 0);
            Response::new(Body::empty())
        }));
        assert!(futures::poll!(&mut call).is_pending());
        assert_eq!(ingress.rotate().queued_now, 1);
        tx.send(()).unwrap();
        drop(call.await);
        assert_eq!(ingress.rotate().outcomes.unobservable, 1);
        let mut call = Box::pin(ingress.observe(async {
            let _ = passive::program_wait(future::pending::<Result<(), _>>()).await;
            unreachable!()
        }));
        assert!(futures::poll!(&mut call).is_pending());
        assert_eq!(ingress.rotate().queued_now, 1);
        drop(call);
        let w = ingress.rotate();
        assert_eq!(
            (w.live_end(), w.queued_now, w.outcomes.cancelled),
            (0, 0, 1)
        );
    }
}
