//! Measurements extracted from existing request fields and complete upstream SSE events.

use super::{contract::Outcome, ingress::RequestHandle};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde_json::Value;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PromptMeasure {
    Tokens(usize),
    Bytes(usize),
    Unknown,
}

fn token_count(value: &Value) -> Option<usize> {
    fn flat(ids: &[Value]) -> Option<usize> {
        (!ids.is_empty()
            && ids
                .iter()
                .all(|id| id.as_u64().is_some_and(|n| u32::try_from(n).is_ok())))
        .then_some(ids.len())
    }
    let ids = value.as_array()?;
    if ids.first()?.is_array() {
        ids.iter().map(|v| flat(v.as_array()?)).sum()
    } else {
        flat(ids)
    }
}

fn content_bytes(content: &Value) -> Option<usize> {
    if let Some(s) = content.as_str() {
        return Some(s.len());
    }
    content
        .as_array()?
        .iter()
        .map(|part| match part.get("type")?.as_str()? {
            "text" | "input_text" | "output_text" => Some(part.get("text")?.as_str()?.len()),
            _ => None,
        })
        .sum()
}

pub(crate) fn prompt_measure(request: &Value) -> PromptMeasure {
    for key in ["prompt_embeds", "multi_modal_data"] {
        if request.get(key).is_some_and(|v| !v.is_null()) {
            return PromptMeasure::Unknown;
        }
    }
    for key in ["token_ids", "input_ids", "prompt"] {
        if let Some(count) = request.get(key).and_then(token_count) {
            return PromptMeasure::Tokens(count);
        }
    }
    let bytes = if let Some(prompt) = request.get("prompt").or_else(|| request.get("text")) {
        prompt.as_str().map(str::len).or_else(|| {
            prompt
                .as_array()
                .filter(|batch| !batch.is_empty())?
                .iter()
                .map(|s| s.as_str().map(str::len))
                .sum()
        })
    } else if let Some(input) = request.get("input").and_then(Value::as_str) {
        Some(input.len())
    } else {
        request
            .get("messages")
            .or_else(|| request.get("input"))
            .and_then(Value::as_array)
            .filter(|messages| !messages.is_empty())
            .and_then(|messages| {
                messages
                    .iter()
                    .map(|message| content_bytes(message.get("content")?))
                    .sum()
            })
    };
    bytes.map_or(PromptMeasure::Unknown, PromptMeasure::Bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameEvent {
    Output,
    Completed,
    Failed,
    Opaque,
}

/// Only complete application events can prove generation or a terminal state.
/// Comments, usage, role-only deltas, and finish metadata do not prove output.
fn frame_events(frame: &[u8], echo: bool, mut emit: impl FnMut(FrameEvent)) {
    let mut data = Vec::new();
    let mut event_name = None;
    for line in frame.split(|&byte| matches!(byte, b'\n' | b'\r')) {
        if let Some(field) = line.strip_prefix(b"data:") {
            if !data.is_empty() {
                data.push(b'\n');
            }
            data.extend_from_slice(field.strip_prefix(b" ").unwrap_or(field));
        } else if let Some(field) = line.strip_prefix(b"event:") {
            event_name = Some(field.trim_ascii());
        }
    }
    if event_name == Some(b"error".as_slice()) {
        emit(FrameEvent::Failed);
        return;
    }
    if data.is_empty() {
        return;
    }
    if data.trim_ascii() == b"[DONE]" {
        emit(FrameEvent::Completed);
        return;
    }
    let Ok(value) = serde_json::from_slice::<Value>(&data) else {
        emit(FrameEvent::Opaque);
        return;
    };
    let kind = value.get("type").and_then(Value::as_str);
    let choices = value
        .get("choices")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    if value.get("error").is_some_and(|error| !error.is_null())
        || matches!(
            kind,
            Some("error" | "response.failed" | "response.incomplete")
        )
        || choices.iter().any(|c| {
            matches!(
                c.get("finish_reason").and_then(Value::as_str),
                Some("abort" | "error")
            )
        })
    {
        emit(FrameEvent::Failed);
        return;
    }
    let text = |v: Option<&Value>| v.and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    if !echo
        && (choices.iter().any(|choice| {
            text(choice.get("text"))
                || text(choice.pointer("/delta/content"))
                || text(choice.pointer("/delta/reasoning_content"))
                || text(choice.pointer("/delta/reasoning"))
                || choice
                    .get("token_ids")
                    .and_then(Value::as_array)
                    .is_some_and(|ids| !ids.is_empty())
                || choice
                    .pointer("/delta/tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|calls| {
                        calls
                            .iter()
                            .any(|call| text(call.pointer("/function/arguments")))
                    })
        }) || (matches!(
            kind,
            Some(
                "response.output_text.delta"
                    | "response.function_call_arguments.delta"
                    | "response.reasoning_text.delta"
            )
        ) && text(value.get("delta"))))
    {
        emit(FrameEvent::Output);
    }
    if kind == Some("response.completed") {
        emit(FrameEvent::Completed);
    }
}

impl FrameEvent {
    pub(crate) fn record(self, handle: &RequestHandle, at: u64) {
        match self {
            Self::Output => handle.generated_output_at(at),
            Self::Completed => handle.stream_completed(),
            Self::Failed => handle.stream_error(Outcome::OtherFailure),
            Self::Opaque => handle.indeterminate(),
        }
    }
}

/// Frame the observation copy with the same CR/LF rules as the existing SSE
/// rewriter. Reaching the bound loses visibility without buffering the relay.
pub(crate) struct DecodeFrameTap<F> {
    pub(crate) handle: RequestHandle,
    frame_end: F,
    frame: Vec<u8>,
    first: bool,
    stopped: bool,
    echo: bool,
}

impl<F: FnMut(&[u8]) -> Option<usize>> DecodeFrameTap<F> {
    pub(crate) fn new(handle: RequestHandle, echo: bool, frame_end: F) -> Self {
        Self {
            handle,
            frame_end,
            frame: Vec::new(),
            first: true,
            stopped: false,
            echo,
        }
    }

    pub(crate) fn observe(&mut self, mut bytes: &[u8], mut emit: impl FnMut(FrameEvent)) {
        const MAX_FRAME_BYTES: usize = 1024 * 1024;
        while !self.stopped && !bytes.is_empty() {
            let budget = MAX_FRAME_BYTES - self.frame.len();
            let available = &bytes[..bytes.len().min(budget + 1)];
            let end = (self.frame_end)(available);
            let used = end.unwrap_or(available.len());
            if used > budget {
                self.stopped = true;
                self.frame.clear();
                emit(FrameEvent::Opaque);
                return;
            }
            self.frame.extend_from_slice(&bytes[..used]);
            bytes = &bytes[used..];
            if end.is_some() {
                let frame = if std::mem::take(&mut self.first) {
                    self.frame
                        .strip_prefix(b"\xef\xbb\xbf")
                        .unwrap_or(&self.frame)
                } else {
                    &self.frame
                };
                frame_events(frame, self.echo, |event| {
                    if event != FrameEvent::Output {
                        self.stopped = true;
                    }
                    emit(event);
                });
                self.frame.clear();
            }
        }
    }

    pub(crate) fn attach<S, E>(mut self, stream: S) -> impl Stream<Item = Result<Bytes, E>>
    where
        S: Stream<Item = Result<Bytes, E>>,
    {
        let handle = self.handle.clone();
        stream.inspect(move |item| {
            if let Ok(bytes) = item {
                let at = handle.now_ms();
                self.observe(bytes, |event| event.record(&handle, at));
            }
        })
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prompt_accounting_uses_ids_or_utf8_without_serialization() {
        for (prompt, expected) in [
            (json!({"prompt":[[1, 2], [3]]}), PromptMeasure::Tokens(3)),
            (json!({"prompt":["雪", "a"]}), PromptMeasure::Bytes(4)),
            (
                json!({"messages":[{"role":"user","content":[{"type":"text","text":"雪"}]}]}),
                PromptMeasure::Bytes(3),
            ),
            (
                json!({"messages":[{"content":[{"type":"image_url","image_url":"secret"}]}]}),
                PromptMeasure::Unknown,
            ),
            (json!({"prompt":[1, -1]}), PromptMeasure::Unknown),
            (json!({"prompt":[]}), PromptMeasure::Unknown),
            (
                json!({"input_ids":[1,2],"multi_modal_data":{}}),
                PromptMeasure::Unknown,
            ),
        ] {
            assert_eq!(prompt_measure(&prompt), expected);
        }
    }
}
