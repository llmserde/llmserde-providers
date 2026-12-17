//! Decode SSE event data into canonical [`ChatStreamChunk`] values.
//!
//! The [`StreamDecoder`] trait defines the interface for converting
//! SSE event payloads into stream chunks. [`GenericStreamDecoder`]
//! provides a blanket implementation for any provider that implements
//! [`FromProviderStreamEvent`].
//!
//! The decoder accepts raw `&str` data and optional event type, making it
//! compatible with any SSE parser (including llmserde's `SseAssembledEvent`)
//! without introducing a cyclic dependency back on `llmserde` itself:
//!
//! ```ignore
//! // With llmserde's SseAssembledEvent:
//! let chunk = decoder.decode_data(&event.data, event.event_type.as_deref())?;
//! ```

use crate::convert::{StreamTextSemantics, StreamToolCallSemantics};
use crate::stream::limits::{MAX_STREAM_CHOICES, MAX_STREAM_TOOL_CALLS};
use thiserror::Error;

use crate::convert::{ConvertError, FromProviderStreamEvent};
use crate::types::stream::StreamChoice;
use crate::types::ChatStreamChunk;
use crate::types::Role;

/// Errors that can occur during stream decoding.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StreamError {
    /// A tool index changed identity within one stream.
    #[error("tool call index {index} changed identity")]
    ConflictingToolIdentity {
        /// The conflicting index; provider-controlled identifiers are not echoed.
        index: u32,
    },
    /// Input arguments arrived without the protocol-required identified start.
    #[error("tool call index {index} has arguments without an identified start")]
    MissingToolStart {
        /// The orphaned content-block index.
        index: u32,
    },
    /// A previous decoding failure makes this stream unusable.
    #[error("stream previously failed; create a new decoder for a new stream")]
    PreviouslyFailed,
    /// Failed to deserialize the SSE data payload.
    #[error("JSON deserialization error: {0}")]
    Json(#[from] serde_json::Error),
    /// Provider conversion produced an error.
    #[error("stream conversion error: {0}")]
    Convert(#[from] ConvertError),
    /// A provider-supplied index exceeded the allocation ceiling.
    ///
    /// Indices arrive from the network and are used to size collections, so an
    /// unbounded value is a remote memory-exhaustion vector.
    #[error("provider {kind} index {index} exceeds the maximum of {max}")]
    IndexOutOfRange {
        /// What the index addressed, e.g. `"choice"` or `"tool call"`.
        kind: &'static str,
        /// The offending index as sent by the provider.
        index: u32,
        /// The configured ceiling.
        max: usize,
    },
}

/// Decode SSE event data into canonical stream chunks.
///
/// Implementations handle provider-specific event formats and termination
/// signals (e.g. `data: [DONE]` for OpenAI-compatible providers).
/// The API stays at `(data, event_type)` rather than depending directly on
/// `llmserde::SseAssembledEvent` so `llmserde-providers` remains dependency-free
/// from the core sanitizer crate.
pub trait StreamDecoder {
    /// Decode SSE event data into a stream chunk.
    ///
    /// # Arguments
    ///
    /// - `data`: The assembled SSE `data:` payload (multi-line data already
    ///   joined with `\n`).
    /// - `event_type`: The SSE `event:` field value, if present. Useful for
    ///   providers (e.g. Anthropic) that dispatch on event type.
    ///
    /// # Returns
    ///
    /// - `Ok(Some(chunk))` for data-bearing events
    /// - `Ok(None)` for events with no user-visible content
    ///   (pings, metadata, `[DONE]` terminators)
    /// - `Err` for deserialization or conversion failures
    fn decode_data(
        &mut self,
        data: &str,
        event_type: Option<&str>,
    ) -> Result<Option<ChatStreamChunk>, StreamError>;

    /// Whether the stream has been terminated.
    fn is_done(&self) -> bool;
}

/// Generic decoder that works with any [`FromProviderStreamEvent`] provider.
///
/// Handles the common `data: [DONE]` termination pattern (OpenAI convention)
/// and delegates deserialization + conversion to the provider trait.
///
/// # Type parameters
///
/// - `P`: A provider adapter implementing [`FromProviderStreamEvent`].
///
/// # Example
///
/// ```
/// use llmserde_providers::stream::GenericStreamDecoder;
/// use llmserde_providers::providers::openai::OpenAi;
///
/// let mut decoder = GenericStreamDecoder::<OpenAi>::new();
/// // Feed from SseAssembledEvent:
/// // let chunk = decoder.decode_data(&event.data, event.event_type.as_deref())?;
/// ```
pub struct GenericStreamDecoder<P: FromProviderStreamEvent> {
    done: bool,
    failed: bool,
    conversion_state: crate::convert::StreamConversionState,
    choice_snapshots: Vec<ChoiceSnapshot>,
    finished_choices: std::collections::BTreeMap<u32, bool>,
    _marker: std::marker::PhantomData<P>,
}

impl<P: FromProviderStreamEvent> GenericStreamDecoder<P> {
    /// Create a new decoder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            done: false,
            failed: false,
            conversion_state: Default::default(),
            choice_snapshots: Vec::new(),
            finished_choices: std::collections::BTreeMap::new(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Whether EOF can be accepted under this provider's completion contract.
    pub fn is_complete(&self) -> bool {
        !self.failed
            && (self.done
                || (P::finishes_at_eof()
                    && !self.finished_choices.is_empty()
                    && self.finished_choices.values().all(|finished| *finished)))
    }

    fn normalize_chunk(
        &mut self,
        mut chunk: ChatStreamChunk,
    ) -> Result<Option<ChatStreamChunk>, StreamError> {
        for choice in &mut chunk.choices {
            self.normalize_choice(choice)?;
        }

        chunk.choices.retain(|choice| {
            choice.finish_reason.is_some()
                || choice.delta.role.is_some()
                || choice.delta.content.is_some()
                || choice.delta.reasoning_content.is_some()
                || !choice.delta.tool_calls.is_empty()
                || !choice.delta.extra.is_empty()
                || !choice.extra.is_empty()
        });

        if chunk.choices.is_empty() && chunk.usage.is_none() && chunk.extra.is_empty() {
            Ok(None)
        } else {
            Ok(Some(chunk))
        }
    }

    fn normalize_choice(&mut self, choice: &mut StreamChoice) -> Result<(), StreamError> {
        let idx = choice.index as usize;
        if idx >= MAX_STREAM_CHOICES {
            return Err(StreamError::IndexOutOfRange {
                kind: "choice",
                index: choice.index,
                max: MAX_STREAM_CHOICES,
            });
        }
        if idx >= self.choice_snapshots.len() {
            self.choice_snapshots
                .resize_with(idx + 1, ChoiceSnapshot::default);
        }

        self.finished_choices
            .entry(choice.index)
            .and_modify(|finished| *finished |= choice.finish_reason.is_some())
            .or_insert(choice.finish_reason.is_some());
        let snapshot = &mut self.choice_snapshots[idx];

        normalize_role(&mut choice.delta.role, &mut snapshot.role);

        if let Some(content) = choice.delta.content.take() {
            choice.delta.content =
                normalize_text_field(&mut snapshot.content, content, P::text_semantics());
        }

        if let Some(reasoning) = choice.delta.reasoning_content.take() {
            choice.delta.reasoning_content =
                normalize_text_field(&mut snapshot.reasoning, reasoning, P::text_semantics());
        }

        // Providers that send whole tool calls per event number them from zero
        // within each event, so the incoming index says nothing about identity
        // across the stream. Renumber onto a stream-wide sequence before the
        // index-keyed merge below, which would otherwise concatenate the
        // arguments of two unrelated calls into one malformed JSON object.
        if P::tool_call_semantics() == StreamToolCallSemantics::Complete {
            for tool_call in &mut choice.delta.tool_calls {
                tool_call.index = u32::try_from(snapshot.tool_calls.len()).unwrap_or(u32::MAX);
                if snapshot.tool_calls.len() >= MAX_STREAM_TOOL_CALLS {
                    return Err(StreamError::IndexOutOfRange {
                        kind: "tool call",
                        index: tool_call.index,
                        max: MAX_STREAM_TOOL_CALLS,
                    });
                }
                snapshot.tool_calls.push(ToolCallSnapshot::default());
            }
        }

        let mut normalized_tool_calls = Vec::with_capacity(choice.delta.tool_calls.len());
        for mut tool_call in std::mem::take(&mut choice.delta.tool_calls) {
            let tool_idx = tool_call.index as usize;
            if tool_idx >= MAX_STREAM_TOOL_CALLS {
                return Err(StreamError::IndexOutOfRange {
                    kind: "tool call",
                    index: tool_call.index,
                    max: MAX_STREAM_TOOL_CALLS,
                });
            }
            if tool_idx >= snapshot.tool_calls.len() {
                snapshot
                    .tool_calls
                    .resize_with(tool_idx + 1, ToolCallSnapshot::default);
            }

            // Complete calls have separate positions even when emitted in
            // different frames. An ID reused by a later call would make the
            // result ambiguous, including a collision with a local fallback.
            if P::tool_call_semantics() == StreamToolCallSemantics::Complete
                && tool_call.id.is_some()
                && snapshot.tool_calls[..tool_idx]
                    .iter()
                    .any(|prior| prior.id == tool_call.id)
            {
                return Err(StreamError::ConflictingToolIdentity {
                    index: tool_call.index,
                });
            }
            let tool_snapshot = &mut snapshot.tool_calls[tool_idx];

            if let (Some(previous), Some(incoming)) = (&tool_snapshot.id, &tool_call.id) {
                if previous != incoming {
                    return Err(StreamError::ConflictingToolIdentity {
                        index: tool_call.index,
                    });
                }
            }
            if P::requires_tool_call_start()
                && tool_call
                    .function
                    .as_ref()
                    .is_some_and(|function| function.arguments.is_some())
                && tool_snapshot.id.as_deref().is_none_or(str::is_empty)
            {
                return Err(StreamError::MissingToolStart {
                    index: tool_call.index,
                });
            }

            if tool_call.id.as_ref() == tool_snapshot.id.as_ref() {
                tool_call.id = None;
            } else if let Some(id) = tool_call.id.clone() {
                tool_snapshot.id = Some(id);
            }

            if let Some(mut function) = tool_call.function.take() {
                if let Some(name) = function.name.take() {
                    if !tool_snapshot.name.is_empty() && tool_snapshot.name == name {
                        function.name = None;
                    } else {
                        tool_snapshot.name.clone_from(&name);
                        function.name = Some(name);
                    }
                }

                if let Some(arguments) = function.arguments.take() {
                    function.arguments = normalize_text_field(
                        &mut tool_snapshot.arguments,
                        arguments,
                        P::text_semantics(),
                    );
                }

                if function.name.is_some()
                    || function.arguments.is_some()
                    || !function.extra.is_empty()
                {
                    tool_call.function = Some(function);
                }
            }

            if tool_call.id.is_some() || tool_call.function.is_some() || !tool_call.extra.is_empty()
            {
                normalized_tool_calls.push(tool_call);
            }
        }

        choice.delta.tool_calls = normalized_tool_calls;

        Ok(())
    }
}

impl<P: FromProviderStreamEvent> Default for GenericStreamDecoder<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: FromProviderStreamEvent> std::fmt::Debug for GenericStreamDecoder<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenericStreamDecoder")
            .field("done", &self.done)
            .field("failed", &self.failed)
            .field("choice_snapshots", &self.choice_snapshots.len())
            .finish()
    }
}

impl<P: FromProviderStreamEvent> StreamDecoder for GenericStreamDecoder<P> {
    fn decode_data(
        &mut self,
        data: &str,
        _event_type: Option<&str>,
    ) -> Result<Option<ChatStreamChunk>, StreamError> {
        if self.failed {
            return Err(StreamError::PreviouslyFailed);
        }
        if self.done {
            return Ok(None);
        }

        // Skip empty data payloads.
        if data.is_empty() {
            return Ok(None);
        }

        // Check for OpenAI-convention stream terminator before deserializing.
        if P::uses_done_marker() && data == "[DONE]" {
            self.done = true;
            return Ok(None);
        }

        // Deserialize into provider-native event type.
        let raw = if P::captures_native_stream_event() {
            Some(
                serde_json::from_str::<serde_json::Value>(data)
                    .inspect_err(|_| self.failed = true)?,
            )
        } else {
            None
        };
        let native: P::Event = match &raw {
            Some(value) => serde_json::from_value(value.clone()),
            None => serde_json::from_str(data),
        }
        .inspect_err(|_| self.failed = true)?;

        let done = P::is_terminal_event(&native);
        let chunk =
            P::from_stream_event_with_state(native, raw.as_ref(), &mut self.conversion_state)
                .inspect_err(|_| self.failed = true)?;
        self.done = done;
        match chunk {
            Some(chunk) => self.normalize_chunk(chunk).inspect_err(|_| {
                self.failed = true;
            }),
            None => Ok(None),
        }
    }

    fn is_done(&self) -> bool {
        self.done
    }
}

#[derive(Debug, Default)]
struct ChoiceSnapshot {
    role: Option<Role>,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCallSnapshot>,
}

#[derive(Debug, Default)]
struct ToolCallSnapshot {
    id: Option<String>,
    name: String,
    arguments: String,
}

fn normalize_role(role: &mut Option<Role>, snapshot: &mut Option<Role>) {
    match role {
        Some(current) if snapshot.as_ref() == Some(current) => {
            *role = None;
        }
        Some(current) => {
            *snapshot = Some(current.clone());
        }
        None => {}
    }
}

/// Reduce an incoming text field to the increment it represents.
///
/// For [`StreamTextSemantics::Delta`] providers the value already *is* the
/// increment and is passed through untouched. The previous implementation
/// applied prefix-differencing to every provider, so a model emitting the same
/// token twice — `"ha"` then `"ha"` — had the second occurrence mistaken for a
/// repeated snapshot and dropped, yielding `"ha"` instead of `"haha"`.
fn normalize_text_field(
    snapshot: &mut String,
    incoming: String,
    semantics: StreamTextSemantics,
) -> Option<String> {
    if semantics == StreamTextSemantics::Delta {
        // Delta providers already supplied the increment. Retaining history here
        // grows decoder memory even when the consumer drops every chunk.
        return if incoming.is_empty() {
            None
        } else {
            Some(incoming)
        };
    }

    if !snapshot.is_empty() && incoming.starts_with(snapshot.as_str()) {
        let delta = incoming[snapshot.len()..].to_owned();
        *snapshot = incoming;
        if delta.is_empty() {
            None
        } else {
            Some(delta)
        }
    } else {
        snapshot.push_str(&incoming);
        Some(incoming)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::google::Google;
    use crate::types::stream::{ChatStreamChunk, StreamChoice, StreamDelta};
    use crate::types::Role;

    // A minimal test provider for unit testing the decoder.
    struct TestProvider;

    impl FromProviderStreamEvent for TestProvider {
        type Event = ChatStreamChunk;

        fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
            Ok(Some(event))
        }

        // This provider exists to exercise snapshot differencing, so it must
        // declare that contract rather than rely on the delta default.
        fn text_semantics() -> StreamTextSemantics {
            StreamTextSemantics::Snapshot
        }
    }

    /// A provider using the default delta semantics.
    struct DeltaProvider;

    impl FromProviderStreamEvent for DeltaProvider {
        type Event = ChatStreamChunk;

        fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
            Ok(Some(event))
        }
    }

    #[test]
    fn delta_providers_concatenate_repeated_text() {
        let mut decoder = GenericStreamDecoder::<DeltaProvider>::new();
        let mut seen = String::new();
        for text in ["ha", "ha"] {
            let chunk =
                ChatStreamChunk::new("test", vec![StreamChoice::new(0, StreamDelta::text(text))]);
            let json = serde_json::to_string(&chunk).unwrap();
            let decoded = decoder.decode_data(&json, None).unwrap().unwrap();
            seen.push_str(decoded.choices[0].delta.content.as_deref().unwrap_or(""));
        }
        assert_eq!(seen, "haha", "a repeated delta is not a repeated snapshot");
    }

    #[test]
    fn decodes_json_data() {
        let mut decoder = GenericStreamDecoder::<TestProvider>::new();
        let chunk = ChatStreamChunk {
            id: Some("id-1".into()),
            model: "test".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: Some(Role::Assistant),
                    content: Some("hello".into()),
                    tool_calls: vec![],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        };
        let json = serde_json::to_string(&chunk).unwrap();

        let result = decoder.decode_data(&json, None).unwrap();
        assert!(result.is_some());
        assert_eq!(
            result.unwrap().choices[0].delta.content.as_deref(),
            Some("hello")
        );
        assert!(!decoder.is_done());
    }

    #[test]
    fn done_terminates_stream() {
        let mut decoder = GenericStreamDecoder::<TestProvider>::new();

        let result = decoder.decode_data("[DONE]", None).unwrap();
        assert!(result.is_none());
        assert!(decoder.is_done());

        // Subsequent data is ignored.
        let result2 = decoder
            .decode_data(
                "{\"id\":\"x\",\"model\":\"m\",\"choices\":[],\"usage\":null}",
                None,
            )
            .unwrap();
        assert!(result2.is_none());
    }

    #[test]
    fn empty_data_skipped() {
        let mut decoder = GenericStreamDecoder::<TestProvider>::new();
        let result = decoder.decode_data("", Some("ping")).unwrap();
        assert!(result.is_none());
        assert!(!decoder.is_done());
    }

    #[test]
    fn invalid_json_returns_error() {
        let mut decoder = GenericStreamDecoder::<TestProvider>::new();
        let result = decoder.decode_data("{invalid json}", None);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), StreamError::Json(_)));
    }

    #[test]
    fn event_type_passed_through() {
        // Covers only that the API accepts an event_type. Provider-specific
        // dispatch (Anthropic, for one) is tested at the provider level.
        let mut decoder = GenericStreamDecoder::<TestProvider>::new();
        let chunk = ChatStreamChunk {
            id: None,
            model: "test".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: None,
                    content: Some("ping".into()),
                    tool_calls: vec![],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        };
        let json = serde_json::to_string(&chunk).unwrap();

        let result = decoder
            .decode_data(&json, Some("content_block_delta"))
            .unwrap();
        assert!(result.is_some());
    }

    #[test]
    fn normalizes_snapshot_text_to_delta() {
        let mut decoder = GenericStreamDecoder::<TestProvider>::new();

        let first = ChatStreamChunk {
            id: Some("id-1".into()),
            model: "test".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: Some(Role::Assistant),
                    content: Some("Hello".into()),
                    tool_calls: vec![],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        };
        let second = ChatStreamChunk {
            id: Some("id-1".into()),
            model: "test".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: Some(Role::Assistant),
                    content: Some("Hello world".into()),
                    tool_calls: vec![],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        };

        let first_json = serde_json::to_string(&first).unwrap();
        let second_json = serde_json::to_string(&second).unwrap();

        let first_chunk = decoder.decode_data(&first_json, None).unwrap().unwrap();
        let second_chunk = decoder.decode_data(&second_json, None).unwrap().unwrap();

        assert_eq!(
            first_chunk.choices[0].delta.content.as_deref(),
            Some("Hello")
        );
        assert_eq!(first_chunk.choices[0].delta.role, Some(Role::Assistant));
        assert_eq!(
            second_chunk.choices[0].delta.content.as_deref(),
            Some(" world")
        );
        assert_eq!(second_chunk.choices[0].delta.role, None);
    }

    #[test]
    fn google_deltas_are_concatenated_not_differenced() {
        // The adapter declared `Snapshot`, so the decoder differenced each
        // chunk against the last and dropped any that matched it. A model
        // emitting the same token twice -- "ha", "ha" -- returned "ha".
        let mut decoder = GenericStreamDecoder::<Google>::new();
        let mut joined = String::new();

        for text in ["ha", "ha"] {
            let chunk = serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": null
                }],
                "modelVersion": "gemini-2.5-pro"
            });
            let decoded = decoder
                .decode_data(&chunk.to_string(), None)
                .unwrap()
                .expect("a text chunk is user-visible content");
            joined.push_str(decoded.choices[0].delta.content.as_deref().unwrap_or(""));
        }

        assert_eq!(
            joined, "haha",
            "a repeated delta is not a repeated snapshot"
        );
    }

    #[test]
    fn google_first_chunk_carries_the_role_and_later_ones_do_not() {
        let mut decoder = GenericStreamDecoder::<Google>::new();

        let chunk = |text: &str| {
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": null
                }],
                "modelVersion": "gemini-2.5-pro"
            })
            .to_string()
        };

        let first = decoder.decode_data(&chunk("Hello"), None).unwrap().unwrap();
        let second = decoder
            .decode_data(&chunk(" world"), None)
            .unwrap()
            .unwrap();

        assert_eq!(first.choices[0].delta.content.as_deref(), Some("Hello"));
        assert_eq!(first.choices[0].delta.role, Some(Role::Assistant));
        assert_eq!(second.choices[0].delta.content.as_deref(), Some(" world"));
        assert_eq!(second.choices[0].delta.role, None);
    }

    #[test]
    fn whole_tool_calls_from_separate_events_stay_separate() {
        use crate::providers::ollama::OllamaChat;
        use crate::stream::StreamAccumulator;

        // Ollama sends each tool call complete, in its own NDJSON line, both
        // numbered 0 because the index is positional within the line. Merging
        // by index -- correct for OpenAI's fragmented deltas -- would splice
        // them into one call with the arguments `{"city":"Tokyo"}{"city":"Osaka"}`.
        let mut decoder = GenericStreamDecoder::<OllamaChat>::new();
        let mut accumulator = StreamAccumulator::new();

        for city in ["Tokyo", "Osaka"] {
            let line = serde_json::json!({
                "model": "llama3.2",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        { "function": { "name": "get_weather", "arguments": { "city": city } } }
                    ]
                },
                "done": false
            });
            let chunk = decoder
                .decode_data(&line.to_string(), None)
                .unwrap()
                .expect("a tool call is user-visible content");
            accumulator.push(&chunk);
        }

        let calls = &accumulator.finish().choices[0].message.tool_calls;
        assert_eq!(calls.len(), 2, "two calls arrived, two must survive");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Tokyo"}"#);
        assert_eq!(calls[1].function.arguments, r#"{"city":"Osaka"}"#);
    }
}

#[cfg(test)]
mod retained_state_regression {
    use super::*;
    use crate::providers::openai::OpenAi;

    #[test]
    fn delta_decoder_does_not_retain_text_reasoning_or_arguments() {
        let mut decoder = GenericStreamDecoder::<OpenAi>::new();
        let mut emitted = 0;
        for _ in 0..256 {
            let frame = serde_json::json!({"model":"audit","choices":[{"index":0,"delta":{
                "content":"x".repeat(4096),"reasoning_content":"y".repeat(4096),
                "tool_calls":[{"index":0,"id":"call_1","function":{"name":"test","arguments":"z".repeat(4096)}}]
            }}]}).to_string();
            let chunk = decoder.decode_data(&frame, None).unwrap().unwrap();
            emitted += chunk.choices[0].delta.content.as_ref().unwrap().len();
            assert_eq!(
                chunk.choices[0]
                    .delta
                    .reasoning_content
                    .as_ref()
                    .unwrap()
                    .len(),
                4096
            );
            assert_eq!(
                chunk.choices[0].delta.tool_calls[0]
                    .function
                    .as_ref()
                    .unwrap()
                    .arguments
                    .as_ref()
                    .unwrap()
                    .len(),
                4096
            );
        }
        assert_eq!(emitted, 256 * 4096);
        let state = &decoder.choice_snapshots[0];
        assert!(state.content.is_empty());
        assert!(state.reasoning.is_empty());
        assert!(state.tool_calls[0].arguments.is_empty());
    }
}
