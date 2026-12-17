//! Reassemble streaming [`ChatStreamChunk`] deltas into a complete
//! [`ChatResponse`].
//!
//! # Example
//!
//! ```
//! use llmserde_providers::stream::StreamAccumulator;
//! use llmserde_providers::types::{
//!     ChatStreamChunk, FinishReason, Role, StreamChoice, StreamDelta,
//! };
//!
//! let mut acc = StreamAccumulator::new();
//!
//! // First chunk: role + partial text.
//! // Streaming types are `#[non_exhaustive]`, so build them with the
//! // constructors and assign the optional fields you need.
//! let mut delta = StreamDelta::text("Hello");
//! delta.role = Some(Role::Assistant);
//!
//! let mut chunk = ChatStreamChunk::new("gpt-4o", vec![StreamChoice::new(0, delta)]);
//! chunk.id = Some("chatcmpl-123".into());
//! acc.push(&chunk);
//!
//! assert_eq!(acc.current_text(), "Hello");
//! assert!(!acc.is_complete());
//!
//! // Second chunk: more text + finish
//! let mut choice = StreamChoice::new(0, StreamDelta::text(" world!"));
//! choice.finish_reason = Some(FinishReason::Stop);
//!
//! let mut chunk = ChatStreamChunk::new("gpt-4o", vec![choice]);
//! chunk.id = Some("chatcmpl-123".into());
//! acc.push(&chunk);
//!
//! assert!(acc.is_complete());
//! let response = acc.finish();
//! assert_eq!(response.choices[0].message.content.to_string(), "Hello world!");
//! ```

use crate::stream::limits::{MAX_STREAM_CHOICES, MAX_STREAM_TOOL_CALLS};
use crate::stream::reasoning_details::ReasoningDetails;
use crate::types::message::{Content, Message, Role};
use crate::types::response::{ChatResponse, Choice, FinishReason};
use crate::types::stream::{ChatStreamChunk, StreamChoice};
use crate::types::tool::{FunctionCall, ToolCall, ToolType};
use crate::types::usage::TokenUsage;

/// Reassembles a sequence of [`ChatStreamChunk`] deltas into a complete
/// [`ChatResponse`].
///
/// Feed chunks via [`push`](Self::push), inspect intermediate state with
/// [`current_text`](Self::current_text) and
/// [`current_reasoning`](Self::current_reasoning), and call
/// [`finish`](Self::finish) to produce the final response.
#[derive(Clone, Debug, Default)]
pub struct StreamAccumulator {
    id: Option<String>,
    model: String,
    choices: Vec<ChoiceBuilder>,
    usage: Option<TokenUsage>,
}

/// Per-choice accumulation state.
#[derive(Clone, Debug, Default)]
struct ChoiceBuilder {
    occupied: bool,
    role: Option<Role>,
    text: String,
    reasoning: String,
    refusal: Option<Option<String>>,
    encrypted_content: EncryptedContent,
    reasoning_details: ReasoningDetails,
    #[cfg(feature = "anthropic")]
    native_anthropic: Option<crate::providers::anthropic::AnthropicStreamContent>,
    #[cfg(feature = "google")]
    google_parts: Vec<serde_json::Value>,
    tool_builders: Vec<ToolCallBuilder>,
    #[cfg(feature = "ollama")]
    ollama_native_tool_ids: Vec<serde_json::Value>,
    finish_reason: Option<FinishReason>,
}

// Qwen4-Max Chat emits one complete opaque string, separate from the
// reasoning summary. Never concatenate, decode or choose between values.
// https://www.alibabacloud.com/help/en/model-studio/cot-summary
#[derive(Clone, Debug, Default)]
enum EncryptedContent {
    #[default]
    Missing,
    Complete(String),
    Invalid,
}

impl EncryptedContent {
    fn observe(&mut self, incoming: &serde_json::Value) {
        match incoming {
            serde_json::Value::Null => {}
            serde_json::Value::String(value) => match self {
                Self::Missing => *self = Self::Complete(value.clone()),
                Self::Complete(previous) if previous == value => {}
                _ => *self = Self::Invalid,
            },
            _ => *self = Self::Invalid,
        }
    }
}

/// Per-tool-call accumulation state.
#[derive(Clone, Debug, Default)]
struct ToolCallBuilder {
    occupied: bool,
    id: Option<String>,
    name: String,
    arguments: String,
}

impl StreamAccumulator {
    /// Create a new, empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Incorporate a streaming chunk into the accumulated state.
    pub fn push(&mut self, chunk: &ChatStreamChunk) {
        // Capture id and model from the first chunk that provides them.
        if self.id.is_none() {
            if let Some(ref id) = chunk.id {
                self.id = Some(id.clone());
            }
        }
        if self.model.is_empty() {
            self.model.clone_from(&chunk.model);
        }

        // Merge usage field-wise so cumulative providers like Anthropic do not
        // lose prompt-token counts when later events report explicit zeros.
        if let Some(ref usage) = chunk.usage {
            merge_usage(&mut self.usage, usage);
        }

        for sc in &chunk.choices {
            self.push_choice(sc);
        }
    }

    fn push_choice(&mut self, sc: &StreamChoice) {
        let idx = sc.index as usize;

        // The index arrives from the provider and sizes this vector, so an
        // unbounded value is a remote memory-exhaustion vector. `push` cannot
        // report an error, so out-of-range choices are dropped; use
        // `GenericStreamDecoder`, which rejects them with
        // `StreamError::IndexOutOfRange`, if you need to observe them.
        if idx >= MAX_STREAM_CHOICES {
            return;
        }

        // Grow choices vec if needed.
        if idx >= self.choices.len() {
            self.choices.resize_with(idx + 1, ChoiceBuilder::default);
        }

        let cb = &mut self.choices[idx];
        cb.occupied = true;

        // Role: first non-None wins.
        if cb.role.is_none() {
            if let Some(ref role) = sc.delta.role {
                cb.role = Some(role.clone());
            }
        }

        if let Some(value) = sc.delta.extra.get("encrypted_content") {
            cb.encrypted_content.observe(value);
        }
        if let Some(value) = sc.delta.extra.get("reasoning_details") {
            cb.reasoning_details.observe(value);
        }
        if let Some(refusal) = sc.delta.extra.get("refusal") {
            if let Some(text) = refusal.as_str() {
                cb.refusal
                    .get_or_insert(None)
                    .get_or_insert_with(String::new)
                    .push_str(text);
            } else if refusal.is_null() && cb.refusal.is_none() {
                cb.refusal = Some(None);
            }
        }
        #[cfg(feature = "anthropic")]
        if let Some(event) = sc.delta.extra.get("anthropic_event") {
            cb.native_anthropic
                .get_or_insert_with(Default::default)
                .push(event);
        }

        #[cfg(feature = "google")]
        if let Some(serde_json::Value::Array(parts)) =
            sc.delta.extra.get(crate::providers::google::GOOGLE_PARTS)
        {
            cb.google_parts.extend_from_slice(parts);
        }

        // Content text: concatenate.
        if let Some(ref content) = sc.delta.content {
            cb.text.push_str(content);
        }

        // Reasoning content: concatenate.
        if let Some(ref reasoning) = sc.delta.reasoning_content {
            cb.reasoning.push_str(reasoning);
        }

        // Finish reason: first non-None wins.
        if cb.finish_reason.is_none() {
            if let Some(ref fr) = sc.finish_reason {
                cb.finish_reason = Some(fr.clone());
            }
        }

        // Tool call deltas.
        for tcd in &sc.delta.tool_calls {
            let tidx = tcd.index as usize;
            if tidx >= MAX_STREAM_TOOL_CALLS {
                continue;
            }
            if tidx >= cb.tool_builders.len() {
                cb.tool_builders
                    .resize_with(tidx + 1, ToolCallBuilder::default);
            }
            let tb = &mut cb.tool_builders[tidx];
            tb.occupied = true;

            if tb.id.is_none() {
                if let Some(ref id) = tcd.id {
                    #[cfg(feature = "ollama")]
                    if tcd
                        .extra
                        .get(crate::providers::ollama::NATIVE_ID_MARKER)
                        .and_then(serde_json::Value::as_bool)
                        == Some(true)
                    {
                        cb.ollama_native_tool_ids.push(id.clone().into());
                    }
                    tb.id = Some(id.clone());
                }
            }
            if let Some(ref func) = tcd.function {
                if let Some(ref name) = func.name {
                    if tb.name.is_empty() {
                        tb.name.clone_from(name);
                    }
                }
                if let Some(ref args) = func.arguments {
                    tb.arguments.push_str(args);
                }
            }
        }
    }

    /// The accumulated text content for choice 0.
    ///
    /// Returns an empty string if no text has been received.
    #[must_use]
    pub fn current_text(&self) -> &str {
        self.choices.first().map(|c| c.text.as_str()).unwrap_or("")
    }

    /// The accumulated reasoning content for choice 0, if any.
    #[must_use]
    pub fn current_reasoning(&self) -> Option<&str> {
        self.choices.first().and_then(|c| {
            if c.reasoning.is_empty() {
                None
            } else {
                Some(c.reasoning.as_str())
            }
        })
    }

    /// Whether this choice received conflicting `encrypted_content` strings
    /// or a non-null value of the wrong type. Check before consuming the
    /// accumulator when continuing an encrypted Chat turn. Such a choice
    /// omits the field from the assembled message. Missing or null values
    /// alone are not conflicts and do not establish successful completion.
    #[must_use]
    pub fn has_invalid_encrypted_content(&self, choice_index: u32) -> bool {
        self.choices
            .get(choice_index as usize)
            .is_some_and(|cb| matches!(cb.encrypted_content, EncryptedContent::Invalid))
    }

    /// Whether a malformed OpenRouter Chat `reasoning_details` array or
    /// block caused this choice to omit the entire sequence. Check before
    /// consuming the accumulator. Valid blocks are in the assembled
    /// `message.extra["reasoning_details"]`. A snapshot can still be partial.
    /// This does not verify signatures, opaque data or stream completion.
    #[must_use]
    pub fn has_invalid_reasoning_details(&self, choice_index: u32) -> bool {
        self.choices
            .get(choice_index as usize)
            .is_some_and(|cb| matches!(cb.reasoning_details, ReasoningDetails::Invalid))
    }

    /// Whether a `finish_reason` has been seen for any observed choice.
    ///
    /// This does not mean every choice completed, that a provider terminal
    /// event was observed, or that the finished choice represents application
    /// success. Inspect the assembled choices and provider lifecycle evidence
    /// for those stronger questions.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.choices.iter().any(|c| c.finish_reason.is_some())
    }

    /// Return a full assembled snapshot without consuming the accumulator.
    #[must_use]
    pub fn snapshot(&self) -> ChatResponse {
        self.clone().finish()
    }

    /// Consume the accumulator and produce the assembled [`ChatResponse`].
    #[must_use]
    pub fn finish(self) -> ChatResponse {
        let choices = self
            .choices
            .into_iter()
            .enumerate()
            .filter(|(_, cb)| cb.occupied)
            .map(|(i, cb)| {
                let tool_calls: Vec<ToolCall> = cb
                    .tool_builders
                    .into_iter()
                    .filter(|tool| tool.occupied)
                    .map(|tb| ToolCall {
                        id: tb.id.unwrap_or_default(),
                        r#type: ToolType::Function,
                        function: FunctionCall {
                            name: tb.name,
                            arguments: tb.arguments,
                        },
                    })
                    .collect();

                let reasoning_content = if cb.reasoning.is_empty() {
                    None
                } else {
                    Some(cb.reasoning)
                };

                #[cfg(feature = "anthropic")]
                let mut extra = cb
                    .native_anthropic
                    .map(|native| native.finish())
                    .unwrap_or_default();
                #[cfg(not(feature = "anthropic"))]
                let mut extra = serde_json::Map::new();
                #[cfg(feature = "google")]
                crate::providers::google::save_google_parts(
                    &mut extra,
                    cb.google_parts,
                    &tool_calls,
                    cb.finish_reason == Some(FinishReason::Stop),
                );
                if let EncryptedContent::Complete(value) = cb.encrypted_content {
                    extra.insert("encrypted_content".into(), serde_json::Value::String(value));
                }
                let mut content = Content::Text(cb.text);
                if let ReasoningDetails::Present(blocks) = cb.reasoning_details {
                    extra.insert("reasoning_details".into(), serde_json::Value::Array(blocks));
                    // Tool-only OpenRouter assistant turns use null content.
                    if !tool_calls.is_empty()
                        && matches!(&content, Content::Text(t) if t.is_empty())
                    {
                        content = Content::None;
                    }
                }
                if let Some(refusal) = cb.refusal {
                    extra.insert(
                        "refusal".into(),
                        refusal.map_or(serde_json::Value::Null, serde_json::Value::String),
                    );
                }
                #[cfg(feature = "ollama")]
                if !cb.ollama_native_tool_ids.is_empty() {
                    extra.insert(
                        crate::providers::ollama::NATIVE_IDS.into(),
                        cb.ollama_native_tool_ids.into(),
                    );
                }
                Choice {
                    index: i as u32,
                    message: Message {
                        role: cb.role.unwrap_or(Role::Assistant),
                        content,
                        name: None,
                        tool_calls,
                        tool_call_id: None,
                        reasoning_content: reasoning_content.clone(),
                        cache_control: None,
                        extra,
                    },
                    finish_reason: cb.finish_reason,
                    reasoning_content,
                    ..Default::default()
                }
            })
            .collect();

        ChatResponse {
            id: self.id,
            model: self.model,
            choices,
            usage: self.usage,
            extra: serde_json::Map::new(),
            ..Default::default()
        }
    }
}

fn merge_usage(slot: &mut Option<TokenUsage>, incoming: &TokenUsage) {
    match slot {
        None => {
            *slot = Some(incoming.clone());
        }
        Some(current) => {
            current.prompt_tokens =
                merge_cumulative_counter(current.prompt_tokens, incoming.prompt_tokens);
            current.completion_tokens =
                merge_cumulative_counter(current.completion_tokens, incoming.completion_tokens);
            current.total_tokens = current.total_tokens.max(incoming.total_tokens).max(
                current
                    .prompt_tokens
                    .saturating_add(current.completion_tokens),
            );

            for (key, value) in &incoming.extra {
                current.extra.insert(key.clone(), value.clone());
            }
        }
    }
}

fn merge_cumulative_counter(existing: u32, incoming: u32) -> u32 {
    if incoming == 0 {
        existing
    } else {
        existing.max(incoming)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::stream::{
        StreamChoice, StreamDelta, StreamFunctionDelta, StreamToolCallDelta,
    };
    use crate::types::{ChatStreamChunk, FinishReason, Role};

    fn text_chunk(index: u32, content: &str) -> ChatStreamChunk {
        ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
            choices: vec![StreamChoice {
                index,
                delta: StreamDelta {
                    role: None,
                    content: Some(content.into()),
                    tool_calls: vec![],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        }
    }

    #[test]
    fn accumulates_text_across_chunks() {
        let mut acc = StreamAccumulator::new();
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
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
        });
        acc.push(&text_chunk(0, " world"));
        acc.push(&text_chunk(0, "!"));

        assert_eq!(acc.current_text(), "Hello world!");
        assert!(!acc.is_complete());

        let response = acc.finish();
        assert_eq!(response.id.as_deref(), Some("id-1"));
        assert_eq!(response.model, "gpt-4o");
        assert_eq!(response.choices.len(), 1);
        assert_eq!(
            response.choices[0].message.content.to_string(),
            "Hello world!"
        );
        assert_eq!(response.choices[0].message.role, Role::Assistant);
    }

    fn encrypted_chunk(index: u32, value: serde_json::Value) -> ChatStreamChunk {
        let mut delta = StreamDelta::default();
        delta.extra.insert("encrypted_content".into(), value);
        ChatStreamChunk::new("fixture", vec![StreamChoice::new(index, delta)])
    }

    #[test]
    fn encrypted_content_is_one_complete_value_per_choice() {
        use serde_json::json;
        let mut acc = StreamAccumulator::new();
        let opaque = json!(" exact+/=值 ");
        acc.push(&encrypted_chunk(3, opaque.clone()));
        acc.push(&encrypted_chunk(0, json!(null)));
        acc.push(&encrypted_chunk(3, opaque.clone()));
        acc.push(&encrypted_chunk(3, json!(null)));
        assert!(acc.current_text().is_empty());
        assert_eq!(acc.current_reasoning(), None);
        assert!(!acc.is_complete());
        assert!(!acc.has_invalid_encrypted_content(3));
        let snapshot = acc.snapshot();
        assert_eq!(snapshot.choices[1].index, 3);
        assert_eq!(
            snapshot.choices[1].message.extra["encrypted_content"],
            opaque
        );
        assert!(snapshot.choices[0].message.extra.is_empty());
        acc.push(&encrypted_chunk(0, json!("first")));
        acc.push(&text_chunk(0, "answer"));
        let response = acc.finish();
        assert_eq!(
            response.choices[0].message.extra["encrypted_content"],
            "first"
        );
        assert_eq!(response.choices[0].message.content.to_string(), "answer");
        assert_eq!(
            response.choices[1].message.extra["encrypted_content"],
            opaque
        );
    }

    #[test]
    fn conflicting_or_malformed_encrypted_content_cannot_be_replayed() {
        use serde_json::json;
        for invalid in [json!("different"), json!({"part":1}), json!(false)] {
            let mut acc = StreamAccumulator::new();
            acc.push(&encrypted_chunk(0, json!("original")));
            acc.push(&encrypted_chunk(0, invalid));
            acc.push(&encrypted_chunk(0, json!("original")));
            acc.push(&encrypted_chunk(2, json!("independent")));
            assert!(acc.has_invalid_encrypted_content(0));
            assert!(!acc.has_invalid_encrypted_content(2));
            let response = acc.finish();
            assert!(!response.choices[0]
                .message
                .extra
                .contains_key("encrypted_content"));
            assert_eq!(
                response.choices[1].message.extra["encrypted_content"],
                "independent"
            );
        }
    }

    #[test]
    fn captures_finish_reason() {
        let mut acc = StreamAccumulator::new();
        acc.push(&text_chunk(0, "done"));
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: None,
                    content: None,
                    tool_calls: vec![],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: Some(FinishReason::Stop),
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        });

        assert!(acc.is_complete());
        let response = acc.finish();
        assert_eq!(response.choices[0].finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn accumulates_tool_calls() {
        let mut acc = StreamAccumulator::new();

        // First chunk: tool call header
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: Some(Role::Assistant),
                    content: None,
                    tool_calls: vec![StreamToolCallDelta {
                        index: 0,
                        id: Some("call_abc".into()),
                        function: Some(StreamFunctionDelta {
                            name: Some("get_weather".into()),
                            arguments: Some("{\"city\":\"".into()),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        });

        // Second chunk: arguments continuation
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: None,
                    content: None,
                    tool_calls: vec![StreamToolCallDelta {
                        index: 0,
                        id: None,
                        function: Some(StreamFunctionDelta {
                            name: None,
                            arguments: Some("Paris\"}".into()),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        });

        let response = acc.finish();
        let tc = &response.choices[0].message.tool_calls;
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].id, "call_abc");
        assert_eq!(tc[0].function.name, "get_weather");
        assert_eq!(tc[0].function.arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn accumulates_reasoning() {
        let mut acc = StreamAccumulator::new();
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "o3".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: Some(Role::Assistant),
                    content: None,
                    tool_calls: vec![],
                    reasoning_content: Some("Let me think".into()),
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        });
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "o3".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: None,
                    content: Some("The answer is 42".into()),
                    tool_calls: vec![],
                    reasoning_content: Some(" step by step".into()),
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        });

        assert_eq!(acc.current_reasoning(), Some("Let me think step by step"));
        assert_eq!(acc.current_text(), "The answer is 42");

        let response = acc.finish();
        assert_eq!(
            response.choices[0].reasoning_content.as_deref(),
            Some("Let me think step by step")
        );
    }

    #[test]
    fn captures_usage_from_final_chunk() {
        let mut acc = StreamAccumulator::new();
        acc.push(&text_chunk(0, "hi"));
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
            choices: vec![],
            usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                extra: Default::default(),
            }),
            ..Default::default()
        });

        let response = acc.finish();
        let usage = response.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 5);
        assert_eq!(usage.total_tokens, 15);
    }

    #[test]
    fn merges_cumulative_usage_without_losing_prompt_tokens() {
        let mut acc = StreamAccumulator::new();
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "claude".into(),
            choices: vec![],
            usage: Some(TokenUsage {
                prompt_tokens: 5,
                completion_tokens: 2,
                total_tokens: 7,
                extra: Default::default(),
            }),
            ..Default::default()
        });
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "claude".into(),
            choices: vec![],
            usage: Some(TokenUsage {
                prompt_tokens: 0,
                completion_tokens: 42,
                total_tokens: 42,
                extra: Default::default(),
            }),
            ..Default::default()
        });

        let usage = acc.finish().usage.unwrap();
        assert_eq!(usage.prompt_tokens, 5);
        assert_eq!(usage.completion_tokens, 42);
        assert_eq!(usage.total_tokens, 47);
    }

    #[test]
    fn multiple_choices() {
        let mut acc = StreamAccumulator::new();
        acc.push(&text_chunk(0, "choice A"));
        acc.push(&text_chunk(1, "choice B"));
        acc.push(&text_chunk(0, " continued"));

        let response = acc.finish();
        assert_eq!(response.choices.len(), 2);
        assert_eq!(
            response.choices[0].message.content.to_string(),
            "choice A continued"
        );
        assert_eq!(response.choices[1].message.content.to_string(), "choice B");
        assert_eq!(response.choices[0].index, 0);
        assert_eq!(response.choices[1].index, 1);
    }

    #[test]
    fn sparse_choices_remain_absent_from_snapshots_and_final_responses() {
        let mut acc = StreamAccumulator::new();
        acc.push(&text_chunk(3, "three"));
        let snapshot = acc.snapshot();
        assert_eq!(snapshot.choices.len(), 1);
        assert_eq!(snapshot.choices[0].index, 3);
        assert_eq!(snapshot.choices[0].message.content.to_string(), "three");

        acc.push(&text_chunk(0, "zero"));
        let response = acc.finish();
        assert_eq!(
            response
                .choices
                .iter()
                .map(|choice| choice.index)
                .collect::<Vec<_>>(),
            vec![0, 3]
        );
    }

    #[test]
    fn empty_accumulator_produces_empty_response() {
        let acc = StreamAccumulator::new();
        let response = acc.finish();
        assert!(response.choices.is_empty());
        assert_eq!(response.model, "");
    }

    #[test]
    fn multiple_tool_calls_same_choice() {
        let mut acc = StreamAccumulator::new();

        // Two tool calls in the same choice
        acc.push(&ChatStreamChunk {
            id: Some("id-1".into()),
            model: "gpt-4o".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: Some(Role::Assistant),
                    content: None,
                    tool_calls: vec![
                        StreamToolCallDelta {
                            index: 0,
                            id: Some("call_1".into()),
                            function: Some(StreamFunctionDelta {
                                name: Some("fn_a".into()),
                                arguments: Some("{}".into()),
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                        StreamToolCallDelta {
                            index: 1,
                            id: Some("call_2".into()),
                            function: Some(StreamFunctionDelta {
                                name: Some("fn_b".into()),
                                arguments: Some("{\"x\":1}".into()),
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    ],
                    reasoning_content: None,
                    ..Default::default()
                },
                finish_reason: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        });

        let response = acc.finish();
        let tc = &response.choices[0].message.tool_calls;
        assert_eq!(tc.len(), 2);
        assert_eq!(tc[0].function.name, "fn_a");
        assert_eq!(tc[1].function.name, "fn_b");
    }

    #[test]
    fn snapshot_does_not_consume_accumulator() {
        let mut acc = StreamAccumulator::new();
        acc.push(&text_chunk(0, "Hello"));

        let snapshot = acc.snapshot();
        assert_eq!(snapshot.choices[0].message.content.to_string(), "Hello");

        acc.push(&text_chunk(0, " world"));
        let response = acc.finish();
        assert_eq!(
            response.choices[0].message.content.to_string(),
            "Hello world"
        );
    }
}
