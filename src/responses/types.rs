//! The Responses envelope and its output items.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

use super::fidelity;

/// A response from `POST /v1/responses`.
///
/// Only the fields a caller needs to read an answer are named. Everything else
/// OpenAI sends — `metadata`, `service_tier`, `prompt_cache_key`, the
/// sampling parameters echoed back, whatever ships next — lands in [`extra`]
/// and survives a round-trip.
///
/// [`extra`]: Response::extra
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct Response {
    /// Response identifier, e.g. `resp_abc123`.
    pub id: String,
    /// Model that produced the response.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// Where the response is in its lifecycle.
    ///
    /// Absent on some payloads, which is why it is `Option` rather than
    /// defaulted to `Completed`: a response whose status did not arrive is not
    /// the same as one that finished, and `background: true` makes the
    /// difference load-bearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ResponseStatus>,
    /// Unix timestamp of creation.
    ///
    /// Held as a [`Number`] rather than an `f64` because the spec types this
    /// `number` while every real value is an integer, and decoding to `f64`
    /// re-encoded `1741476542` as `1741476542.0` -- a different payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<Number>,
    /// The ordered output. Read it in order; item `n` may depend on `n-1`.
    #[serde(default)]
    pub output: Vec<OutputItem>,
    /// Token accounting, when the provider sent it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ResponseUsage>,
    /// Why an `incomplete` response stopped.
    ///
    /// Always serialised, as `null` when absent: the vendor contract marks this
    /// required, and every real payload carries it explicitly. Skipping it
    /// produced a response that no longer matched OpenAI's own schema.
    #[serde(default)]
    pub incomplete_details: Option<IncompleteDetails>,
    /// The error on a `failed` response. Always serialised, for the same reason
    /// as [`incomplete_details`](Response::incomplete_details).
    #[serde(default)]
    pub error: Option<ResponseError>,
    /// The response this one continues.
    ///
    /// Optional in the contract and sent as an explicit `null` in practice.
    /// The outer `Option` is presence, the inner one is nullness: an absent
    /// field must stay absent and a null one must stay null, or the response
    /// no longer retains the original JSON field presence.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "fidelity::deserialize",
        serialize_with = "fidelity::serialize"
    )]
    pub previous_response_id: Option<Option<String>>,
    /// Fields with no modelled equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Response {
    /// Concatenated text of every `output_text` part across every message item.
    ///
    /// Convenience for the common case, and deliberately not the only way to
    /// read a response: an answer split across two message items, or one that
    /// is entirely a `function_call`, is normal here in a way it never was for
    /// Chat Completions.
    #[must_use]
    pub fn output_text(&self) -> String {
        let mut text = String::new();
        for item in &self.output {
            if let OutputItem::Message(message) = item {
                for part in &message.content {
                    if let OutputContent::OutputText { text: chunk, .. } = part {
                        text.push_str(chunk);
                    }
                }
            }
        }
        text
    }

    /// Every `function_call` item, in order.
    #[must_use]
    pub fn function_calls(&self) -> Vec<&ResponseFunctionCall> {
        self.output
            .iter()
            .filter_map(|item| match item {
                OutputItem::FunctionCall(call) => Some(call),
                _ => None,
            })
            .collect()
    }

    /// Whether the model declined, and the refusal text if so.
    #[must_use]
    pub fn refusal(&self) -> Option<&str> {
        self.output.iter().find_map(|item| match item {
            OutputItem::Message(message) => message.content.iter().find_map(|part| match part {
                OutputContent::Refusal { refusal } => Some(refusal.as_str()),
                _ => None,
            }),
            _ => None,
        })
    }
}

/// Lifecycle state of a response.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResponseStatus {
    /// Accepted and waiting to run. Only reachable with `background: true`.
    Queued,
    /// Running.
    InProgress,
    /// Finished normally.
    Completed,
    /// Stopped early; see [`Response::incomplete_details`].
    Incomplete,
    /// Stopped with an error; see [`Response::error`].
    Failed,
    /// Cancelled by the caller.
    Cancelled,
    /// A status this crate does not model, kept verbatim.
    ///
    /// Untagged rather than `#[serde(other)]`, so the spelling survives. A
    /// status that decoded to "unknown" and re-encoded as `"unknown"` would
    /// corrupt a stored response.
    #[serde(untagged)]
    Other(String),
}

/// Why an incomplete response stopped.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct IncompleteDetails {
    /// e.g. `max_output_tokens`, `content_filter`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Anything else the provider attached.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The error on a failed response.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ResponseError {
    /// Provider error code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Human-readable message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Anything else the provider attached.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Token accounting.
///
/// Note the names: Responses counts `input_tokens`/`output_tokens`, where Chat
/// Completions counts `prompt_tokens`/`completion_tokens`. They are not
/// interchangeable and are not renamed here to look like each other.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ResponseUsage {
    /// Tokens in the input.
    #[serde(default)]
    pub input_tokens: u64,
    /// Tokens generated.
    #[serde(default)]
    pub output_tokens: u64,
    /// Sum reported by the provider.
    #[serde(default)]
    pub total_tokens: u64,
    /// Breakdown of input tokens, e.g. `cached_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<Map<String, Value>>,
    /// Breakdown of output tokens, e.g. `reasoning_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<Map<String, Value>>,
    /// Anything else the provider attached.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One item in a response's `output` array.
///
/// Three variants are modelled. The rest of OpenAI's two dozen item types —
/// `web_search_call`, `code_interpreter_call`, `mcp_call`, `shell_call`,
/// `apply_patch_call` and the others — are built-in tools whose meaning belongs
/// to whoever turned that tool on, and arrive as [`Unknown`] carrying their
/// exact payload.
///
/// [`Unknown`]: OutputItem::Unknown
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum OutputItem {
    /// An assistant message.
    Message(OutputMessage),
    /// A reasoning item. Its `summary` is what is safe to show a user; its
    /// `content` and `encrypted_content` may be absent by policy.
    Reasoning(ReasoningItem),
    /// A call to a caller-defined function.
    FunctionCall(ResponseFunctionCall),
    /// An item type this crate does not model, preserved verbatim.
    ///
    /// See [`crate::responses`] for why this is untagged rather than
    /// `#[serde(other)]`.
    #[serde(untagged)]
    Unknown(Value),
}

/// An assistant message item.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct OutputMessage {
    /// Item identifier, e.g. `msg_abc123`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Always `assistant` in practice; carried rather than assumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// The content parts, in order.
    #[serde(default)]
    pub content: Vec<OutputContent>,
    /// `in_progress` or `completed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Anything else the provider attached.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A reasoning item.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ReasoningItem {
    /// Item identifier.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Reasoning summary parts. Present when a summary was requested.
    #[serde(default)]
    pub summary: Vec<Value>,
    /// Full reasoning content, when policy allows it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<Value>,
    /// Opaque encrypted reasoning, for handing back on a later turn.
    ///
    /// Never inspect it; pass it through. It exists so a stateless caller can
    /// continue a reasoning chain without the provider storing it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encrypted_content: Option<String>,
    /// `in_progress` or `completed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Anything else the provider attached.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A call to a caller-defined function.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ResponseFunctionCall {
    /// Item identifier, e.g. `fc_abc123`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// The identifier to echo back on the matching `function_call_output`.
    ///
    /// Distinct from [`id`]: `id` names the output item, `call_id` names the
    /// call. Answering with the wrong one is silently accepted and produces a
    /// model that never sees its tool result.
    ///
    /// [`id`]: ResponseFunctionCall::id
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub call_id: String,
    /// Function name.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// Arguments as a JSON *string*, not an object.
    ///
    /// Kept as the provider sent it. It is model output, so it may not be valid
    /// JSON at all — which is precisely what `llmserde` exists to deal with,
    /// and why parsing it here would throw away the caller's chance to repair.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub arguments: String,
    /// `in_progress` or `completed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Anything else the provider attached.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A content part inside an [`OutputMessage`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum OutputContent {
    /// Generated text, with any citations the provider attached.
    OutputText {
        /// The text.
        text: String,
        /// Citations and references.
        ///
        /// Always serialised, including when empty: the contract marks it
        /// required and every real payload carries `"annotations": []`.
        #[serde(default)]
        annotations: Vec<Value>,
        /// Per-token log probabilities, when requested.
        ///
        /// Absent rather than empty when the provider did not send it, so a
        /// payload without `logprobs` does not gain one on re-encoding.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        logprobs: Option<Vec<Value>>,
    },
    /// The model declined.
    Refusal {
        /// Why it declined.
        refusal: String,
    },
    /// A part type this crate does not model, preserved verbatim.
    #[serde(untagged)]
    Unknown(Value),
}

impl OutputContent {
    /// The text of an `output_text` part.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::OutputText { text, .. } => Some(text),
            _ => None,
        }
    }
}
