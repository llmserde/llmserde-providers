use std::fmt;

use serde::{Deserialize, Serialize};

use crate::types::message::Message;
use crate::types::usage::TokenUsage;

/// Provider-agnostic chat completion response.
///
/// This type is `#[non_exhaustive]`: providers add response fields regularly,
/// and reserving the right to add them keeps that from being a breaking change.
/// Construct one with [`ChatResponse::new`] and assign the optional fields, or
/// start from [`ChatResponse::default`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ChatResponse {
    /// Response identifier. `None` when the provider omitted it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Model identifier that generated the response.
    pub model: String,
    /// Candidate response choices returned by the provider.
    pub choices: Vec<Choice>,
    /// Token usage accounting when provided by the provider.
    pub usage: Option<TokenUsage>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// Providers send more than the canonical shape models — `object`,
    /// `created`, `system_fingerprint`, `service_tier`, and whatever they add
    /// next. Dropping them makes the canonical type lossy, so anything
    /// unrecognised lands here and survives a round-trip.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
    /// Raw provider response, available only when explicitly preserved by callers.
    ///
    /// This field is intentionally `#[serde(skip)]` — it will not survive
    /// a serialize/deserialize round-trip. Prefer [`extra`], which does.
    ///
    /// [`extra`]: ChatResponse::extra
    #[serde(skip)]
    pub raw: Option<serde_json::Value>,
}

/// Response choice.
///
/// `#[non_exhaustive]`; construct with [`Choice::new`] and assign the optional
/// fields.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct Choice {
    /// Choice index in the provider response.
    pub index: u32,
    /// Canonical assistant message content for this choice.
    pub message: Message,
    /// Reason the provider stopped generating this choice.
    pub finish_reason: Option<FinishReason>,
    /// Extended thinking / reasoning output (Claude 3.7, OpenAI o1/o3).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Per-choice provider fields with no canonical equivalent, such as
    /// `logprobs`. Preserved verbatim rather than dropped.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ChatResponse {
    /// Build a response from the fields every provider supplies.
    ///
    /// Optional fields (`id`, `usage`, `raw`) are left unset; assign them
    /// directly afterwards.
    #[must_use]
    pub fn new(model: impl Into<String>, choices: Vec<Choice>) -> Self {
        Self {
            id: None,
            model: model.into(),
            choices,
            usage: None,
            extra: serde_json::Map::new(),
            raw: None,
        }
    }
}

impl Choice {
    /// Build a choice from its index and message.
    ///
    /// `finish_reason` and `reasoning_content` are left unset; assign them
    /// directly afterwards.
    #[must_use]
    pub fn new(index: u32, message: Message) -> Self {
        Self {
            index,
            message,
            finish_reason: None,
            reasoning_content: None,
            extra: serde_json::Map::new(),
        }
    }
}

/// Canonical finish reasons.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// Generation stopped naturally.
    Stop,
    /// Generation hit a token or length limit.
    Length,
    /// Generation stopped because the model emitted tool calls.
    ToolCalls,
    /// Generation stopped due to provider content filtering.
    ContentFilter,
    /// A provider finish reason with no canonical equivalent, preserved
    /// verbatim.
    ///
    /// Collapsing unknown reasons into a valueless variant discarded
    /// information the provider took the trouble to send — and providers add
    /// finish reasons regularly. Keeping the string means a caller can act on
    /// one this crate has not learned about yet.
    #[serde(untagged)]
    Other(String),
}

impl fmt::Display for FinishReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stop => f.write_str("stop"),
            Self::Length => f.write_str("length"),
            Self::ToolCalls => f.write_str("tool_calls"),
            Self::ContentFilter => f.write_str("content_filter"),
            Self::Other(reason) => f.write_str(reason),
        }
    }
}
