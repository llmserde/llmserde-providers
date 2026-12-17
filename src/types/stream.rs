use serde::{Deserialize, Serialize};

use crate::types::{FinishReason, Role, TokenUsage};

/// Canonical **delta** chunk produced by chat-completion APIs.
///
/// Providers that emit full-so-far snapshots should be normalized into this
/// shape by the stream decoder layer before reaching callers.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct ChatStreamChunk {
    /// Chunk identifier. `None` for streaming events that do not carry an id
    /// (e.g. Anthropic delta events).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Model identifier that produced the chunk.
    pub model: String,
    /// Incremental choices carried by the chunk.
    pub choices: Vec<StreamChoice>,
    /// Only present in final chunk for some providers.
    pub usage: Option<TokenUsage>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Choice payload in a streaming chunk.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct StreamChoice {
    /// Choice index in the stream.
    pub index: u32,
    /// Incremental message delta for this choice.
    pub delta: StreamDelta,
    /// Finish reason when this choice completes.
    pub finish_reason: Option<FinishReason>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Incremental message update emitted by a model.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Updated role, typically present on the first assistant delta.
    pub role: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Incremental text content emitted by the provider.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    /// Incremental tool-call payloads emitted by the provider.
    pub tool_calls: Vec<StreamToolCallDelta>,
    /// Incremental reasoning / thinking output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Incremental tool call delta.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct StreamToolCallDelta {
    /// Tool call index within the choice.
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Provider tool call identifier when available.
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Incremental function payload for the tool call.
    pub function: Option<StreamFunctionDelta>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Incremental function call delta.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct StreamFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Incremental function name.
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Incremental JSON argument fragment.
    pub arguments: Option<String>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ChatStreamChunk {
    /// Build a chunk from the fields every provider supplies.
    ///
    /// `id` and `usage` are left unset; assign them directly afterwards.
    #[must_use]
    pub fn new(model: impl Into<String>, choices: Vec<StreamChoice>) -> Self {
        Self {
            id: None,
            model: model.into(),
            choices,
            usage: None,
            ..Default::default()
        }
    }
}

impl StreamChoice {
    /// Build a streaming choice from its index and delta.
    ///
    /// `finish_reason` is left unset; assign it directly afterwards.
    #[must_use]
    pub fn new(index: u32, delta: StreamDelta) -> Self {
        Self {
            index,
            delta,
            finish_reason: None,
            ..Default::default()
        }
    }
}

impl StreamDelta {
    /// Build a text-only delta, the overwhelmingly common case.
    #[must_use]
    pub fn text(content: impl Into<String>) -> Self {
        Self {
            content: Some(content.into()),
            ..Self::default()
        }
    }
}

impl StreamToolCallDelta {
    /// Build a tool-call delta from its index.
    ///
    /// `id` and `function` are left unset; assign them directly afterwards.
    #[must_use]
    pub fn new(index: u32) -> Self {
        Self {
            index,
            id: None,
            function: None,
            ..Default::default()
        }
    }
}
