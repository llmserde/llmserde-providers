//! Anthropic Messages API provider.
//!
//! Converts between canonical [`ChatRequest`] /
//! [`ChatResponse`] and Anthropic's native wire
//! types (`AnthropicRequest`, `AnthropicResponse`).
//!
//! System messages are extracted from the message list and sent as the
//! top-level `system` field. Tool use, image content, and thinking deltas
//! are mapped bidirectionally.

use serde::{Deserialize, Serialize};

use crate::convert::util::saturating_token_add;
use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use crate::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Choice, Content, ContentPart, FinishReason,
    FunctionCall, ImageUrl, Message, ResponseFormat, Role, StreamChoice, StreamDelta,
    StreamFunctionDelta, StreamToolCallDelta, TokenUsage, ToolCall, ToolChoice, ToolChoiceMode,
    ToolType,
};

// ---------------------------------------------------------------------------
// Marker
// ---------------------------------------------------------------------------

/// Anthropic Messages API provider.
#[derive(Debug, Clone, Copy)]
pub struct Anthropic;

// ---------------------------------------------------------------------------
// Wire types — request
// ---------------------------------------------------------------------------

/// Anthropic-native request body for the Messages API.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AnthropicRequest {
    /// Model identifier understood by Anthropic.
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Concatenated system prompt sent outside the message list.
    pub system: Option<String>,
    /// Ordered user/assistant messages for the request.
    pub messages: Vec<AnthropicMessage>,
    /// Maximum number of output tokens to generate.
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sampling temperature.
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Nucleus sampling threshold.
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sequences that should terminate generation.
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Whether Anthropic should stream incremental events.
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    /// Native tool definition objects, including versioned server tools.
    pub tools: Vec<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Anthropic-native tool-choice policy.
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Output configuration, carrying the structured-output format.
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(flatten)]
    /// Provider-specific passthrough fields.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// An Anthropic message.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct AnthropicMessage {
    /// Message role (`"user"` or `"assistant"`).
    pub role: &'static str,
    /// Ordered content blocks carried by the message.
    pub content: Vec<AnthropicContentBlock>,
}

impl<'de> serde::Deserialize<'de> for AnthropicMessage {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};

        struct V;

        impl<'de> Visitor<'de> for V {
            type Value = AnthropicMessage;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an Anthropic message object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<AnthropicMessage, A::Error> {
                let mut role: Option<&'static str> = None;
                let mut content: Option<Vec<AnthropicContentBlock>> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "role" => {
                            let s: String = map.next_value()?;
                            role = Some(match s.as_str() {
                                "user" => "user",
                                "assistant" => "assistant",
                                other => {
                                    return Err(de::Error::unknown_variant(
                                        other,
                                        &["user", "assistant"],
                                    ))
                                }
                            });
                        }
                        "content" => {
                            content = Some(map.next_value()?);
                        }
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                Ok(AnthropicMessage {
                    role: role.ok_or_else(|| de::Error::missing_field("role"))?,
                    content: content.ok_or_else(|| de::Error::missing_field("content"))?,
                })
            }
        }

        deserializer.deserialize_map(V)
    }
}

/// Content blocks used in Anthropic messages.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicContentBlock {
    /// Plain text block.
    Text {
        /// Text payload for the block.
        text: String,
        /// Source attributions the model attached to this text.
        ///
        /// Modelled as opaque values rather than typed: the citation union
        /// grows with each retrieval tool Anthropic ships, and this crate has
        /// no use for the inside of one. What it must not do is drop them --
        /// re-encoding an answer without its citations changes what the
        /// assistant claimed to know.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        citations: Option<Vec<serde_json::Value>>,
    },
    /// Visible thinking block.
    Thinking {
        /// Reasoning text emitted by the model.
        thinking: String,
        /// Optional integrity signature attached to the thinking block.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Redacted thinking block that should not be surfaced canonically.
    RedactedThinking {
        /// Redacted opaque provider payload.
        data: String,
    },
    /// Image block (base64 or URL).
    Image {
        /// Image source payload.
        source: AnthropicImageSource,
    },
    /// Tool-use block emitted by the model.
    ToolUse {
        /// Provider-generated tool-use identifier.
        id: String,
        /// Tool name selected by the model.
        name: String,
        /// JSON arguments for the tool invocation.
        input: serde_json::Value,
    },
    /// Provider-owned invocation retained in native content, never caller tool calls.
    ServerToolUse {
        /// Provider-generated tool-use identifier.
        id: String,
        /// Provider-owned tool name.
        name: String,
        /// JSON arguments for the server-side tool invocation.
        input: serde_json::Value,
    },
    /// Provider-specific connector text block.
    ConnectorText {
        /// Connector text emitted by Anthropic integrations.
        #[serde(default)]
        connector_text: String,
        /// Optional integrity signature for the connector text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Result of a tool invocation, sent back to the model.
    #[serde(deserialize_with = "decode_legacy_tool_result")]
    ToolResult {
        /// Identifier of the tool-use block this result answers.
        tool_use_id: String,
        /// Tool-result payload content.
        content: AnthropicToolResultContent,
        /// Whether the tool execution failed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    /// A content block type this crate does not model, kept verbatim.
    ///
    /// `#[serde(other)]` was here, and it matched on the tag and then threw the
    /// whole object away — re-encoding a block Anthropic had just sent produced
    /// `{"type":"unknown"}`, losing both the real discriminator and the payload.
    /// Preserving the original value is what makes the forward-compatibility
    /// claim true rather than aspirational: a caller can read a block this
    /// crate has never heard of, and a proxy can pass one through untouched.
    ///
    /// The trade: a *known* block whose required fields are malformed also
    /// lands here instead of failing the decode. That is the right way round —
    /// the vendor canary fails CI when a field this crate depends on
    /// disappears, so the loud signal lives where someone is watching, and the
    /// runtime degrades instead of dropping a whole response.
    #[serde(untagged)]
    Unknown(serde_json::Value),
}

// Keep the public ToolResult shape for ordinary synchronous results. A status
// such as "running" changes the lifecycle. If this block has any extension,
// let the enum's untagged Unknown fallback retain the whole native object.
fn decode_legacy_tool_result<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<(String, AnthropicToolResultContent, Option<bool>), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Legacy {
        tool_use_id: String,
        content: AnthropicToolResultContent,
        is_error: Option<bool>,
    }
    let result = Legacy::deserialize(deserializer)?;
    Ok((result.tool_use_id, result.content, result.is_error))
}

/// Image source for Anthropic content blocks.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicImageSource {
    /// Inline base64-encoded image data.
    Base64 {
        /// MIME type for the image data.
        media_type: String,
        /// Base64-encoded image payload.
        data: String,
    },
    /// Remote image URL.
    Url {
        /// URL that points to the image content.
        url: String,
    },
}

/// Tool-result payload in Anthropic content blocks.
///
/// Anthropic accepts both the legacy string form and structured arrays of
/// content blocks inside `tool_result.content`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum AnthropicToolResultContent {
    /// Legacy plain-text tool result.
    Text(String),
    /// Structured tool-result content blocks.
    Parts(Vec<AnthropicToolResultPart>),
}

/// A single content block inside `tool_result.content`.
///
/// The typed variants cover the canonical subset `llmserde-providers` emits
/// directly. `Raw` preserves provider/beta blocks such as
/// `tool_reference`, `search_result`, or future Anthropic-only shapes.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum AnthropicToolResultPart {
    /// Typed content block that maps cleanly to Anthropic's schema.
    Typed(AnthropicTypedToolResultPart),
    /// Provider-specific raw block preserved without interpretation.
    Raw(serde_json::Value),
}

/// Typed tool-result parts that `llmserde-providers` can emit directly.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicTypedToolResultPart {
    /// Plain text tool-result block.
    Text {
        /// Text payload for the block.
        text: String,
    },
    /// Image tool-result block.
    Image {
        /// Image source payload.
        source: AnthropicImageSource,
    },
}

/// Tool definition in the Anthropic wire format.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AnthropicToolDef {
    /// Tool name exposed to the model.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Human-readable tool description.
    pub description: Option<String>,
    /// JSON Schema describing the tool input object.
    pub input_schema: serde_json::Value,
    /// Whether the provider must enforce the schema on tool names and inputs.
    ///
    /// Sent only when the caller asked for it. `strict` is a guarantee, and
    /// omitting it where the caller set it silently downgrades that guarantee
    /// to a hint.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub strict: bool,
}

/// Anthropic's `output_config`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct AnthropicOutputConfig {
    /// The structured-output format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<AnthropicOutputFormat>,
    /// Anything else the caller attached, e.g. `effort`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Anthropic's `output_config.format`.
///
/// Note what it does *not* carry: a name, a description, or a strictness flag.
/// OpenAI requires the first two and uses the third to opt into enforcement;
/// Anthropic's structured output is enforced by construction, and the schema is
/// the whole of the request. The canonical [`JsonSchemaSpec`](crate::types::JsonSchemaSpec)
/// name and description therefore have no home here and are not sent.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicOutputFormat {
    /// Output constrained by a JSON Schema.
    JsonSchema {
        /// The schema itself.
        schema: serde_json::Value,
    },
    /// A format this crate does not model, kept verbatim.
    #[serde(untagged)]
    Unknown(serde_json::Value),
}

/// Anthropic tool-choice configuration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicToolChoice {
    /// Prevent use of any tools.
    None,
    /// Let the model decide whether to call a tool.
    Auto,
    /// Require the model to call some tool.
    Any,
    /// Require the model to call a specific tool.
    Tool {
        /// Name of the required tool.
        name: String,
    },
}

// ---------------------------------------------------------------------------
// Wire types — response
// ---------------------------------------------------------------------------

/// Anthropic-native response from the Messages API.
#[derive(Clone, Debug, Deserialize, PartialEq, Default)]
#[non_exhaustive]
#[serde(try_from = "serde_json::Value")]
pub struct AnthropicResponse {
    /// Provider-generated response identifier.
    pub id: String,
    /// Model identifier that generated the response.
    pub model: String,
    /// Response content blocks.
    pub content: Vec<AnthropicContentBlock>,
    /// Original parsed content, captured before typed conversion. No wire-byte claim.
    /// Used for canonical replay while the typed content remains unchanged.
    #[serde(skip)]
    pub raw_content: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    /// Stringly-typed stop reason returned by Anthropic.
    pub stop_reason: Option<String>,
    #[serde(default)]
    /// Token usage accounting when present.
    pub usage: Option<AnthropicUsage>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl AnthropicResponse {
    fn preserved_content(&self) -> Vec<serde_json::Value> {
        self.raw_content
            .as_ref()
            .filter(|raw| {
                raw.iter()
                    .cloned()
                    .map(serde_json::from_value::<AnthropicContentBlock>)
                    .collect::<Result<Vec<_>, _>>()
                    .is_ok_and(|parsed| parsed == self.content)
            })
            .cloned()
            .unwrap_or_else(|| {
                self.content
                    .iter()
                    .map(|block| serde_json::to_value(block).expect("native block serialization"))
                    .collect()
            })
    }
}

impl Serialize for AnthropicResponse {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = self.extra.clone();
        value.insert("id".into(), self.id.clone().into());
        value.insert("model".into(), self.model.clone().into());
        value.insert("content".into(), self.preserved_content().into());
        value.insert(
            "stop_reason".into(),
            serde_json::to_value(&self.stop_reason).map_err(serde::ser::Error::custom)?,
        );
        value.insert(
            "usage".into(),
            serde_json::to_value(&self.usage).map_err(serde::ser::Error::custom)?,
        );
        value.serialize(serializer)
    }
}

impl TryFrom<serde_json::Value> for AnthropicResponse {
    type Error = serde_json::Error;
    fn try_from(value: serde_json::Value) -> Result<Self, Self::Error> {
        #[derive(Deserialize)]
        struct Wire {
            id: String,
            model: String,
            content: Vec<serde_json::Value>,
            #[serde(default)]
            stop_reason: Option<String>,
            #[serde(default)]
            usage: Option<AnthropicUsage>,
            #[serde(flatten)]
            extra: serde_json::Map<String, serde_json::Value>,
        }
        let wire: Wire = serde_json::from_value(value)?;
        let content = wire
            .content
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            id: wire.id,
            model: wire.model,
            content,
            raw_content: Some(wire.content),
            stop_reason: wire.stop_reason,
            usage: wire.usage,
            extra: wire.extra,
        })
    }
}

/// Set native Anthropic tools alongside canonical caller-function definitions.
/// Versioned server tools remain provider-executed protocol configuration.
pub fn set_anthropic_tools(
    request: &mut ChatRequest,
    tools: Vec<serde_json::Value>,
) -> Result<(), ConvertError> {
    if tools.iter().any(|tool| {
        !tool.is_object()
            || !(tool.get("name").is_some_and(serde_json::Value::is_string)
                || tool.get("type").is_some_and(serde_json::Value::is_string))
    }) {
        return Err(ConvertError::MissingField {
            field: "anthropic_tools[] object with name or type".into(),
        });
    }
    request
        .extra
        .insert("anthropic_tools".into(), serde_json::Value::Array(tools));
    Ok(())
}

/// Discard a native replay snapshot before editing canonical text/tool fields.
/// When present, `anthropic_content` is the explicit authoritative replay source.
pub fn clear_anthropic_content(message: &mut Message) {
    for key in [
        "anthropic_content",
        "anthropic_content_incomplete",
        "anthropic_partial_blocks",
        "anthropic_unapplied_events",
    ] {
        message.extra.remove(key);
    }
}

/// Token usage in Anthropic responses.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
#[non_exhaustive]
pub struct AnthropicUsage {
    /// Tokens consumed by the input prompt.
    ///
    /// Absent on the terminal `message_delta` event, which Anthropic documents
    /// as carrying only `output_tokens`. Modelled as `Option` rather than
    /// defaulted to zero so a missing count is not mistaken for a real one.
    #[serde(default)]
    pub input_tokens: Option<u32>,
    /// Tokens generated in the output.
    ///
    /// Absent on `message_start` for some model families.
    #[serde(default)]
    pub output_tokens: Option<u32>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Wire types — streaming
// ---------------------------------------------------------------------------

/// Top-level SSE event wrapper for Anthropic streaming.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicStreamEvent {
    /// Initial message envelope for a streamed response.
    MessageStart {
        /// Full message metadata for the stream.
        message: AnthropicResponse,
    },
    /// Start of a content block within the streamed message.
    ContentBlockStart {
        /// Zero-based content block index.
        index: u32,
        /// Initial content block payload.
        content_block: AnthropicContentBlock,
    },
    /// Incremental update for an existing content block.
    ContentBlockDelta {
        /// Zero-based content block index.
        index: u32,
        /// Delta payload for the block.
        delta: AnthropicDelta,
    },
    /// End marker for a content block.
    ContentBlockStop {
        /// Zero-based content block index.
        index: u32,
    },
    /// Message-level delta emitted near the end of the stream.
    MessageDelta {
        /// Message-level delta payload.
        delta: AnthropicMessageDelta,
        /// Updated token usage accounting.
        #[serde(default)]
        usage: Option<AnthropicUsage>,
    },
    /// Terminal event for the message stream.
    MessageStop,
    /// Provider failure delivered after streaming HTTP headers.
    Error {
        /// Native error object, retained without interpreting unknown fields.
        error: serde_json::Value,
    },
    /// Keep-alive event with no user-visible payload.
    Ping,
    /// A stream event type this crate does not model, kept verbatim.
    ///
    /// See [`AnthropicContentBlock::Unknown`] for why this is not
    /// `#[serde(other)]`.
    #[serde(untagged)]
    Unknown(serde_json::Value),
}

/// Delta payload in content_block_delta events.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnthropicDelta {
    /// Incremental text payload.
    TextDelta {
        /// Text appended to the current block.
        text: String,
    },
    /// Incremental reasoning payload.
    ThinkingDelta {
        /// Thinking text appended to the current block.
        thinking: String,
    },
    /// Incremental tool-input JSON fragment.
    InputJsonDelta {
        /// Partial JSON fragment for the current tool input.
        partial_json: String,
    },
    /// Incremental signature payload.
    SignatureDelta {
        /// Signature fragment associated with the current block.
        signature: String,
    },
    /// A delta type this crate does not model, kept verbatim.
    ///
    /// See [`AnthropicContentBlock::Unknown`] for why this is not
    /// `#[serde(other)]`.
    #[serde(untagged)]
    Unknown(serde_json::Value),
}

/// Delta payload in message_delta events.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct AnthropicMessageDelta {
    #[serde(default)]
    /// Updated stop reason for the streamed message.
    pub stop_reason: Option<String>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// ---------------------------------------------------------------------------
// ProviderMeta
// ---------------------------------------------------------------------------

impl ProviderMeta for Anthropic {
    fn default_base_url() -> &'static str {
        "https://api.anthropic.com"
    }

    fn chat_completions_path() -> &'static str {
        "/v1/messages"
    }

    fn extra_headers() -> Vec<(&'static str, &'static str)> {
        vec![("anthropic-version", "2023-06-01")]
    }
}

// ---------------------------------------------------------------------------
// IntoProviderRequest
// ---------------------------------------------------------------------------

impl IntoProviderRequest for Anthropic {
    type Native = AnthropicRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request_owned(request.clone())
    }

    fn into_provider_request_owned(mut request: ChatRequest) -> Result<Self::Native, ConvertError> {
        let mut system_parts = Vec::with_capacity(1);
        let mut messages = Vec::with_capacity(request.messages.len());

        for message in request.messages {
            match message.role {
                Role::System | Role::Developer => {
                    let text = content_to_text_owned(message.content);
                    if !text.is_empty() {
                        system_parts.push(text);
                    }
                }
                Role::User | Role::Assistant => {
                    let role = if message.role == Role::User {
                        "user"
                    } else {
                        "assistant"
                    };

                    if message
                        .extra
                        .get("anthropic_content_incomplete")
                        .and_then(serde_json::Value::as_bool)
                        == Some(true)
                        || message.extra.contains_key("anthropic_unapplied_events")
                    {
                        return Err(ConvertError::UnsupportedFeature {
                            feature: "incomplete Anthropic content cannot be replayed".into(),
                        });
                    }
                    if let Some(snapshot) = message.extra.get("anthropic_content") {
                        let content = snapshot
                            .as_array()
                            .ok_or_else(|| ConvertError::MissingField {
                                field: "anthropic_content array".into(),
                            })?
                            .iter()
                            .cloned()
                            .map(AnthropicContentBlock::Unknown)
                            .collect();
                        messages.push(AnthropicMessage { role, content });
                        continue;
                    }

                    let mut blocks = content_to_blocks_owned(message.content)?;

                    // Append tool_use blocks for assistant messages with tool calls
                    for tc in message.tool_calls {
                        let input: serde_json::Value =
                            serde_json::from_str(&tc.function.arguments)?;
                        blocks.push(AnthropicContentBlock::ToolUse {
                            id: tc.id,
                            name: tc.function.name,
                            input,
                        });
                    }

                    messages.push(AnthropicMessage {
                        role,
                        content: blocks,
                    });
                }
                Role::Other(ref role) => {
                    // A role this crate does not model cannot be mapped onto a
                    // provider's vocabulary by guessing. Naming it in the error
                    // beats silently relabelling the message as `user`.
                    return Err(ConvertError::UnsupportedFeature {
                        feature: format!("message role {role:?}").into(),
                    });
                }
                Role::Tool => {
                    let content = content_to_tool_result_content_owned(message.content)?;
                    let tool_use_id =
                        message
                            .tool_call_id
                            .ok_or_else(|| ConvertError::MissingField {
                                field:
                                    "tool_call_id (required by Anthropic for tool-result messages)"
                                        .into(),
                            })?;
                    messages.push(AnthropicMessage {
                        role: "user",
                        content: vec![AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error: None,
                        }],
                    });
                }
            }
        }

        // Convert tools
        let mut tools: Vec<serde_json::Value> = request
            .tools
            .into_iter()
            .map(|td| AnthropicToolDef {
                name: td.function.name,
                description: td.function.description,
                input_schema: td.function.parameters,
                strict: td.function.strict,
            })
            .map(|tool| serde_json::to_value(tool).expect("native tool serialization"))
            .collect();
        if request.extra.contains_key("tools") {
            return Err(ConvertError::UnsupportedFeature {
                feature: "use anthropic_tools instead of duplicate extra.tools".into(),
            });
        }
        if let Some(native_tools) = request.extra.remove("anthropic_tools") {
            let native_tools =
                native_tools
                    .as_array()
                    .ok_or_else(|| ConvertError::MissingField {
                        field: "anthropic_tools array".into(),
                    })?;
            if native_tools.iter().any(|tool| {
                !tool.is_object()
                    || !(tool.get("name").is_some_and(serde_json::Value::is_string)
                        || tool.get("type").is_some_and(serde_json::Value::is_string))
            }) {
                return Err(ConvertError::MissingField {
                    field: "anthropic_tools[] object with name or type".into(),
                });
            }
            tools.extend(native_tools.iter().cloned());
        }

        // Convert tool_choice
        let tool_choice = request.tool_choice.map(|choice| match choice {
            ToolChoice::Mode(ToolChoiceMode::Auto) => AnthropicToolChoice::Auto,
            ToolChoice::Mode(ToolChoiceMode::Required) => AnthropicToolChoice::Any,
            ToolChoice::Mode(ToolChoiceMode::None) => AnthropicToolChoice::None,
            ToolChoice::Specific { function, .. } => AnthropicToolChoice::Tool {
                name: function.name,
            },
        });

        // A flattened root output_config would duplicate the typed key on
        // the wire, or overwrite the entire schema in a serde_json::Value.
        let mut output_config = match request.extra.remove("output_config") {
            None => None,
            Some(serde_json::Value::Object(mut extra)) => {
                if request.response_format.is_some() && extra.contains_key("format") {
                    return Err(ConvertError::InvalidField {
                        field: "output_config.format".into(),
                        reason: "also supplied via response_format".into(),
                    });
                }
                // Native-only formats may have extensions on a known type.
                let format = extra.remove("format").map(AnthropicOutputFormat::Unknown);
                Some(AnthropicOutputConfig { format, extra })
            }
            Some(_) => {
                return Err(ConvertError::InvalidField {
                    field: "output_config".into(),
                    reason: "expected an object".into(),
                })
            }
        };
        let format = match request.response_format {
            None | Some(ResponseFormat::Text) => None,
            Some(ResponseFormat::JsonSchema { json_schema }) => {
                Some(AnthropicOutputFormat::JsonSchema {
                    schema: json_schema.schema,
                })
            }
            Some(ResponseFormat::JsonObject) => {
                return Err(ConvertError::UnsupportedFeature {
                    feature: "response_format=json_object: Anthropic constrains output only \
                              through output_config.format, which requires a schema"
                        .into(),
                })
            }
            Some(ResponseFormat::Other(value)) => Some(AnthropicOutputFormat::Unknown(value)),
        };
        if let Some(format) = format {
            output_config
                .get_or_insert_with(AnthropicOutputConfig::default)
                .format = Some(format);
        }

        Ok(AnthropicRequest {
            model: request.model,
            system: if system_parts.is_empty() {
                None
            } else {
                Some(system_parts.join("\n\n"))
            },
            messages,
            max_tokens: request.max_tokens.unwrap_or_else(|| {
                tracing::warn!(
                    "ChatRequest.max_tokens is None; Anthropic requires an explicit value \
                     — defaulting to 4096. Set max_tokens explicitly to suppress this warning."
                );
                4096
            }),
            temperature: request.temperature,
            top_p: request.top_p,
            stop_sequences: request.stop,
            output_config,
            stream: request.stream,
            tools,
            tool_choice,
            extra: request.extra,
        })
    }
}

// ---------------------------------------------------------------------------
// FromProviderResponse
// ---------------------------------------------------------------------------

impl FromProviderResponse for Anthropic {
    type Native = AnthropicResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        let raw_content = native.preserved_content();
        let mut text_parts = Vec::with_capacity(1);
        let mut reasoning_parts = Vec::with_capacity(1);
        let mut thinking_signatures: Vec<serde_json::Value> = Vec::new();
        let mut tool_calls = Vec::new();

        for block in native.content {
            match block {
                AnthropicContentBlock::Text { text, .. } => {
                    text_parts.push(text);
                }
                AnthropicContentBlock::Thinking {
                    thinking,
                    signature,
                } => {
                    if let Some(signature) = signature {
                        // The contract requires this value back, unchanged, when
                        // a thinking block is replayed alongside tools. The
                        // canonical `reasoning_content` is one joined string and
                        // has nowhere to put a per-block signature, so the
                        // blocks are preserved beside it. Dropping it does not
                        // fail here; it fails on the caller's next request.
                        thinking_signatures.push(serde_json::json!({
                            "thinking": thinking,
                            "signature": signature,
                        }));
                    }
                    reasoning_parts.push(thinking);
                }
                AnthropicContentBlock::ToolUse { id, name, input } => {
                    let arguments =
                        serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_owned());
                    tool_calls.push(ToolCall {
                        id,
                        r#type: ToolType::Function,
                        function: FunctionCall { name, arguments },
                    });
                }
                AnthropicContentBlock::ToolResult { .. }
                | AnthropicContentBlock::ServerToolUse { .. }
                | AnthropicContentBlock::ConnectorText { .. }
                | AnthropicContentBlock::Image { .. }
                | AnthropicContentBlock::RedactedThinking { .. }
                | AnthropicContentBlock::Unknown(_) => {}
            }
        }

        let reasoning_content = if reasoning_parts.is_empty() {
            None
        } else {
            Some(reasoning_parts.join("\n"))
        };

        let usage = native.usage.map(|u| TokenUsage {
            prompt_tokens: u.input_tokens.unwrap_or(0),
            completion_tokens: u.output_tokens.unwrap_or(0),
            total_tokens: saturating_token_add(
                u.input_tokens.unwrap_or(0),
                u.output_tokens.unwrap_or(0),
            ),
            ..TokenUsage::default()
        });

        Ok(ChatResponse {
            id: Some(native.id),
            model: native.model,
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: Content::Text(text_parts.join("\n")),
                    tool_calls,
                    reasoning_content: reasoning_content.clone(),
                    extra: {
                        let mut extra = thinking_signatures_extra(thinking_signatures);
                        extra.insert(
                            "anthropic_content".into(),
                            serde_json::Value::Array(raw_content),
                        );
                        extra
                    },
                    ..Message::default()
                },
                finish_reason: map_anthropic_finish_reason(native.stop_reason.as_deref()),
                reasoning_content,
                ..Default::default()
            }],
            usage,
            ..Default::default()
        })
    }
}

// ---------------------------------------------------------------------------
// FromProviderStreamEvent
// ---------------------------------------------------------------------------

impl FromProviderStreamEvent for Anthropic {
    type Event = AnthropicStreamEvent;

    fn uses_done_marker() -> bool {
        false
    }

    fn requires_tool_call_start() -> bool {
        true
    }

    fn is_terminal_event(event: &Self::Event) -> bool {
        matches!(event, AnthropicStreamEvent::MessageStop)
    }

    fn captures_native_stream_event() -> bool {
        true
    }

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        Self::from_stream_event_with_state(event, None, &mut Default::default())
    }

    fn from_stream_event_with_state(
        event: Self::Event,
        raw: Option<&serde_json::Value>,
        state: &mut crate::convert::StreamConversionState,
    ) -> Result<Option<ChatStreamChunk>, ConvertError> {
        let raw = raw
            .cloned()
            .unwrap_or_else(|| serde_json::to_value(&event).expect("native event serialization"));
        let mut server_delta = false;
        match &event {
            AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block,
            } => {
                if *index as usize >= crate::stream::MAX_STREAM_TOOL_CALLS
                    || state.blocks.contains_key(index)
                {
                    return Err(ConvertError::UnsupportedFeature {
                        feature: "invalid or repeated Anthropic block index".into(),
                    });
                }
                state.blocks.insert(
                    *index,
                    (
                        match content_block {
                            AnthropicContentBlock::ServerToolUse { .. } => {
                                crate::convert::StreamBlockKind::ServerTool
                            }
                            AnthropicContentBlock::ToolUse { .. } => {
                                crate::convert::StreamBlockKind::CallerTool
                            }
                            _ => crate::convert::StreamBlockKind::Other,
                        },
                        false,
                    ),
                );
            }
            AnthropicStreamEvent::ContentBlockDelta { index, .. }
                if state.blocks.get(index).is_some_and(|(_, stopped)| *stopped) =>
            {
                return Err(ConvertError::UnsupportedFeature {
                    feature: "Anthropic delta after block stop".into(),
                });
            }
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicDelta::InputJsonDelta { .. },
            } => match state.blocks.get(index) {
                Some((crate::convert::StreamBlockKind::ServerTool, false)) => server_delta = true,
                Some((crate::convert::StreamBlockKind::CallerTool, false)) => {}
                _ => {
                    return Err(ConvertError::MissingField {
                        field: "identified Anthropic tool block start before input delta".into(),
                    })
                }
            },
            AnthropicStreamEvent::ContentBlockStop { index } => {
                if let Some((_, stopped)) = state.blocks.get_mut(index) {
                    *stopped = true;
                }
            }
            _ => {}
        }
        let chunk = if server_delta {
            None
        } else {
            canonical_anthropic_stream_event(event)?
        };
        let mut chunk = chunk.unwrap_or_else(|| {
            ChatStreamChunk::new(
                String::new(),
                vec![StreamChoice::new(0, StreamDelta::default())],
            )
        });
        chunk.choices[0]
            .delta
            .extra
            .insert("anthropic_event".into(), raw);
        Ok(Some(chunk))
    }
}

fn canonical_anthropic_stream_event(
    event: AnthropicStreamEvent,
) -> Result<Option<ChatStreamChunk>, ConvertError> {
    match event {
        AnthropicStreamEvent::Error { error } => {
            // Bound retained diagnostics at UTF-8 boundaries; transport separately bounds frames.
            let bounded = |value: Option<&str>, fallback: &str, max: usize| {
                let value = value.unwrap_or(fallback);
                let mut end = value.len().min(max);
                while !value.is_char_boundary(end) {
                    end -= 1;
                }
                value[..end].to_owned()
            };
            let kind = bounded(
                error.get("type").and_then(serde_json::Value::as_str),
                "unknown_error",
                128,
            );
            let message = bounded(
                error.get("message").and_then(serde_json::Value::as_str),
                "provider stream failed",
                4096,
            );
            Err(ConvertError::ProviderError {
                message: format!("{kind}: {message}").into_boxed_str(),
            })
        }
        AnthropicStreamEvent::ContentBlockDelta { index, delta } => {
            let (content, reasoning_content, tool_call) = match delta {
                AnthropicDelta::TextDelta { text } => (Some(text), None, None),
                AnthropicDelta::ThinkingDelta { thinking } => (None, Some(thinking), None),
                AnthropicDelta::InputJsonDelta { partial_json } => (
                    None,
                    None,
                    Some(StreamToolCallDelta {
                        index,
                        id: None,
                        function: Some(StreamFunctionDelta {
                            name: None,
                            arguments: Some(partial_json),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                ),
                AnthropicDelta::SignatureDelta { .. } | AnthropicDelta::Unknown(_) => {
                    return Ok(None);
                }
            };

            let delta = StreamDelta {
                content,
                tool_calls: tool_call.into_iter().collect(),
                reasoning_content,
                ..Default::default()
            };
            Ok(Some(ChatStreamChunk::new(
                String::new(),
                vec![StreamChoice::new(0, delta)],
            )))
        }
        AnthropicStreamEvent::ContentBlockStart {
            index,
            content_block,
        } => {
            // For tool_use blocks, emit the tool call id and name
            match content_block {
                AnthropicContentBlock::ToolUse { id, name, .. } => {
                    let delta = StreamDelta {
                        tool_calls: vec![StreamToolCallDelta {
                            index,
                            id: Some(id),
                            function: Some(StreamFunctionDelta {
                                name: Some(name),
                                arguments: None,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }],
                        ..Default::default()
                    };
                    Ok(Some(ChatStreamChunk::new(
                        String::new(),
                        vec![StreamChoice::new(0, delta)],
                    )))
                }
                AnthropicContentBlock::ServerToolUse { .. } => Ok(None),
                AnthropicContentBlock::ConnectorText { .. }
                | AnthropicContentBlock::ToolResult { .. }
                | AnthropicContentBlock::Text { .. }
                | AnthropicContentBlock::Thinking { .. }
                | AnthropicContentBlock::RedactedThinking { .. }
                | AnthropicContentBlock::Image { .. }
                | AnthropicContentBlock::Unknown(_) => Ok(None),
            }
        }
        AnthropicStreamEvent::MessageStart { message } => {
            let delta = StreamDelta {
                role: Some(Role::Assistant),
                ..Default::default()
            };
            let mut chunk = ChatStreamChunk::new(message.model, vec![StreamChoice::new(0, delta)]);
            chunk.id = Some(message.id);
            chunk.usage = message.usage.map(|u| TokenUsage {
                prompt_tokens: u.input_tokens.unwrap_or(0),
                completion_tokens: u.output_tokens.unwrap_or(0),
                total_tokens: saturating_token_add(
                    u.input_tokens.unwrap_or(0),
                    u.output_tokens.unwrap_or(0),
                ),
                ..TokenUsage::default()
            });
            Ok(Some(chunk))
        }
        AnthropicStreamEvent::MessageDelta { delta, usage } => {
            let mut choice = StreamChoice::new(0, StreamDelta::default());
            choice.finish_reason = map_anthropic_finish_reason(delta.stop_reason.as_deref());
            let mut chunk = ChatStreamChunk::new(String::new(), vec![choice]);
            chunk.usage = usage.map(|u| TokenUsage {
                prompt_tokens: u.input_tokens.unwrap_or(0),
                completion_tokens: u.output_tokens.unwrap_or(0),
                total_tokens: saturating_token_add(
                    u.input_tokens.unwrap_or(0),
                    u.output_tokens.unwrap_or(0),
                ),
                ..TokenUsage::default()
            });
            Ok(Some(chunk))
        }
        // Non-content events
        AnthropicStreamEvent::ContentBlockStop { .. }
        | AnthropicStreamEvent::MessageStop
        | AnthropicStreamEvent::Ping
        | AnthropicStreamEvent::Unknown(_) => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn content_to_blocks_owned(content: Content) -> Result<Vec<AnthropicContentBlock>, ConvertError> {
    match content {
        // Absent content carries no blocks.
        Content::None => Ok(Vec::new()),
        Content::Text(text) => {
            if text.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![AnthropicContentBlock::Text {
                    text,
                    citations: None,
                }])
            }
        }
        Content::Parts(parts) => parts.into_iter().map(part_to_block_owned).collect(),
    }
}

fn part_to_block_owned(part: ContentPart) -> Result<AnthropicContentBlock, ConvertError> {
    match part {
        ContentPart::Text { text } => Ok(AnthropicContentBlock::Text {
            text,
            citations: None,
        }),
        ContentPart::ImageUrl { image_url } => Ok(image_url_to_block(&image_url)),
        ContentPart::InputAudio { .. } => Err(ConvertError::UnsupportedFeature {
            feature: "audio input is not supported by the Anthropic Messages API".into(),
        }),
    }
}

fn content_to_tool_result_content_owned(
    content: Content,
) -> Result<AnthropicToolResultContent, ConvertError> {
    match content {
        // Absent content becomes an empty tool result.
        Content::None => Ok(AnthropicToolResultContent::Text(String::new())),
        Content::Text(text) => Ok(AnthropicToolResultContent::Text(text)),
        Content::Parts(parts) => {
            if parts.is_empty() {
                return Ok(AnthropicToolResultContent::Text(String::new()));
            }

            if parts
                .iter()
                .all(|part| matches!(part, ContentPart::Text { .. }))
            {
                return Ok(AnthropicToolResultContent::Text(content_to_text_owned(
                    Content::Parts(parts),
                )));
            }

            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                out.push(tool_result_part_from_content_part(part)?);
            }

            Ok(AnthropicToolResultContent::Parts(out))
        }
    }
}

fn tool_result_part_from_content_part(
    part: ContentPart,
) -> Result<AnthropicToolResultPart, ConvertError> {
    match part {
        ContentPart::Text { text } => Ok(AnthropicToolResultPart::Typed(
            AnthropicTypedToolResultPart::Text { text },
        )),
        ContentPart::ImageUrl { image_url } => Ok(AnthropicToolResultPart::Typed(
            AnthropicTypedToolResultPart::Image {
                source: image_url_to_source(&image_url),
            },
        )),
        ContentPart::InputAudio { .. } => Err(ConvertError::UnsupportedFeature {
            feature: "audio input is not supported by the Anthropic Messages API".into(),
        }),
    }
}

fn image_url_to_source(image_url: &ImageUrl) -> AnthropicImageSource {
    if let Some((media_type, data)) = image_url.parse_data_uri() {
        AnthropicImageSource::Base64 {
            media_type: media_type.to_owned(),
            data: data.to_owned(),
        }
    } else {
        if image_url.url.starts_with("data:") {
            tracing::warn!(
                "malformed data URI in image content; \
                 falling back to URL source in Anthropic request"
            );
        }
        AnthropicImageSource::Url {
            url: image_url.url.clone(),
        }
    }
}

fn image_url_to_block(image_url: &ImageUrl) -> AnthropicContentBlock {
    AnthropicContentBlock::Image {
        source: image_url_to_source(image_url),
    }
}

#[inline]
fn content_to_text_owned(content: Content) -> String {
    match content {
        // Absent content contributes no text.
        Content::None => String::new(),
        Content::Text(text) => text,
        Content::Parts(parts) => {
            let mut out = String::new();
            for part in parts {
                if let ContentPart::Text { text } = part {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&text);
                }
            }
            out
        }
    }
}

/// Park signed thinking blocks on the canonical message.
///
/// `reasoning_content` is one joined string, so a per-block signature has
/// nowhere to live in the canonical shape. The blocks go beside it, under a
/// namespaced key, because they are Anthropic's data and mean nothing to
/// another provider. Empty when nothing was signed, so a response without
/// extended thinking gains no field.
fn thinking_signatures_extra(
    blocks: Vec<serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut extra = serde_json::Map::new();
    if !blocks.is_empty() {
        extra.insert(
            "anthropic_thinking_blocks".to_owned(),
            serde_json::Value::Array(blocks),
        );
    }
    extra
}

#[inline]
fn map_anthropic_finish_reason(reason: Option<&str>) -> Option<FinishReason> {
    reason.map(|value| match value {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        // Preserve the provider's own wording rather than discarding it.
        other => FinishReason::Other(other.to_owned()),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::IntoProviderRequest;
    use crate::stream::StreamAccumulator;
    use crate::types::{
        FunctionDef, JsonSchemaSpec, ResponseFormat, ToolChoiceFunction, ToolDefinition,
    };

    #[test]
    fn converts_tool_definitions_to_anthropic_format() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("Use a tool".to_owned()),
                ..Message::default()
            }],
            tools: vec![ToolDefinition {
                r#type: ToolType::Function,
                function: FunctionDef {
                    name: "get_weather".to_owned(),
                    description: Some("Get weather".to_owned()),
                    parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                    strict: false,
                },
            }],
            tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Auto)),
            ..ChatRequest::default()
        };

        let native = Anthropic::into_provider_request(&request).unwrap();
        assert_eq!(native.tools.len(), 1);
        assert_eq!(native.tools[0]["name"], "get_weather");
        assert!(matches!(
            native.tool_choice,
            Some(AnthropicToolChoice::Auto)
        ));
    }

    #[test]
    fn converts_specific_tool_choice() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("Use a tool".to_owned()),
                ..Message::default()
            }],
            tool_choice: Some(ToolChoice::Specific {
                r#type: ToolType::Function,
                function: ToolChoiceFunction {
                    name: "my_fn".to_owned(),
                },
            }),
            ..ChatRequest::default()
        };

        let native = Anthropic::into_provider_request(&request).unwrap();
        assert!(matches!(
            native.tool_choice,
            Some(AnthropicToolChoice::Tool { name }) if name == "my_fn"
        ));
    }

    #[test]
    fn response_with_tool_use_blocks() {
        let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "msg_1",
            "model": "claude-sonnet",
            "content": [
                {"type": "text", "text": "I'll check the weather."},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 20}
        }))
        .expect("valid anthropic response");

        let canonical = Anthropic::from_provider_response(response).expect("must convert");
        assert_eq!(canonical.choices[0].message.tool_calls.len(), 1);
        assert_eq!(
            canonical.choices[0].message.tool_calls[0].function.name,
            "get_weather"
        );
        assert_eq!(
            canonical.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
    }

    #[test]
    fn response_with_thinking_blocks_maps_reasoning_content() {
        let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "msg_reasoning",
            "model": "claude-sonnet",
            "content": [
                {"type": "thinking", "thinking": "step 1", "signature": "sig_123"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "Final answer"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 8, "output_tokens": 5}
        }))
        .expect("valid anthropic reasoning response");

        let canonical = Anthropic::from_provider_response(response).expect("must convert");
        assert_eq!(
            canonical.choices[0].message.reasoning_content.as_deref(),
            Some("step 1")
        );
        assert_eq!(
            canonical.choices[0].reasoning_content.as_deref(),
            Some("step 1")
        );
        assert_eq!(
            canonical.choices[0].message.content.to_string(),
            "Final answer"
        );
    }

    #[test]
    fn tool_result_maps_to_user_message() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![
                Message {
                    role: Role::User,
                    content: Content::Text("Weather?".to_owned()),
                    ..Message::default()
                },
                Message {
                    role: Role::Tool,
                    content: Content::Text("{\"temp\": 22}".to_owned()),
                    tool_call_id: Some("call_1".to_owned()),
                    ..Message::default()
                },
            ],
            ..ChatRequest::default()
        };

        let native = Anthropic::into_provider_request(&request).unwrap();
        assert_eq!(native.messages.len(), 2);
        assert_eq!(native.messages[1].role, "user");
        assert!(matches!(
            &native.messages[1].content[0],
            AnthropicContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "call_1"
        ));
    }

    #[test]
    fn tool_result_parts_map_to_structured_tool_result_content() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::Tool,
                content: Content::Parts(vec![
                    ContentPart::Text {
                        text: "stdout".to_owned(),
                    },
                    ContentPart::ImageUrl {
                        image_url: crate::types::ImageUrl {
                            url: "https://example.com/result.png".to_owned(),
                            detail: None,
                        },
                    },
                ]),
                tool_call_id: Some("call_img".to_owned()),
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let native = Anthropic::into_provider_request(&request).unwrap();
        match &native.messages[0].content[0] {
            AnthropicContentBlock::ToolResult {
                tool_use_id,
                content: AnthropicToolResultContent::Parts(parts),
                is_error,
            } => {
                assert_eq!(tool_use_id, "call_img");
                assert_eq!(*is_error, None);
                assert!(matches!(
                    parts[0],
                    AnthropicToolResultPart::Typed(AnthropicTypedToolResultPart::Text { ref text })
                        if text == "stdout"
                ));
                assert!(matches!(
                    parts[1],
                    AnthropicToolResultPart::Typed(AnthropicTypedToolResultPart::Image {
                        source: AnthropicImageSource::Url { ref url }
                    }) if url == "https://example.com/result.png"
                ));
            }
            other => panic!("expected structured tool result, got {other:?}"),
        }
    }

    #[test]
    fn image_url_maps_to_image_block() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Parts(vec![
                    ContentPart::Text {
                        text: "Describe this".to_owned(),
                    },
                    ContentPart::ImageUrl {
                        image_url: crate::types::ImageUrl {
                            url: "https://example.com/cat.jpg".to_owned(),
                            detail: None,
                        },
                    },
                ]),
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let native = Anthropic::into_provider_request(&request).unwrap();
        assert_eq!(native.messages[0].content.len(), 2);
        assert!(matches!(
            &native.messages[0].content[1],
            AnthropicContentBlock::Image {
                source: AnthropicImageSource::Url { url }
            } if url == "https://example.com/cat.jpg"
        ));
    }

    #[test]
    fn stream_event_deserializes() {
        let event: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello"}
        }))
        .expect("valid stream event");

        assert!(matches!(
            event,
            AnthropicStreamEvent::ContentBlockDelta {
                index: 0,
                delta: AnthropicDelta::TextDelta { text }
            } if text == "Hello"
        ));
    }

    #[test]
    fn stream_message_delta_deserializes() {
        let event: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"input_tokens": 0, "output_tokens": 42}
        }))
        .expect("valid message delta");

        assert!(matches!(event, AnthropicStreamEvent::MessageDelta { .. }));
    }

    #[test]
    fn stream_thinking_delta_maps_to_reasoning_content() {
        let event: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "deliberating"}
        }))
        .expect("valid thinking delta");

        let chunk = Anthropic::from_stream_event(event)
            .expect("must convert")
            .expect("should produce a chunk");
        assert_eq!(
            chunk.choices[0].delta.reasoning_content.as_deref(),
            Some("deliberating")
        );
        assert_eq!(chunk.choices[0].delta.content, None);
    }

    #[test]
    fn stream_signature_delta_is_protocol_metadata() {
        let event: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig_abc"}
        }))
        .expect("valid signature delta");

        let chunk = Anthropic::from_stream_event(event)
            .expect("must convert")
            .unwrap();
        assert!(chunk.choices[0].delta.content.is_none());
        assert_eq!(
            chunk.choices[0].delta.extra["anthropic_event"]["delta"]["signature"],
            "sig_abc"
        );
    }

    #[test]
    fn unknown_stream_event_does_not_fail() {
        let event: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
            "type": "future_event_type"
        }))
        .expect("should deserialize unknown event");

        assert!(matches!(event, AnthropicStreamEvent::Unknown(_)));
    }

    #[test]
    fn provider_specific_content_blocks_deserialize_without_breaking_canonical_conversion() {
        let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "msg_provider_specific",
            "model": "claude-sonnet",
            "content": [
                {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "rust"}},
                {"type": "connector_text", "connector_text": "private bridge text", "signature": "sig_conn"},
                {"type": "advisor_tool_result", "content": {"type": "advisor_result", "text": "ignored"}},
                {"type": "text", "text": "Final answer"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 6, "output_tokens": 3}
        }))
        .expect("valid response with provider-specific blocks");

        let canonical = Anthropic::from_provider_response(response).expect("must convert");
        assert_eq!(
            canonical.choices[0].message.content.to_string(),
            "Final answer"
        );
        assert!(canonical.choices[0].message.tool_calls.is_empty());
    }

    #[test]
    fn tool_result_array_content_deserializes() {
        let message: AnthropicMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_1",
                "is_error": true,
                "content": [
                    {"type": "tool_reference", "tool_name": "bash"},
                    {"type": "text", "text": "done"},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/out.png"}}
                ]
            }]
        }))
        .expect("valid tool_result message");

        match &message.content[0] {
            AnthropicContentBlock::ToolResult {
                tool_use_id,
                content: AnthropicToolResultContent::Parts(parts),
                is_error,
            } => {
                assert_eq!(tool_use_id, "call_1");
                assert_eq!(*is_error, Some(true));
                assert_eq!(parts.len(), 3);
                assert!(matches!(
                    parts[1],
                    AnthropicToolResultPart::Typed(AnthropicTypedToolResultPart::Text { ref text })
                        if text == "done"
                ));
            }
            other => panic!("expected array-valued tool_result, got {other:?}"),
        }
    }

    // --- Semantic correctness tests ---

    #[test]
    fn tool_choice_none_maps_to_current_native_contract() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("hi".to_owned()),
                ..Message::default()
            }],
            tools: vec![ToolDefinition {
                r#type: ToolType::Function,
                function: FunctionDef {
                    name: "f".to_owned(),
                    description: None,
                    parameters: serde_json::json!({}),
                    strict: false,
                },
            }],
            tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::None)),
            ..ChatRequest::default()
        };

        let native = Anthropic::into_provider_request(&request).unwrap();
        assert_eq!(
            serde_json::to_value(native).unwrap()["tool_choice"],
            serde_json::json!({"type":"none"})
        );
    }

    #[test]
    fn missing_tool_call_id_errors_instead_of_defaulting_to_unknown() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::Tool,
                content: Content::Text("result".to_owned()),
                tool_call_id: None, // missing!
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let err = Anthropic::into_provider_request(&request).unwrap_err();
        assert!(
            err.to_string().contains("tool_call_id"),
            "expected MissingField for tool_call_id, got: {err}"
        );
    }

    #[test]
    fn audio_input_errors_instead_of_placeholder_text() {
        let request = ChatRequest {
            model: "claude-sonnet".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Parts(vec![ContentPart::InputAudio {
                    input_audio: crate::types::InputAudio {
                        format: "wav".to_owned(),
                        data: "base64data".to_owned(),
                    },
                }]),
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let err = Anthropic::into_provider_request(&request).unwrap_err();
        assert!(
            err.to_string().contains("audio"),
            "expected UnsupportedFeature for audio, got: {err}"
        );
    }

    #[test]
    fn response_id_is_some_from_anthropic() {
        let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "msg_abc",
            "model": "claude-sonnet",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2}
        }))
        .unwrap();

        let canonical = Anthropic::from_provider_response(response).unwrap();
        assert_eq!(canonical.id.as_deref(), Some("msg_abc"));
    }

    #[test]
    fn streaming_message_start_has_id_deltas_do_not() {
        let start = AnthropicStreamEvent::MessageStart {
            message: AnthropicResponse {
                id: "msg_stream_1".to_owned(),
                model: "claude-sonnet".to_owned(),
                content: vec![],
                stop_reason: None,
                usage: None,
                ..Default::default()
            },
        };

        let chunk = Anthropic::from_stream_event(start).unwrap().unwrap();
        assert_eq!(chunk.id.as_deref(), Some("msg_stream_1"));

        let delta = AnthropicStreamEvent::ContentBlockDelta {
            index: 0,
            delta: AnthropicDelta::TextDelta {
                text: "hi".to_owned(),
            },
        };

        let chunk = Anthropic::from_stream_event(delta).unwrap().unwrap();
        assert!(
            chunk.id.is_none(),
            "delta events should not fabricate an id"
        );
    }

    #[test]
    fn streaming_usage_merges_cumulatively_in_accumulator() {
        let start = AnthropicStreamEvent::MessageStart {
            message: AnthropicResponse {
                id: "msg_cumulative".to_owned(),
                model: "claude-sonnet".to_owned(),
                content: vec![],
                stop_reason: None,
                usage: Some(AnthropicUsage {
                    input_tokens: Some(5),
                    output_tokens: Some(2),
                    ..Default::default()
                }),
                ..Default::default()
            },
        };
        let delta = AnthropicStreamEvent::MessageDelta {
            delta: AnthropicMessageDelta {
                stop_reason: Some("end_turn".to_owned()),
                ..Default::default()
            },
            // Anthropic's documented terminal event carries only output_tokens.
            usage: Some(AnthropicUsage {
                input_tokens: None,
                output_tokens: Some(42),
                ..Default::default()
            }),
        };

        let start_chunk = Anthropic::from_stream_event(start)
            .expect("must convert")
            .expect("start chunk");
        let delta_chunk = Anthropic::from_stream_event(delta)
            .expect("must convert")
            .expect("delta chunk");

        let mut accumulator = StreamAccumulator::new();
        accumulator.push(&start_chunk);
        accumulator.push(&delta_chunk);
        let response = accumulator.finish();
        let usage = response.usage.expect("merged usage");

        assert_eq!(usage.prompt_tokens, 5);
        assert_eq!(usage.completion_tokens, 42);
        assert_eq!(usage.total_tokens, 47);
    }
    // -----------------------------------------------------------------------
    // Written before the implementation, from Anthropic's published contract.
    // Each one failed when written; that failure is what identified the gap.
    // -----------------------------------------------------------------------

    #[test]
    fn a_thinking_signature_survives_decoding() {
        // The contract is explicit that the signature must be passed back
        // unchanged when continuing a conversation that uses tools with
        // extended thinking. Dropping it does not fail here -- it fails on the
        // caller's *next* request, as a rejected thinking block, which is a
        // long way from the code that lost it.
        let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [
                {"type": "thinking", "thinking": "Let me work through it.", "signature": "sig_opaque_abc"},
                {"type": "text", "text": "Canberra."}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }))
        .expect("valid response");

        let canonical = Anthropic::from_provider_response(response).expect("converts");
        let message = &canonical.choices[0].message;

        assert_eq!(
            message.reasoning_content.as_deref(),
            Some("Let me work through it.")
        );
        let preserved = serde_json::to_string(&message.extra).expect("serialises");
        assert!(
            preserved.contains("sig_opaque_abc"),
            "the thinking signature was dropped; it is required to pass the block back: {preserved}"
        );
    }

    #[test]
    fn text_block_citations_survive_a_round_trip() {
        // Citations are the model's attribution for a claim. Re-encoding a
        // block without them changes what the assistant said it knew.
        let raw = serde_json::json!({
            "type": "text",
            "text": "Canberra is the capital.",
            "citations": [{
                "type": "web_search_result_location",
                "url": "https://example.invalid/au",
                "title": "Australia",
                "cited_text": "Canberra is the capital.",
                "encrypted_index": "abc"
            }]
        });
        let block: AnthropicContentBlock =
            serde_json::from_value(raw.clone()).expect("valid text block");
        let round_tripped = serde_json::to_value(&block).expect("re-encodes");
        assert_eq!(
            raw, round_tripped,
            "a text block's citations must survive re-encoding"
        );
    }

    #[test]
    fn a_json_schema_response_format_becomes_output_config() {
        // `output_config.format` is how the current Messages API expresses
        // structured output. Before it existed there was nowhere to put this,
        // and the request conversion dropped it in silence -- so a caller who
        // asked for a schema got prose and no error.
        let request = ChatRequest {
            model: "claude-sonnet-4-5".to_owned(),
            max_tokens: Some(64),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("How many?".to_owned()),
                ..Default::default()
            }],
            response_format: Some(ResponseFormat::JsonSchema {
                json_schema: JsonSchemaSpec {
                    name: "answer".to_owned(),
                    description: None,
                    schema: serde_json::json!({
                        "type": "object",
                        "properties": {"answer": {"type": "number"}}
                    }),
                    strict: true,
                },
            }),
            ..Default::default()
        };

        let native = Anthropic::into_provider_request(&request).expect("converts");
        let body = serde_json::to_value(&native).expect("serialises");

        assert_eq!(
            body["output_config"]["format"]["type"], "json_schema",
            "response_format must become output_config.format: {body}"
        );
        assert_eq!(
            body["output_config"]["format"]["schema"]["properties"]["answer"]["type"],
            "number"
        );
    }

    #[test]
    fn a_schemaless_json_request_is_refused_rather_than_ignored() {
        // Anthropic has no "any valid JSON" mode. Sending the request without
        // the constraint would be answering a different question than the one
        // the caller asked, so it fails loudly instead.
        let request = ChatRequest {
            model: "claude-sonnet-4-5".to_owned(),
            max_tokens: Some(64),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("hi".to_owned()),
                ..Default::default()
            }],
            response_format: Some(ResponseFormat::JsonObject),
            ..Default::default()
        };

        let error = Anthropic::into_provider_request(&request)
            .expect_err("a mode Anthropic cannot express must not be dropped");
        assert!(
            matches!(error, ConvertError::UnsupportedFeature { .. }),
            "expected UnsupportedFeature, got {error:?}"
        );
    }

    #[test]
    fn tool_strictness_reaches_the_provider() {
        // `strict` is a promise to the caller that the provider will enforce
        // the schema. Dropping it turns a guarantee into a hint.
        let request = ChatRequest {
            model: "claude-sonnet-4-5".to_owned(),
            max_tokens: Some(64),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("weather?".to_owned()),
                ..Default::default()
            }],
            tools: vec![ToolDefinition {
                r#type: crate::types::tool::ToolType::Function,
                function: FunctionDef {
                    name: "get_weather".to_owned(),
                    description: None,
                    parameters: serde_json::json!({"type": "object"}),
                    strict: true,
                },
            }],
            ..Default::default()
        };

        let native = Anthropic::into_provider_request(&request).expect("converts");
        let body = serde_json::to_value(&native).expect("serialises");
        assert_eq!(
            body["tools"][0]["strict"], true,
            "a strict tool must be declared strict to the provider: {body}"
        );
    }
}

/// Explicit accumulation of native Anthropic blocks. The streaming decoder does
/// not hold this content; only callers choosing StreamAccumulator allocate it.
#[derive(Clone, Debug, Default)]
pub(crate) struct AnthropicStreamContent {
    blocks: std::collections::BTreeMap<u32, NativePendingBlock>,
    stopped: bool,
    unapplied: Vec<serde_json::Value>,
}

#[derive(Clone, Debug)]
struct NativePendingBlock {
    value: serde_json::Value,
    input: Option<String>,
    stopped: bool,
    unapplied: bool,
}

impl AnthropicStreamContent {
    pub(crate) fn push(&mut self, event: &serde_json::Value) {
        if self.stopped {
            self.unapplied.push(event.clone());
            return;
        }
        let index = event
            .get("index")
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u32::try_from(value).ok());
        match event.get("type").and_then(serde_json::Value::as_str) {
            Some("content_block_start") => {
                if let (Some(index), Some(block)) = (index, event.get("content_block")) {
                    if index as usize >= crate::stream::MAX_STREAM_TOOL_CALLS {
                        return;
                    }
                    if self.blocks.contains_key(&index) {
                        self.unapplied.push(event.clone());
                        return;
                    }
                    self.blocks.insert(
                        index,
                        NativePendingBlock {
                            value: block.clone(),
                            input: None,
                            stopped: false,
                            unapplied: false,
                        },
                    );
                }
            }
            Some("content_block_delta") => {
                let Some(block) = index.and_then(|index| self.blocks.get_mut(&index)) else {
                    self.unapplied.push(event.clone());
                    return;
                };
                if block.stopped {
                    block.unapplied = true;
                    self.unapplied.push(event.clone());
                    return;
                }
                let delta = &event["delta"];
                let field = match delta["type"].as_str() {
                    Some("input_json_delta") => {
                        if let Some(text) = delta["partial_json"].as_str() {
                            block.input.get_or_insert_with(String::new).push_str(text);
                        } else {
                            block.unapplied = true;
                            self.unapplied.push(event.clone());
                        }
                        return;
                    }
                    Some("text_delta") => "text",
                    Some("thinking_delta") => "thinking",
                    Some("signature_delta") => "signature",
                    Some("citations_delta") => {
                        if let Some(citation) = delta.get("citation") {
                            let Some(fields) = block.value.as_object_mut() else {
                                block.unapplied = true;
                                self.unapplied.push(event.clone());
                                return;
                            };
                            let citations = fields
                                .entry("citations")
                                .or_insert_with(|| serde_json::json!([]));
                            if let Some(items) = citations.as_array_mut() {
                                items.push(citation.clone());
                                return;
                            }
                        }
                        block.unapplied = true;
                        self.unapplied.push(event.clone());
                        return;
                    }
                    _ => {
                        block.unapplied = true;
                        self.unapplied.push(event.clone());
                        return;
                    }
                };
                if let Some(text) = delta[field].as_str() {
                    if let Some(fields) = block.value.as_object_mut() {
                        let value = fields
                            .entry(field)
                            .or_insert_with(|| serde_json::Value::String(String::new()));
                        if let serde_json::Value::String(current) = value {
                            current.push_str(text);
                            return;
                        }
                    }
                }
                block.unapplied = true;
                self.unapplied.push(event.clone());
            }
            Some("content_block_stop") => {
                let Some(block) = index.and_then(|index| self.blocks.get_mut(&index)) else {
                    self.unapplied.push(event.clone());
                    return;
                };
                if block.stopped {
                    block.unapplied = true;
                    self.unapplied.push(event.clone());
                    return;
                }
                block.stopped = true;
            }
            Some("message_stop") => self.stopped = true,
            Some("message_start" | "message_delta" | "ping") => {}
            _ => self.unapplied.push(event.clone()),
        }
    }

    pub(crate) fn finish(self) -> serde_json::Map<String, serde_json::Value> {
        let mut content = Vec::new();
        let mut partial = Vec::new();
        let mut incomplete = !self.stopped || !self.unapplied.is_empty();
        for (index, mut block) in self.blocks {
            let mut valid = block.stopped && !block.unapplied;
            if let Some(input) = &block.input {
                match serde_json::from_str::<serde_json::Value>(input) {
                    Ok(value) if value.is_object() && block.value.is_object() => {
                        block.value["input"] = value
                    }
                    _ => valid = false,
                }
            }
            if !valid {
                incomplete = true;
                partial.push(serde_json::json!({"index":index,"block":block.value,"input_json":block.input,"stopped":block.stopped,"unapplied":block.unapplied}));
            }
            content.push(block.value);
        }
        let mut extra = serde_json::Map::new();
        extra.insert(
            "anthropic_content".into(),
            serde_json::Value::Array(content),
        );
        if incomplete {
            extra.insert("anthropic_content_incomplete".into(), true.into());
        }
        if !partial.is_empty() {
            extra.insert("anthropic_partial_blocks".into(), partial.into());
        }
        if !self.unapplied.is_empty() {
            extra.insert("anthropic_unapplied_events".into(), self.unapplied.into());
        }
        extra
    }
}
