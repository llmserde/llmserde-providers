//! Google Gemini / Vertex AI provider.
//!
//! Converts between canonical [`ChatRequest`] /
//! [`ChatResponse`] and Google's native
//! `generateContent` wire types. Streaming responses carry increments, one
//! `GenerateContentResponse` per chunk, which map straight onto delta
//! [`ChatStreamChunk`] values.
//!
//! JSON requests use the [GenerateContent REST text format](https://aistudio.google.com/docs/structured-output?generate-content=true#rest).
//! Supply a JSON Schema through the canonical response format. The adapter
//! does not translate OpenAPI-specific schema keywords or validate model support.
//! Prompt blocks and error envelopes fail conversion. Filtered candidates
//! retain the Google reason and safety ratings on the choice or stream choice.
//!
//! # Continuing a signed response
//!
//! Keep the assistant message intact, including `extra["google_parts"]` and
//! any `google_call_ids`. These preserve ordered Parts for
//! [thought signatures](https://ai.google.dev/gemini-api/docs/thought-signatures?generate-content=true)
//! and native function IDs. The signature can arrive on the final empty text
//! Part. Consume the entire stream with `GenericStreamDecoder<Google>` and
//! `StreamAccumulator` before continuing. Individual deltas carry their Parts
//! even when the signature has not arrived yet. Accumulated signed snapshots
//! without a `STOP` finish reason are marked `google_parts_incomplete` and
//! rejected on replay. A finish reason alone cannot prove transport completion.
//!
//! Only text, complete function calls and signature metadata are replayable.
//! Function arguments must be objects when present. Conversion rejects changes to the visible text or
//! calls while a snapshot is present. Treat the snapshot as opaque, trusted
//! history. The adapter cannot verify signatures or recover removed metadata.
//! Provide one named tool result per call in order, with its canonical
//! `tool_call_id`. Only native IDs go on the wire. Non-object tool results
//! are wrapped in a JSON object under `output`.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::convert::util::saturating_token_add;
use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use crate::convert::{StreamTextSemantics, StreamToolCallSemantics};
use crate::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Choice, Content, ContentPart, FinishReason,
    FunctionCall, ImageUrl, InputAudio, Message, Role, StreamChoice, StreamDelta,
    StreamFunctionDelta, StreamToolCallDelta, TokenUsage, ToolCall, ToolChoice, ToolChoiceMode,
    ToolType,
};

// ---------------------------------------------------------------------------
// Marker
// ---------------------------------------------------------------------------

/// Google Gemini / Vertex AI provider.
#[derive(Debug, Clone, Copy)]
pub struct Google;

// ---------------------------------------------------------------------------
// Wire types — request
// ---------------------------------------------------------------------------

/// Google-native request body for `generateContent`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional system instruction sent outside the main contents list.
    pub system_instruction: Option<GoogleContent>,
    /// Ordered request contents sent to the model.
    pub contents: Vec<GoogleContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sampling and output constraints.
    pub generation_config: Option<GoogleGenerationConfig>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    /// Tool declarations exposed to the model.
    pub tools: Vec<GoogleToolDeclaration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tool-use configuration.
    pub tool_config: Option<GoogleToolConfig>,
}

/// Generation configuration. The public MIME and schema fields represent both
/// the current text format and older Gemini request bodies.
#[derive(Clone, Debug, PartialEq)]
pub struct GoogleGenerationConfig {
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Nucleus sampling threshold.
    pub top_p: Option<f64>,
    /// Maximum number of output tokens to generate.
    pub max_output_tokens: Option<u32>,
    /// Sequences that should terminate generation.
    pub stop_sequences: Option<Vec<String>>,
    /// Desired MIME type for the response payload.
    pub response_mime_type: Option<Cow<'static, str>>,
    /// With `application/json`, serialized as `responseFormat.text.schema`.
    pub response_schema: Option<serde_json::Value>,
}

// Borrow potentially large schemas and stop sequences when serializing.
// The v1beta REST discovery document deprecates responseSchema in favor of
// responseFormat. Keep reading the old keys, but never mix the two formats.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfigWire<Stops, Mime, Schema> {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<Stops>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "response_mime_type")]
    response_mime_type: Option<Mime>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        alias = "responseJsonSchema",
        alias = "_responseJsonSchema",
        alias = "response_schema",
        alias = "response_json_schema"
    )]
    response_schema: Option<Schema>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "response_format")]
    response_format: Option<ResponseFormatWire<Schema>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResponseFormatWire<Schema> {
    text: TextFormatWire<Schema>,
}

#[derive(Serialize, Deserialize)]
#[serde(
    tag = "mimeType",
    rename_all = "SCREAMING_SNAKE_CASE",
    deny_unknown_fields
)]
enum TextFormatWire<Schema> {
    ApplicationJson {
        #[serde(skip_serializing_if = "Option::is_none")]
        schema: Option<Schema>,
    },
    TextPlain {},
}

impl Serialize for GoogleGenerationConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mime = self.response_mime_type.as_deref();
        let schema = self.response_schema.as_ref();
        let (response_mime_type, response_schema, response_format) = match mime {
            Some("application/json") => (
                None,
                None,
                Some(ResponseFormatWire {
                    text: TextFormatWire::ApplicationJson { schema },
                }),
            ),
            _ => (mime, schema, None),
        };
        GenerationConfigWire {
            temperature: self.temperature,
            top_p: self.top_p,
            max_output_tokens: self.max_output_tokens,
            stop_sequences: self.stop_sequences.as_deref(),
            response_mime_type,
            response_schema,
            response_format,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GoogleGenerationConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire =
            GenerationConfigWire::<Vec<String>, Cow<'static, str>, serde_json::Value>::deserialize(
                deserializer,
            )?;
        let (response_mime_type, response_schema) = match wire.response_format {
            Some(_) if wire.response_mime_type.is_some() || wire.response_schema.is_some() => {
                return Err(serde::de::Error::custom(
                    "responseFormat conflicts with legacy response MIME or schema fields",
                ));
            }
            Some(format) => match format.text {
                TextFormatWire::ApplicationJson { schema } => {
                    (Some(Cow::Borrowed("application/json")), schema)
                }
                TextFormatWire::TextPlain {} => (Some(Cow::Borrowed("text/plain")), None),
            },
            None => (wire.response_mime_type, wire.response_schema),
        };
        Ok(Self {
            temperature: wire.temperature,
            top_p: wire.top_p,
            max_output_tokens: wire.max_output_tokens,
            stop_sequences: wire.stop_sequences,
            response_mime_type,
            response_schema,
        })
    }
}

/// A content message in the Gemini wire format.
#[derive(Clone, Debug, Serialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct GoogleContent {
    /// Role label used by Gemini (`"user"` or `"model"`).
    ///
    /// Borrowed for the two Gemini defines and owned for anything else. It was
    /// `&'static str` with a deserializer that rejected every other value, so a
    /// role Google had not yet invented would have failed the whole response.
    pub role: Cow<'static, str>,
    /// Ordered parts that make up the content payload.
    pub parts: Vec<GooglePart>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl<'de> serde::Deserialize<'de> for GoogleContent {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};

        struct V;

        impl<'de> Visitor<'de> for V {
            type Value = GoogleContent;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a Google content object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<GoogleContent, A::Error> {
                let mut role: Option<Cow<'static, str>> = None;
                let mut parts: Option<Vec<GooglePart>> = None;
                let mut extra = serde_json::Map::new();

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "role" => {
                            let value: String = map.next_value()?;
                            role = Some(match value.as_str() {
                                "user" => Cow::Borrowed("user"),
                                "model" => Cow::Borrowed("model"),
                                _ => Cow::Owned(value),
                            });
                        }
                        "parts" => {
                            parts = Some(map.next_value()?);
                        }
                        // Keep unmodeled content fields on the native value.
                        other => {
                            extra.insert(other.to_owned(), map.next_value()?);
                        }
                    }
                }

                Ok(GoogleContent {
                    role: role.ok_or_else(|| de::Error::missing_field("role"))?,
                    parts: parts.ok_or_else(|| de::Error::missing_field("parts"))?,
                    extra,
                })
            }
        }

        deserializer.deserialize_map(V)
    }
}

/// A single part inside a `GoogleContent`.
///
/// Single-key parts and text or function calls with a `thoughtSignature`
/// sibling are supported. Other compound parts are rejected.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
#[non_exhaustive]
pub enum GooglePart {
    /// Plain text.
    Text(String),
    /// Inline binary data (e.g. images).
    InlineData(GoogleBlob),
    /// A function call emitted by the model.
    FunctionCall(GoogleFunctionCall),
    /// A function response sent to the model.
    FunctionResponse(GoogleFunctionResponse),
    /// Signature metadata without visible content.
    ThoughtSignature(String),
    /// A signed text increment. The final increment may be empty.
    #[serde(untagged)]
    SignedText {
        /// Visible text.
        text: String,
        /// Opaque signature for this Part.
        thought_signature: String,
    },
    /// A signed, complete function call.
    #[serde(untagged)]
    SignedFunctionCall {
        /// Proposed function call.
        function_call: GoogleFunctionCall,
        /// Opaque signature for this Part.
        thought_signature: String,
    },
}

/// Binary blob for inline data.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct GoogleBlob {
    /// MIME type for the inline data.
    pub mime_type: String,
    /// Base64-encoded payload.
    pub data: String,
}

/// Function call payload emitted by Gemini.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct GoogleFunctionCall {
    /// Name of the function the model wants to call.
    pub name: String,
    #[serde(
        default,
        deserialize_with = "object_args",
        skip_serializing_if = "serde_json::Value::is_null"
    )]
    /// Object-valued arguments. A missing field is stored as null so signed
    /// Parts can replay the omission, while canonical calls receive `{}`.
    pub args: serde_json::Value,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn object_args<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<serde_json::Value, D::Error> {
    serde_json::Map::deserialize(deserializer).map(serde_json::Value::Object)
}

impl GoogleFunctionCall {
    fn native_id(&self) -> Result<Option<&str>, ConvertError> {
        match self.extra.get("id") {
            None => Ok(None),
            Some(serde_json::Value::String(id)) if !id.is_empty() => Ok(Some(id)),
            _ => Err(ConvertError::InvalidField {
                field: "functionCall.id".into(),
                reason: "expected a nonempty native call ID".into(),
            }),
        }
    }

    fn require_complete_arguments(&self) -> Result<(), ConvertError> {
        // Non-null Vertex continuation markers use a different argument protocol.
        if [
            "partialArgs",
            "willContinue",
            "partial_args",
            "will_continue",
        ]
        .iter()
        .any(|key| self.extra.get(*key).is_some_and(|value| !value.is_null()))
        {
            return Err(ConvertError::UnsupportedFeature {
                feature: "Google partial function arguments".into(),
            });
        }
        Ok(())
    }
}

/// Function response payload sent back to Gemini.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct GoogleFunctionResponse {
    /// Native ID of the corresponding call, if the model supplied one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Name of the function this response corresponds to.
    pub name: String,
    /// JSON response payload returned by the tool.
    pub response: serde_json::Value,
}

/// Tool declarations wrapper.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleToolDeclaration {
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    /// Function declarations exposed to the model.
    pub function_declarations: Vec<GoogleFunctionDeclaration>,
    /// Enable Google Search grounding.
    ///
    /// When present, the model can use Google Search to ground its response
    /// in real-time web results. Usage: `Some(GoogleSearchRetrieval::default())`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub google_search_retrieval: Option<GoogleSearchRetrieval>,
}

/// Configuration for Google Search grounding.
///
/// When attached to a `GoogleToolDeclaration`, the model may use Google Search
/// results to ground its response. An empty struct enables the feature with
/// default settings.
///
/// ```rust,ignore
/// GoogleToolDeclaration {
///     function_declarations: vec![],
///     google_search_retrieval: Some(GoogleSearchRetrieval::default()),
/// }
/// ```
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleSearchRetrieval {
    /// Optional dynamic retrieval configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_retrieval_config: Option<GoogleDynamicRetrievalConfig>,
}

/// Dynamic retrieval configuration for Search grounding.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleDynamicRetrievalConfig {
    /// Retrieval mode. Currently only `"MODE_DYNAMIC"` is supported.
    #[serde(default = "default_dynamic_mode")]
    pub mode: Cow<'static, str>,
    /// Threshold for dynamic retrieval (0.0 – 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_threshold: Option<f64>,
}

fn default_dynamic_mode() -> Cow<'static, str> {
    Cow::Borrowed("MODE_DYNAMIC")
}

/// A single function declaration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleFunctionDeclaration {
    /// Function name exposed to the model.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Human-readable function description.
    pub description: Option<String>,
    /// JSON Schema describing the function parameters.
    pub parameters: serde_json::Value,
}

/// Tool-use configuration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleToolConfig {
    /// Function-calling policy for the request.
    pub function_calling_config: GoogleFunctionCallingConfig,
}

/// Function calling mode.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GoogleFunctionCallingConfig {
    /// Function-calling mode string understood by Gemini.
    pub mode: Cow<'static, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional allowlist of function names the model may call.
    pub allowed_function_names: Option<Vec<String>>,
}

// ---------------------------------------------------------------------------
// Wire types — response
// ---------------------------------------------------------------------------

/// Google-native response from `generateContent`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
#[non_exhaustive]
#[serde(rename_all = "camelCase")]
pub struct GoogleResponse {
    #[serde(default)]
    /// Candidate responses returned by Gemini.
    pub candidates: Vec<GoogleCandidate>,
    #[serde(default)]
    /// Token usage metadata when provided.
    pub usage_metadata: Option<GoogleUsageMetadata>,
    #[serde(default)]
    /// Model revision string returned by Gemini.
    pub model_version: Option<String>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A candidate in the response.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
#[non_exhaustive]
#[serde(rename_all = "camelCase")]
pub struct GoogleCandidate {
    /// Omitted for some filtered or failed candidates.
    #[serde(default, skip_serializing_if = "missing_content")]
    pub content: GoogleContent,
    #[serde(default)]
    /// Provider-specific finish reason string.
    pub finish_reason: Option<String>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn missing_content(content: &GoogleContent) -> bool {
    content.role.is_empty() && content.parts.is_empty() && content.extra.is_empty()
}

fn checked_response_id(
    mut extra: serde_json::Map<String, serde_json::Value>,
) -> Result<Option<String>, ConvertError> {
    // Neither envelope represents an empty success. Provider messages may
    // contain prompt text, so keep diagnostics independent of the payload.
    if extra.get("error").is_some_and(|error| !error.is_null()) {
        return Err(ConvertError::ProviderError {
            message: "Google returned an error envelope".into(),
        });
    }
    if extra
        .get("promptFeedback")
        .and_then(|feedback| feedback.get("blockReason"))
        .is_some_and(|reason| !reason.is_null())
    {
        return Err(ConvertError::ProviderError {
            message: "Google blocked the prompt (promptFeedback.blockReason)".into(),
        });
    }
    Ok(match extra.remove("responseId") {
        Some(serde_json::Value::String(id)) if !id.is_empty() => Some(id),
        _ => None,
    })
}

// An event can contain a sparse subset of candidates in any order. Never
// merge two candidates in one envelope into the same signed history.
fn indexed_candidates(
    candidates: Vec<GoogleCandidate>,
) -> impl Iterator<Item = Result<(u32, GoogleCandidate), ConvertError>> {
    let mut seen = std::collections::HashSet::new();
    candidates
        .into_iter()
        .enumerate()
        .map(move |(position, candidate)| {
            if missing_content(&candidate.content)
                && matches!(
                    candidate.finish_reason.as_deref(),
                    None | Some("" | "STOP" | "FINISH_REASON_UNSPECIFIED")
                )
            {
                return Err(ConvertError::InvalidField {
                    field: "candidates.content".into(),
                    reason: "missing content without a filter or failure reason".into(),
                });
            }
            let index = match candidate.extra.get("index") {
                Some(value) => value.as_u64().and_then(|i| u32::try_from(i).ok()),
                None => u32::try_from(position).ok(),
            }
            .filter(|index| seen.insert(*index))
            .ok_or_else(|| ConvertError::InvalidField {
                field: "candidates.index".into(),
                reason: "expected a distinct unsigned 32-bit index".into(),
            })?;
            if candidate.content.role != "model"
                && candidate
                    .content
                    .parts
                    .iter()
                    .any(GooglePart::needs_snapshot)
            {
                return Err(invalid_history());
            }
            Ok((index, candidate))
        })
}

/// Token usage metadata.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
#[non_exhaustive]
#[serde(rename_all = "camelCase")]
pub struct GoogleUsageMetadata {
    #[serde(default)]
    /// Prompt token count.
    pub prompt_token_count: Option<u32>,
    #[serde(default)]
    /// Output token count across all candidates.
    pub candidates_token_count: Option<u32>,
    #[serde(default)]
    /// Total token count for the request.
    pub total_token_count: Option<u32>,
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

impl GoogleUsageMetadata {
    fn into_usage(self) -> TokenUsage {
        let prompt = self.prompt_token_count.unwrap_or_default();
        let completion = self.candidates_token_count.unwrap_or_default();
        let total = self.total_token_count.unwrap_or_else(|| {
            // GenerateContent totals also include tool-use prompts and
            // thoughts. Cached tokens are already part of the prompt.
            ["toolUsePromptTokenCount", "thoughtsTokenCount"]
                .iter()
                .filter_map(|key| self.extra.get(*key)?.as_u64())
                .fold(saturating_token_add(prompt, completion), |total, count| {
                    saturating_token_add(total, u32::try_from(count).unwrap_or(u32::MAX))
                })
        });
        TokenUsage::new(prompt, completion, total)
    }
}

/// A streaming chunk from Gemini's `streamGenerateContent` endpoint.
///
/// Each chunk has the same shape as [`GoogleResponse`] but is emitted
/// incrementally.
pub type GoogleStreamChunk = GoogleResponse;

// ---------------------------------------------------------------------------
// ProviderMeta
// ---------------------------------------------------------------------------

impl ProviderMeta for Google {
    fn default_base_url() -> &'static str {
        "https://generativelanguage.googleapis.com"
    }

    fn chat_completions_path() -> &'static str {
        "/v1beta/models/{model}:generateContent"
    }
}

// ---------------------------------------------------------------------------
// IntoProviderRequest
// ---------------------------------------------------------------------------

impl IntoProviderRequest for Google {
    type Native = GoogleRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request_owned(request.clone())
    }

    fn into_provider_request_owned(request: ChatRequest) -> Result<Self::Native, ConvertError> {
        // Never silently discard native controls that affect logging, safety
        // or the output contract. Use typed ChatRequest fields where available.
        for key in [
            "cacheControl",
            "cache_control",
            "store",
            "generationConfig",
            "generation_config",
            "thinkingConfig",
            "thinking_config",
            "toolConfig",
            "tool_config",
            "safetySettings",
            "safety_settings",
            "responseFormat",
            "response_format",
            "responseMimeType",
            "response_mime_type",
            "responseSchema",
            "response_schema",
            "responseJsonSchema",
            "response_json_schema",
        ] {
            if request.extra.contains_key(key) {
                return Err(ConvertError::UnsupportedFeature {
                    feature: format!("Google {key} is not represented by this adapter").into(),
                });
            }
        }
        let mut system_parts = Vec::with_capacity(1);
        let mut contents = Vec::with_capacity(request.messages.len());

        let mut messages = request.messages.into_iter().peekable();
        while let Some(message) = messages.next() {
            if has_google_history(&message) {
                let parts = replay_parts(&message)?;
                let mut responses = Vec::new();
                if messages
                    .peek()
                    .is_some_and(|next| next.role == Role::Tool || !message.tool_calls.is_empty())
                {
                    // Parallel calls stay together in one model turn, followed
                    // by a single user turn with results in the same order.
                    for (native, call) in parts
                        .iter()
                        .filter_map(GooglePart::call)
                        .zip(&message.tool_calls)
                    {
                        let result = messages.next().ok_or_else(invalid_history)?;
                        if result.role != Role::Tool
                            || result.name.as_deref() != Some(&call.function.name)
                            || result.tool_call_id.as_deref() != Some(&call.id)
                            || has_google_history(&result)
                            || !matches!(result.content, Content::Text(_))
                        {
                            return Err(invalid_history());
                        }
                        responses.push(tool_response(
                            result,
                            native.native_id()?.map(str::to_owned),
                        )?);
                    }
                    if messages.peek().is_some_and(|next| next.role == Role::Tool) {
                        return Err(invalid_history());
                    }
                }
                contents.push(GoogleContent {
                    role: Cow::Borrowed("model"),
                    parts,
                    ..Default::default()
                });
                if !responses.is_empty() {
                    contents.push(GoogleContent {
                        role: Cow::Borrowed("user"),
                        parts: responses,
                        ..Default::default()
                    });
                }
                continue;
            }
            match message.role {
                Role::System | Role::Developer => {
                    let text = content_to_text_owned(message.content);
                    if !text.is_empty() {
                        system_parts.push(text);
                    }
                }
                Role::User | Role::Assistant => {
                    let role = match message.role {
                        Role::Assistant => Cow::Borrowed("model"),
                        _ => Cow::Borrowed("user"),
                    };

                    let mut parts = content_to_parts_owned(message.content)?;

                    // Append function calls for assistant messages
                    for tc in message.tool_calls {
                        if tc.function.name.is_empty() {
                            return Err(ConvertError::InvalidField {
                                field: "tool_calls.function.name".into(),
                                reason: "expected a nonempty name".into(),
                            });
                        }
                        let args: serde_json::Map<String, serde_json::Value> =
                            serde_json::from_str(&tc.function.arguments).map_err(|_| {
                                ConvertError::InvalidField {
                                    field: "tool_calls.function.arguments".into(),
                                    reason: "expected a JSON object".into(),
                                }
                            })?;
                        parts.push(GooglePart::FunctionCall(GoogleFunctionCall {
                            name: tc.function.name,
                            args: serde_json::Value::Object(args),
                            ..Default::default()
                        }));
                    }

                    contents.push(GoogleContent {
                        role,
                        parts,
                        ..Default::default()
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
                    contents.push(GoogleContent {
                        role: Cow::Borrowed("user"),
                        parts: vec![tool_response(message, None)?],
                        ..Default::default()
                    });
                }
            }
        }

        // Convert tools
        let tools: Vec<GoogleToolDeclaration> = if request.tools.is_empty() {
            Vec::new()
        } else {
            vec![GoogleToolDeclaration {
                function_declarations: request
                    .tools
                    .into_iter()
                    .map(|td| GoogleFunctionDeclaration {
                        name: td.function.name,
                        description: td.function.description,
                        parameters: td.function.parameters,
                    })
                    .collect(),
                google_search_retrieval: None,
            }]
        };

        // Convert tool_choice
        let tool_config = request.tool_choice.map(|tc| {
            let (mode, names) = match tc {
                ToolChoice::Mode(ToolChoiceMode::Auto) => (Cow::Borrowed("AUTO"), None),
                ToolChoice::Mode(ToolChoiceMode::Required) => (Cow::Borrowed("ANY"), None),
                ToolChoice::Mode(ToolChoiceMode::None) => (Cow::Borrowed("NONE"), None),
                ToolChoice::Specific { function, .. } => {
                    (Cow::Borrowed("ANY"), Some(vec![function.name]))
                }
            };
            GoogleToolConfig {
                function_calling_config: GoogleFunctionCallingConfig {
                    mode,
                    allowed_function_names: names,
                },
            }
        });

        // Response MIME type and schema for JSON mode / structured output
        let (response_mime_type, response_schema) = match request.response_format {
            Some(crate::types::ResponseFormat::JsonObject) => {
                (Some(Cow::Borrowed("application/json")), None)
            }
            Some(crate::types::ResponseFormat::JsonSchema { json_schema }) => (
                Some(Cow::Borrowed("application/json")),
                Some(json_schema.schema),
            ),
            Some(crate::types::ResponseFormat::Other(_)) => {
                return Err(ConvertError::UnsupportedFeature {
                    feature: "Google response format extension".into(),
                });
            }
            _ => (None, None),
        };

        Ok(GoogleRequest {
            system_instruction: if system_parts.is_empty() {
                None
            } else {
                Some(GoogleContent {
                    role: Cow::Borrowed("user"),
                    parts: vec![GooglePart::Text(system_parts.join("\n\n"))],
                    ..Default::default()
                })
            },
            contents,
            generation_config: Some(GoogleGenerationConfig {
                temperature: request.temperature,
                top_p: request.top_p,
                max_output_tokens: request.max_tokens,
                stop_sequences: request.stop,
                response_mime_type,
                response_schema,
            }),
            tools,
            tool_config,
        })
    }
}

// ---------------------------------------------------------------------------
// FromProviderResponse
// ---------------------------------------------------------------------------

impl FromProviderResponse for Google {
    type Native = GoogleResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        let id = checked_response_id(native.extra)?;
        let choices = indexed_candidates(native.candidates)
            .map(|candidate| {
                let (index, candidate) = candidate?;
                let parts = candidate.content.parts;
                let (text, tool_calls) = project_parts(&parts, index, &mut 0)?;
                check_call_ids(&tool_calls)?;
                let mut message = Message {
                    role: Role::Assistant,
                    content: Content::Text(text.unwrap_or_default()),
                    tool_calls,
                    ..Message::default()
                };
                if parts.iter().any(GooglePart::needs_snapshot) {
                    save_google_parts(
                        &mut message.extra,
                        parts
                            .into_iter()
                            .map(serde_json::to_value)
                            .collect::<Result<_, _>>()?,
                        &message.tool_calls,
                        candidate.finish_reason.as_deref() == Some("STOP"),
                    );
                }
                let (finish_reason, extra) =
                    google_finish(candidate.finish_reason, candidate.extra);
                Ok(Choice {
                    index,
                    message,
                    finish_reason,
                    reasoning_content: None,
                    extra,
                })
            })
            .collect::<Result<Vec<_>, ConvertError>>()?;

        Ok(ChatResponse {
            id,
            model: native
                .model_version
                .unwrap_or_else(|| "google-gemini".to_owned()),
            choices,
            usage: native.usage_metadata.map(GoogleUsageMetadata::into_usage),
            ..Default::default()
        })
    }
}

// ---------------------------------------------------------------------------
// FromProviderStreamEvent
// ---------------------------------------------------------------------------

impl FromProviderStreamEvent for Google {
    type Event = GoogleStreamChunk;

    fn uses_done_marker() -> bool {
        false
    }
    fn finishes_at_eof() -> bool {
        true
    }

    /// Gemini streams increments, not full-so-far snapshots.
    ///
    /// This crate declared `Snapshot` on the reasoning that each chunk is a
    /// whole `GenerateContentResponse` envelope. The envelope repeats; the text
    /// inside it does not. Google's own SDKs settle it — `python-genai` prints
    /// `chunk.text` with `end=''`, concatenating, and `js-genai` documents
    /// `generateContentStream` as yielding "chunks as they're generated".
    /// Under `Snapshot`, differencing dropped any chunk equal to what came
    /// before, so a model emitting `"ha"` twice returned `"ha"`.
    fn text_semantics() -> StreamTextSemantics {
        StreamTextSemantics::Delta
    }

    fn tool_call_semantics() -> StreamToolCallSemantics {
        StreamToolCallSemantics::Complete
    }

    fn from_stream_event_with_state(
        event: Self::Event,
        _raw: Option<&serde_json::Value>,
        state: &mut crate::convert::StreamConversionState,
    ) -> Result<Option<ChatStreamChunk>, ConvertError> {
        Self::stream_chunk(event, &mut state.google_tool_count)
    }

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        Self::stream_chunk(event, &mut 0)
    }
}

impl Google {
    fn stream_chunk(
        event: GoogleStreamChunk,
        next_call: &mut u32,
    ) -> Result<Option<ChatStreamChunk>, ConvertError> {
        // Each GoogleStreamChunk is a full GoogleResponse envelope carrying an
        // incremental payload. We map it to ChatStreamChunk the same way we'd
        // map a full response, but using StreamDelta instead of Message.
        let id = checked_response_id(event.extra)?;
        let choices: Vec<StreamChoice> = indexed_candidates(event.candidates)
            .map(|candidate| {
                let (index, candidate) = candidate?;
                let parts = candidate.content.parts;
                let (content, calls) = project_parts(&parts, index, next_call)?;
                check_call_ids(&calls)?;
                let tool_calls = calls
                    .into_iter()
                    .enumerate()
                    .map(|(i, call)| StreamToolCallDelta {
                        index: i as u32,
                        id: Some(call.id),
                        function: Some(StreamFunctionDelta {
                            name: Some(call.function.name),
                            arguments: Some(call.function.arguments),
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
                    .collect();
                let mut delta = StreamDelta {
                    role: Some(Role::Assistant),
                    content,
                    tool_calls,
                    ..Default::default()
                };
                // The signature can arrive after all visible text. Preserve
                // boundaries from the beginning, including unsigned Parts.
                if !parts.is_empty() {
                    delta
                        .extra
                        .insert(GOOGLE_PARTS.into(), serde_json::to_value(parts)?);
                }
                let mut choice = StreamChoice::new(index, delta);
                (choice.finish_reason, choice.extra) =
                    google_finish(candidate.finish_reason, candidate.extra);
                Ok(choice)
            })
            .collect::<Result<_, ConvertError>>()?;

        if choices.is_empty() && event.usage_metadata.is_none() {
            return Ok(None);
        }

        Ok(Some(ChatStreamChunk {
            id,
            model: event
                .model_version
                .unwrap_or_else(|| "google-gemini".to_owned()),
            choices,
            usage: event.usage_metadata.map(GoogleUsageMetadata::into_usage),
            ..Default::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub(crate) const GOOGLE_PARTS: &str = "google_parts";
const GOOGLE_CALL_IDS: &str = "google_call_ids";
const GOOGLE_INCOMPLETE: &str = "google_parts_incomplete";

fn has_google_history(message: &Message) -> bool {
    [GOOGLE_PARTS, GOOGLE_CALL_IDS, GOOGLE_INCOMPLETE]
        .iter()
        .any(|key| message.extra.contains_key(*key))
}

impl GooglePart {
    fn call(&self) -> Option<&GoogleFunctionCall> {
        match self {
            Self::FunctionCall(call)
            | Self::SignedFunctionCall {
                function_call: call,
                ..
            } => Some(call),
            _ => None,
        }
    }

    fn signature(&self) -> Option<&str> {
        match self {
            Self::ThoughtSignature(signature)
            | Self::SignedText {
                thought_signature: signature,
                ..
            }
            | Self::SignedFunctionCall {
                thought_signature: signature,
                ..
            } => Some(signature),
            _ => None,
        }
    }

    fn needs_snapshot(&self) -> bool {
        self.signature().is_some()
            || self
                .call()
                .is_some_and(|call| call.extra.contains_key("id"))
    }
}

fn check_call_ids(calls: &[ToolCall]) -> Result<(), ConvertError> {
    let mut seen = std::collections::HashSet::new();
    if calls
        .iter()
        .any(|call| call.id.is_empty() || !seen.insert(&call.id))
    {
        return Err(ConvertError::InvalidField {
            field: "functionCall.id".into(),
            reason: "expected distinct nonempty call IDs".into(),
        });
    }
    Ok(())
}

fn project_parts(
    parts: &[GooglePart],
    index: u32,
    next_call: &mut u32,
) -> Result<(Option<String>, Vec<ToolCall>), ConvertError> {
    let replayable = parts.iter().any(GooglePart::needs_snapshot);
    let mut text = None;
    let mut calls = Vec::new();
    for part in parts {
        if part.signature().is_some_and(str::is_empty) {
            return Err(ConvertError::InvalidField {
                field: "thoughtSignature".into(),
                reason: "expected a nonempty signature".into(),
            });
        }
        match part {
            GooglePart::Text(value) | GooglePart::SignedText { text: value, .. } => {
                text.get_or_insert_with(String::new).push_str(value);
            }
            GooglePart::FunctionCall(call)
            | GooglePart::SignedFunctionCall {
                function_call: call,
                ..
            } => {
                call.require_complete_arguments()?;
                if (!call.args.is_object() && !call.args.is_null()) || call.name.is_empty() {
                    return Err(ConvertError::UnsupportedFeature {
                        feature: "Google requires named calls with object arguments".into(),
                    });
                }
                let id = call
                    .native_id()?
                    .map_or_else(|| format!("google_call_{index}_{next_call}"), str::to_owned);
                *next_call =
                    next_call
                        .checked_add(1)
                        .ok_or_else(|| ConvertError::UnsupportedFeature {
                            feature: "Google tool identity limit".into(),
                        })?;
                calls.push(ToolCall {
                    id,
                    r#type: ToolType::Function,
                    function: FunctionCall {
                        name: call.name.clone(),
                        arguments: if call.args.is_null() {
                            "{}".to_owned()
                        } else {
                            serde_json::to_string(&call.args)?
                        },
                    },
                });
            }
            GooglePart::ThoughtSignature(_) => {}
            GooglePart::InlineData(_) | GooglePart::FunctionResponse(_) if replayable => {
                return Err(ConvertError::UnsupportedFeature {
                    feature: "Google continuation with unsupported Parts".into(),
                });
            }
            _ => {}
        }
    }
    Ok((text, calls))
}

pub(crate) fn save_google_parts(
    extra: &mut serde_json::Map<String, serde_json::Value>,
    parts: Vec<serde_json::Value>,
    calls: &[ToolCall],
    complete: bool,
) {
    if !parts.iter().any(|part| {
        part.get("thoughtSignature").is_some() || part.pointer("/functionCall/id").is_some()
    }) {
        return;
    }
    extra.insert(GOOGLE_PARTS.into(), parts.into());
    if !complete {
        extra.insert(GOOGLE_INCOMPLETE.into(), true.into());
    }
    if !calls.is_empty() {
        // Local IDs link canonical tool results. Never add one to a native Part.
        extra.insert(
            GOOGLE_CALL_IDS.into(),
            calls.iter().map(|call| call.id.clone()).collect(),
        );
    }
}

fn invalid_history() -> ConvertError {
    ConvertError::InvalidField {
        field: GOOGLE_PARTS.into(),
        reason: "expected unchanged Google assistant history and matching tool calls".into(),
    }
}

fn replay_parts(message: &Message) -> Result<Vec<GooglePart>, ConvertError> {
    let raw = message
        .extra
        .get(GOOGLE_PARTS)
        .ok_or_else(invalid_history)?;
    let parts: Vec<GooglePart> =
        serde_json::from_value(raw.clone()).map_err(|_| invalid_history())?;
    if message.role != Role::Assistant
        || message.extra.contains_key(GOOGLE_INCOMPLETE)
        || !parts.iter().any(GooglePart::needs_snapshot)
        || serde_json::to_value(&parts)? != *raw
    {
        return Err(invalid_history());
    }
    let (text, calls) = project_parts(&parts, 0, &mut 0)?;
    if message.content != Content::Text(text.unwrap_or_default())
        || message.tool_calls.len() != calls.len()
        || message.reasoning_content.is_some()
        || message.name.is_some()
        || message.tool_call_id.is_some()
    {
        return Err(invalid_history());
    }
    check_call_ids(&message.tool_calls)?;
    let ids = match message.extra.get(GOOGLE_CALL_IDS) {
        Some(serde_json::Value::Array(ids)) if ids.len() == calls.len() => ids.as_slice(),
        None if calls.is_empty() => &[],
        _ => return Err(invalid_history()),
    };
    for (((expected, actual), id), native) in calls
        .iter()
        .zip(&message.tool_calls)
        .zip(ids)
        .zip(parts.iter().filter_map(GooglePart::call))
    {
        if expected.function != actual.function
            || id.as_str() != Some(actual.id.as_str())
            || native.native_id()?.is_some_and(|value| value != actual.id)
        {
            return Err(invalid_history());
        }
    }
    Ok(parts)
}

fn tool_response(message: Message, id: Option<String>) -> Result<GooglePart, ConvertError> {
    let name = message.name.ok_or_else(|| ConvertError::MissingField {
        field: "name (required by Google Gemini for tool-result messages)".into(),
    })?;
    let text = content_to_text_owned(message.content);
    let response = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    // GenerateContent FunctionResponse.response is a Struct. Preserve an
    // existing result object and wrap text, scalars and arrays as output.
    let response = if response.is_object() {
        response
    } else {
        serde_json::json!({"output":response})
    };
    Ok(GooglePart::FunctionResponse(GoogleFunctionResponse {
        id,
        name,
        response,
    }))
}

fn content_to_parts_owned(content: Content) -> Result<Vec<GooglePart>, ConvertError> {
    match content {
        // Absent content carries no parts.
        Content::None => Ok(Vec::new()),
        Content::Text(text) => {
            if text.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![GooglePart::Text(text)])
            }
        }
        Content::Parts(parts) => parts.into_iter().map(part_to_google_owned).collect(),
    }
}

fn part_to_google_owned(part: ContentPart) -> Result<GooglePart, ConvertError> {
    match part {
        ContentPart::Text { text } => Ok(GooglePart::Text(text)),
        ContentPart::ImageUrl { image_url } => image_url_to_google_part(&image_url),
        ContentPart::InputAudio { input_audio } => Ok(audio_to_google_part(&input_audio)),
    }
}

fn image_url_to_google_part(image_url: &ImageUrl) -> Result<GooglePart, ConvertError> {
    if let Some((media_type, data)) = image_url.parse_data_uri() {
        Ok(GooglePart::InlineData(GoogleBlob {
            mime_type: media_type.to_owned(),
            data: data.to_owned(),
        }))
    } else {
        Err(ConvertError::UnsupportedFeature {
            feature: "Google Gemini requires inline base64 data URIs for images; \
                      convert HTTP URLs to data URIs before calling into_provider_request"
                .into(),
        })
    }
}

fn audio_to_google_part(input_audio: &InputAudio) -> GooglePart {
    let mime = match input_audio.format.as_str() {
        "wav" => "audio/wav",
        "mp3" => "audio/mp3",
        "pcm16" => "audio/pcm",
        other => other,
    };
    GooglePart::InlineData(GoogleBlob {
        mime_type: mime.to_owned(),
        data: input_audio.data.clone(),
    })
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

fn google_finish(
    reason: Option<String>,
    mut fields: serde_json::Map<String, serde_json::Value>,
) -> (
    Option<FinishReason>,
    serde_json::Map<String, serde_json::Value>,
) {
    let mut extra = serde_json::Map::new();
    if let Some(ratings) = fields.remove("safetyRatings") {
        extra.insert("safetyRatings".into(), ratings);
    }
    let finish = reason.map(|value| match value.as_str() {
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "RECITATION"
        | "IMAGE_RECITATION"
        | "MODEL_ARMOR"
        | "ESCALATION" => {
            extra.insert(
                "google_finish_reason".into(),
                serde_json::Value::String(value),
            );
            FinishReason::ContentFilter
        }
        _ => FinishReason::Other(value),
    });
    (finish, extra)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::IntoProviderRequest;
    use crate::types::{FunctionDef, ToolChoiceFunction, ToolDefinition};

    #[test]
    fn converts_tool_definitions() {
        let request = ChatRequest {
            model: "gemini-1.5".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("Check weather".to_owned()),
                ..Message::default()
            }],
            tools: vec![ToolDefinition {
                r#type: ToolType::Function,
                function: FunctionDef {
                    name: "get_weather".to_owned(),
                    description: Some("Get weather".to_owned()),
                    parameters: serde_json::json!({"type": "object"}),
                    strict: false,
                },
            }],
            tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Auto)),
            ..ChatRequest::default()
        };

        let native = Google::into_provider_request(&request).unwrap();
        assert_eq!(native.tools.len(), 1);
        assert_eq!(native.tools[0].function_declarations[0].name, "get_weather");
        assert!(native.tool_config.is_some());
        assert_eq!(
            native
                .tool_config
                .as_ref()
                .unwrap()
                .function_calling_config
                .mode,
            "AUTO"
        );
    }

    #[test]
    fn converts_specific_tool_choice() {
        let request = ChatRequest {
            model: "gemini-1.5".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("Do it".to_owned()),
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

        let native = Google::into_provider_request(&request).unwrap();
        let config = native.tool_config.unwrap();
        assert_eq!(config.function_calling_config.mode, "ANY");
        assert_eq!(
            config.function_calling_config.allowed_function_names,
            Some(vec!["my_fn".to_owned()])
        );
    }

    #[test]
    fn response_with_function_call() {
        let response: GoogleResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8}
        }))
        .expect("valid google response");

        let canonical = Google::from_provider_response(response).expect("must convert");
        assert_eq!(canonical.choices[0].message.tool_calls.len(), 1);
        assert_eq!(
            canonical.choices[0].message.tool_calls[0].function.name,
            "get_weather"
        );
    }

    #[test]
    fn tool_result_maps_to_function_response() {
        let request = ChatRequest {
            model: "gemini-1.5".to_owned(),
            messages: vec![
                Message {
                    role: Role::User,
                    content: Content::Text("Weather?".to_owned()),
                    ..Message::default()
                },
                Message {
                    role: Role::Tool,
                    content: Content::Text("{\"temp\": 22}".to_owned()),
                    name: Some("get_weather".to_owned()),
                    ..Message::default()
                },
            ],
            ..ChatRequest::default()
        };

        let native = Google::into_provider_request(&request).unwrap();
        assert_eq!(native.contents.len(), 2);
        assert!(matches!(
            &native.contents[1].parts[0],
            GooglePart::FunctionResponse(function_response) if function_response.name == "get_weather"
        ));
    }

    #[test]
    fn json_mode_sets_response_mime_type() {
        let request = ChatRequest {
            model: "gemini-1.5".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("As JSON".to_owned()),
                ..Message::default()
            }],
            response_format: Some(crate::types::ResponseFormat::JsonObject),
            ..ChatRequest::default()
        };

        let native = Google::into_provider_request(&request).unwrap();
        assert_eq!(
            native
                .generation_config
                .as_ref()
                .unwrap()
                .response_mime_type
                .as_deref(),
            Some("application/json")
        );
    }

    #[test]
    fn safety_maps_to_content_filter() {
        let response: GoogleResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "blocked"}]},
                "finishReason": "SAFETY"
            }]
        }))
        .expect("valid response");

        let canonical = Google::from_provider_response(response).expect("must convert");
        assert_eq!(
            canonical.choices[0].finish_reason,
            Some(FinishReason::ContentFilter)
        );
    }

    #[test]
    fn stream_chunk_type_alias_works() {
        // GoogleStreamChunk is a type alias for GoogleResponse
        let chunk: GoogleStreamChunk = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "partial"}]},
                "finishReason": null
            }]
        }))
        .expect("valid stream chunk");

        assert_eq!(chunk.candidates.len(), 1);
    }

    // --- Semantic correctness tests ---

    #[test]
    fn response_id_is_none_for_google() {
        let response: GoogleResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "hello"}]},
                "finishReason": "STOP"
            }],
            "modelVersion": "gemini-1.5-pro"
        }))
        .unwrap();

        let canonical = Google::from_provider_response(response).unwrap();
        assert!(
            canonical.id.is_none(),
            "Google responses should not fabricate an id"
        );
    }

    #[test]
    fn stream_id_is_none_for_google() {
        let chunk: GoogleStreamChunk = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "hi"}]},
                "finishReason": null
            }]
        }))
        .unwrap();

        let canonical = Google::from_stream_event(chunk).unwrap().unwrap();
        assert!(
            canonical.id.is_none(),
            "Google stream chunks should not fabricate an id"
        );
    }

    #[test]
    fn missing_tool_name_errors_instead_of_defaulting() {
        let request = ChatRequest {
            model: "gemini-1.5".to_owned(),
            messages: vec![Message {
                role: Role::Tool,
                content: Content::Text("result".to_owned()),
                name: None, // missing!
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let err = Google::into_provider_request(&request).unwrap_err();
        assert!(
            err.to_string().contains("name"),
            "expected MissingField for name, got: {err}"
        );
    }

    #[test]
    fn non_data_uri_image_errors_instead_of_silently_dropping() {
        let request = ChatRequest {
            model: "gemini-1.5".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Parts(vec![ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/image.png".to_owned(),
                        detail: None,
                    },
                }]),
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let err = Google::into_provider_request(&request).unwrap_err();
        assert!(
            err.to_string().contains("data URI"),
            "expected UnsupportedFeature for non-data-URI image, got: {err}"
        );
    }
}
