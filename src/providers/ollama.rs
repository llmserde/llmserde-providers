//! Ollama — two distinct APIs, two adapters.
//!
//! Ollama exposes both an OpenAI-compatible surface and its own native one.
//! They differ in endpoint, request shape, response shape and streaming
//! transport, so this module offers one adapter for each rather than a single
//! type that mixes them:
//!
//! | | [`OllamaOpenAi`] | [`OllamaChat`] |
//! |---|---|---|
//! | Endpoint | `/v1/chat/completions` | `/api/chat` |
//! | Request | canonical [`ChatRequest`] | [`OllamaChatRequest`] |
//! | Response | canonical [`ChatResponse`] | [`OllamaChatResponse`] |
//! | Streaming | SSE | NDJSON, one object per line |
//! | `think`, `options`, `format`, `keep_alive` | not available | available |
//!
//! A single adapter previously targeted `/v1/chat/completions` while adding
//! `think` and `options` to the body. Ollama's compatibility documentation does
//! not promise that endpoint accepts native fields, so the combination was not
//! a contract either API offers.
//!
//! For native tool continuation, keep the full returned assistant message.
//! `extra["ollama_native_tool_ids"]` records which canonical IDs came from
//! Ollama, including IDs that resemble a local fallback. Both Ollama request
//! adapters consume this metadata. Clear it when moving to another provider.
//! The native adapter sends `tool_name` for every linked result and echoes
//! `id` / `tool_call_id` only for identified native calls. Calls without IDs
//! use `ollama-tool-{index}` locally, counting across NDJSON records. IDs must
//! be distinct within a turn. Native `function.index` is separate from call
//! identity and is omitted from canonical replay.
//!
//! # Native usage
//!
//! ```rust,no_run
//! use llmserde_providers::providers::ollama::{OllamaChat, OllamaChatRequest, OllamaOptions};
//! use llmserde_providers::convert::IntoProviderRequest;
//! use llmserde_providers::types::{ChatRequest, Content, Message, Role};
//!
//! let canonical = ChatRequest {
//!     model: "qwen3-coder:latest".into(),
//!     messages: vec![Message {
//!         role: Role::User,
//!         content: Content::Text("Explain ownership in Rust in one sentence.".into()),
//!         ..Message::default()
//!     }],
//!     ..Default::default()
//! };
//!
//! let mut native: OllamaChatRequest = OllamaChat::into_provider_request(&canonical).unwrap();
//! // Thinking is unsupported on qwen3-coder by default; disable it for speed.
//! native.think = Some(false);
//! native.options = Some(OllamaOptions { num_ctx: Some(8192), ..Default::default() });
//!
//! let json = serde_json::to_string(&native).unwrap();
//! ```

use serde::{Deserialize, Serialize};

use crate::convert::StreamToolCallSemantics;
use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use crate::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Choice, Content, FinishReason, FunctionCall,
    Message, Role, StreamChoice, StreamDelta, StreamFunctionDelta, StreamToolCallDelta, TokenUsage,
    ToolCall, ToolType,
};

// ── Marker types ─────────────────────────────────────────────────────────────

/// Marker for Ollama's **OpenAI-compatible** API at `/v1/chat/completions`.
///
/// Uses OpenAI-shaped chat requests/responses and SSE streaming. Native
/// `reasoning` maps to canonical `reasoning_content`; the original extra stays
/// observable on each response/chunk. Equal aliases mean one value; conflicting
/// non-null aliases or non-string values are rejected. Assistant history emits
/// `reasoning` only. Clear retained `extra["reasoning"]` before editing or
/// removing canonical reasoning. Accumulation is not a full native archive.
///
/// Contract: <https://github.com/ollama/ollama/blob/v0.33.3/openai/openai.go>.
/// Ollama's own compatibility
/// documentation does not promise that native fields such as `think` or
/// `options` are accepted here, so they are not offered on this adapter.
///
/// Use [`OllamaChat`] when you need those.
#[derive(Debug, Clone, Copy)]
pub struct OllamaOpenAi;

use crate::providers::reasoning::resolve_reasoning;
use crate::providers::wire::wire_type;

wire_type!(OllamaOpenAiRequest, ChatRequest, "request body");
wire_type!(OllamaOpenAiResponse, ChatResponse, "response body");
wire_type!(OllamaOpenAiStreamChunk, ChatStreamChunk, "streaming chunk");

/// Marker for Ollama's **native** API at `/api/chat`.
///
/// A different endpoint with a different request shape, a different response
/// shape, and NDJSON streaming rather than SSE. This is where `think`,
/// `options`, `keep_alive` and `format` actually live.
#[derive(Debug, Clone, Copy)]
pub struct OllamaChat;

/// Runtime generation options forwarded to the OllamaChat model layer.
///
/// Sent as the `options` object on the native `/api/chat` endpoint. These
/// control low-level inference parameters beyond what the OpenAI-compatible
/// surface exposes, which is why they belong to [`OllamaChat`] rather than
/// [`OllamaOpenAi`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct OllamaOptions {
    /// Context window size in tokens. Defaults to the model's built-in value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,

    /// Fixed random seed for reproducible output. `None` is non-deterministic.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    /// Sampling temperature override (0.0–2.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,

    /// Top-p (nucleus) sampling override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,

    /// Top-k sampling. `0` disables it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,

    /// Repetition penalty. `1.0` is no penalty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f64>,

    /// Extra stop sequences beyond the canonical `stop` field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Additional native generation options, retained as JSON values.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// ── Native /api/chat types ───────────────────────────────────────────────────

/// Request body for Ollama's native `/api/chat` endpoint.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct OllamaChatRequest {
    /// The canonical request fields (model, messages, tools, …).
    #[serde(flatten)]
    pub base: ChatRequest,

    /// Request a boolean thinking mode. Models may enforce a minimum level.
    /// For named levels from `/api/show`, set `ChatRequest.extra["think"]`
    /// to the exact string instead and leave this field unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think: Option<bool>,

    /// Low-level runtime options forwarded to the model layer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<OllamaOptions>,

    /// Structured-output format: `"json"`, or a JSON Schema value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<serde_json::Value>,

    /// How long to keep the model loaded after the request, e.g. `"5m"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
}

/// One message in a native `/api/chat` response.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct OllamaChatMessage {
    /// Speaker role, normally `"assistant"`.
    #[serde(default)]
    pub role: String,
    /// Message text.
    #[serde(default)]
    pub content: String,
    /// Extended thinking output, when `think` was enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Tool calls emitted by the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<OllamaToolCall>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One entry of a native `/api/chat` `message.tool_calls` array.
///
/// Ollama accepts object arguments and an optional `id` in the flattened
/// extras. Older payloads may only identify the tool by name.
/// [Native Go types](https://github.com/ollama/ollama/blob/1d3e7b7cc6b70af7816cf832f30f6901d66a06bb/api/types.go#L211-L237).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct OllamaToolCall {
    /// The function the model wants to run.
    #[serde(default)]
    pub function: OllamaFunctionCall,
    /// Includes the optional native call `id` and any other untyped fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The function payload of a native Ollama tool call.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct OllamaFunctionCall {
    /// Function name selected by the model.
    #[serde(default)]
    pub name: String,
    /// Arguments as a JSON **object**.
    ///
    /// This is the one place Ollama differs from OpenAI in a way that cannot be
    /// papered over: OpenAI sends `arguments` as a JSON-encoded *string*, and
    /// the canonical [`FunctionCall`] follows it.
    /// Conversion re-encodes in both directions.
    #[serde(default)]
    pub arguments: serde_json::Value,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

pub(crate) const NATIVE_IDS: &str = "ollama_native_tool_ids";
pub(crate) const NATIVE_ID_MARKER: &str = "ollama_native_id";

impl OllamaToolCall {
    fn native_id(&self) -> Result<Option<&str>, ConvertError> {
        match self.extra.get("id") {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(serde_json::Value::String(id)) => Ok((!id.is_empty()).then_some(id)),
            _ => Err(ConvertError::InvalidField {
                field: "message.tool_calls[].id".into(),
                reason: "expected a string or null".into(),
            }),
        }
    }
}

fn check_distinct_ids<'a>(ids: impl Iterator<Item = &'a str>) -> Result<(), ConvertError> {
    let mut seen = std::collections::HashSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(ConvertError::UnsupportedFeature {
                feature: "ambiguous Ollama tool IDs within one assistant turn".into(),
            });
        }
    }
    Ok(())
}

/// Re-encode Ollama's object arguments as the canonical JSON string.
///
/// A missing `arguments` decodes to `Value::Null`; the canonical form of "no
/// arguments" is `{}`, not the string `"null"`, which no tool runner parses.
fn encode_arguments(arguments: &serde_json::Value) -> String {
    if arguments.is_null() {
        return "{}".to_owned();
    }
    serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_owned())
}

/// Move a message's canonical tool calls into `extra` in Ollama's shape.
///
/// Replaying an assistant turn that called a tool is the normal way to give a
/// model its own history back. The canonical [`ToolCall`] serializes
/// `arguments` as a JSON-encoded *string* — OpenAI's shape — and Ollama
/// unmarshals that field into a map, so sending it verbatim is rejected with
/// HTTP 400 and the conversation cannot continue.
///
/// `Message::tool_calls` is `skip_serializing_if = "Vec::is_empty"` and
/// `Message::extra` is `#[serde(flatten)]`, so emptying the former and writing
/// `extra["tool_calls"]` puts a correctly-shaped `tool_calls` key on the wire
/// in its place.
fn rewrite_tool_calls_for_ollama(
    message: &mut Message,
    native_ids: &std::collections::HashSet<String>,
) {
    if message.tool_calls.is_empty() {
        return;
    }

    let calls: Vec<serde_json::Value> = std::mem::take(&mut message.tool_calls)
        .into_iter()
        .map(|call| {
            // An unparseable argument string is the caller's own value; passing
            // it through as a JSON string keeps the failure at the provider,
            // where the message is actionable, rather than dropping it here.
            let arguments = serde_json::from_str::<serde_json::Value>(&call.function.arguments)
                .unwrap_or(serde_json::Value::String(call.function.arguments));
            let mut wire = serde_json::json!({
                "function": { "name": call.function.name, "arguments": arguments }
            });
            if native_ids.contains(&call.id) {
                wire["id"] = call.id.into();
            }
            wire
        })
        .collect();

    message
        .extra
        .insert("tool_calls".to_owned(), serde_json::Value::Array(calls));
}

/// Response body from Ollama's native `/api/chat` endpoint.
///
/// Also the shape of each NDJSON line when streaming: intermediate lines carry
/// `done: false` and a partial `message`, and the final line carries
/// `done: true` with the token counts.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct OllamaChatResponse {
    /// Model that produced the response.
    #[serde(default)]
    pub model: String,
    /// RFC 3339 creation timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    /// The assistant message, or the delta when streaming.
    #[serde(default)]
    pub message: OllamaChatMessage,
    /// Whether generation has finished.
    #[serde(default)]
    pub done: bool,
    /// Why generation stopped, e.g. `"stop"` or `"length"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    /// Prompt tokens evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<u32>,
    /// Completion tokens generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<u32>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl OllamaChatResponse {
    /// The vendor's message when this line is an error rather than a response.
    ///
    /// Ollama commits an HTTP 200 before generation starts, so a runner crash
    /// or a model that fails to load arrives as `{"error": "…"}` on the NDJSON
    /// stream. Every other field of this type has a `#[serde(default)]`, so
    /// such a line decodes cleanly into an all-empty response whose `error`
    /// lands in `extra` — an empty chunk that normalization then drops,
    /// leaving a failed generation looking like an idle stream.
    fn provider_error(&self) -> Option<&str> {
        self.extra.get("error").map(|value| match value {
            serde_json::Value::String(message) => message.as_str(),
            serde_json::Value::Object(object) => object
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("malformed Ollama error payload"),
            _ => "malformed Ollama error payload",
        })
    }

    /// Map Ollama's `done_reason` onto the canonical finish reasons.
    fn finish_reason(&self) -> Option<FinishReason> {
        match self.done_reason.as_deref() {
            Some("stop") => Some(FinishReason::Stop),
            Some("length") => Some(FinishReason::Length),
            // An unrecognised reason still means generation stopped, and the
            // provider's own wording is worth keeping.
            Some(other) => Some(FinishReason::Other(other.to_owned())),
            None if self.done => Some(FinishReason::Stop),
            None => None,
        }
    }

    fn usage(&self) -> Option<TokenUsage> {
        match (self.prompt_eval_count, self.eval_count) {
            (None, None) => None,
            (prompt, completion) => {
                let prompt = prompt.unwrap_or(0);
                let completion = completion.unwrap_or(0);
                Some(TokenUsage::new(
                    prompt,
                    completion,
                    prompt.saturating_add(completion),
                ))
            }
        }
    }
}

/// Wraps an already prepared body unchanged. Use
/// [`OllamaChat::into_provider_request`] for canonical history, so tool
/// arguments, IDs and provider metadata are converted for the native API.
impl From<ChatRequest> for OllamaChatRequest {
    fn from(base: ChatRequest) -> Self {
        Self {
            base,
            think: None,
            options: None,
            format: None,
            keep_alive: None,
        }
    }
}

// ── OpenAI-compatible surface ────────────────────────────────────────────────

impl ProviderMeta for OllamaOpenAi {
    fn default_base_url() -> &'static str {
        "http://localhost:11434/v1"
    }

    fn chat_completions_path() -> &'static str {
        "/chat/completions"
    }
}

impl IntoProviderRequest for OllamaOpenAi {
    type Native = OllamaOpenAiRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request_owned(request.clone())
    }

    fn into_provider_request_owned(mut request: ChatRequest) -> Result<Self::Native, ConvertError> {
        for message in &mut request.messages {
            message.extra.remove(NATIVE_IDS);
            resolve_reasoning(
                &mut message.reasoning_content,
                &message.extra,
                "messages[].reasoning",
            )?;
            message.extra.remove("reasoning_content");
            if let Some(reasoning) = message.reasoning_content.take() {
                message
                    .extra
                    .insert("reasoning".into(), serde_json::Value::String(reasoning));
            }
        }
        Ok(OllamaOpenAiRequest(request))
    }
}

impl FromProviderResponse for OllamaOpenAi {
    type Native = OllamaOpenAiResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        let mut response = native.into_inner();
        for choice in &mut response.choices {
            resolve_reasoning(
                &mut choice.message.reasoning_content,
                &choice.message.extra,
                "choices[].message.reasoning",
            )?;
        }
        Ok(response)
    }
}

impl FromProviderStreamEvent for OllamaOpenAi {
    type Event = OllamaOpenAiStreamChunk;

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        let mut chunk = event.into_inner();
        for choice in &mut chunk.choices {
            resolve_reasoning(
                &mut choice.delta.reasoning_content,
                &choice.delta.extra,
                "choices[].delta.reasoning",
            )?;
        }
        Ok(Some(chunk))
    }
}

// ── Native /api/chat surface ─────────────────────────────────────────────────

impl ProviderMeta for OllamaChat {
    fn default_base_url() -> &'static str {
        "http://localhost:11434"
    }

    fn chat_completions_path() -> &'static str {
        "/api/chat"
    }
}

impl IntoProviderRequest for OllamaChat {
    type Native = OllamaChatRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request_owned(request.clone())
    }

    /// Promotes a boolean `extra["think"]` to the typed field, and rewrites
    /// replayed tool calls into Ollama's object-arguments shape.
    fn into_provider_request_owned(request: ChatRequest) -> Result<Self::Native, ConvertError> {
        let mut base = request;
        // Native generation controls live under options, not Chat's root.
        let mut options = match base.extra.remove("options") {
            None => serde_json::Map::new(),
            Some(serde_json::Value::Object(options)) => options,
            Some(_) => {
                return Err(ConvertError::UnsupportedFeature {
                    feature: "Ollama options must be an object".into(),
                })
            }
        };
        for (name, value) in [
            (
                "temperature",
                base.temperature.take().map(serde_json::Value::from),
            ),
            ("top_p", base.top_p.take().map(serde_json::Value::from)),
            (
                "num_predict",
                base.max_tokens.take().map(serde_json::Value::from),
            ),
            ("stop", base.stop.take().map(serde_json::Value::from)),
        ] {
            if let Some(value) = value {
                if options.contains_key(name) {
                    return Err(ConvertError::UnsupportedFeature {
                        feature: format!("conflicting Ollama options.{name}").into(),
                    });
                }
                options.insert(name.into(), value);
            }
        }
        let options = if options.is_empty() {
            None
        } else {
            Some(
                serde_json::from_value(serde_json::Value::Object(options)).map_err(|_| {
                    ConvertError::UnsupportedFeature {
                        feature: "invalid Ollama options".into(),
                    }
                })?,
            )
        };
        if let Some(format) = base.response_format.take() {
            use crate::types::ResponseFormat;
            let format = match format {
                ResponseFormat::Other(_) => {
                    return Err(ConvertError::UnsupportedFeature {
                        feature: "unknown Ollama response_format".into(),
                    })
                }
                ResponseFormat::Text => None,
                ResponseFormat::JsonObject => Some(serde_json::json!("json")),
                ResponseFormat::JsonSchema { json_schema } => Some(json_schema.schema),
            };
            if base.extra.contains_key("format") {
                return Err(ConvertError::UnsupportedFeature {
                    feature: "conflicting Ollama format".into(),
                });
            }
            if let Some(format) = format {
                base.extra.insert("format".into(), format);
            }
        }
        if base.tool_choice.is_some() || base.tools.iter().any(|tool| tool.function.strict) {
            return Err(ConvertError::UnsupportedFeature {
                feature: "Ollama native tool_choice / strict tool enforcement".into(),
            });
        }
        let mut names = std::collections::HashMap::new();
        for message in &mut base.messages {
            let native_ids: std::collections::HashSet<String> = message
                .extra
                .remove(NATIVE_IDS)
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            check_distinct_ids(message.tool_calls.iter().map(|call| call.id.as_str()))?;
            for call in &message.tool_calls {
                names.insert(
                    call.id.clone(),
                    (call.function.name.clone(), native_ids.contains(&call.id)),
                );
            }
            if let Some(id) = &message.tool_call_id {
                let (name, native) =
                    names
                        .get(id)
                        .ok_or_else(|| ConvertError::UnsupportedFeature {
                            feature: "Ollama tool result requires preceding identified call".into(),
                        })?;
                message
                    .extra
                    .insert("tool_name".into(), name.clone().into());
                if !native {
                    message.tool_call_id = None;
                }
            }
            if let Some(thinking) = message.reasoning_content.take() {
                message.extra.insert("thinking".into(), thinking.into());
            }
            rewrite_tool_calls_for_ollama(message, &native_ids);
        }
        let think = match base.extra.get("think").and_then(|value| value.as_bool()) {
            Some(flag) => {
                base.extra.remove("think");
                Some(flag)
            }
            // Ollama also accepts model-defined names and null. Preserve
            // these in extra so the public boolean field remains compatible.
            None => None,
        };

        let format = base.extra.remove("format");
        Ok(OllamaChatRequest {
            base,
            think,
            options,
            format,
            keep_alive: None,
        })
    }
}

impl FromProviderResponse for OllamaChat {
    type Native = OllamaChatResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        if let Some(message) = native.provider_error() {
            return Err(ConvertError::ProviderError {
                message: message.into(),
            });
        }

        let finish_reason = native.finish_reason();
        let usage = native.usage();

        let mut message = Message {
            role: Role::Assistant,
            content: Content::Text(native.message.content.clone()),
            reasoning_content: native.message.thinking.clone(),
            ..Message::default()
        };
        let mut native_ids = Vec::new();
        for (index, call) in native.message.tool_calls.iter().enumerate() {
            let id = match call.native_id()? {
                Some(id) => {
                    native_ids.push(serde_json::Value::String(id.to_owned()));
                    id.to_owned()
                }
                None => format!("ollama-tool-{index}"),
            };
            message.tool_calls.push(ToolCall {
                id,
                r#type: ToolType::Function,
                function: FunctionCall {
                    name: call.function.name.clone(),
                    arguments: encode_arguments(&call.function.arguments),
                },
            });
        }
        check_distinct_ids(message.tool_calls.iter().map(|call| call.id.as_str()))?;
        if !native_ids.is_empty() {
            message.extra.insert(NATIVE_IDS.into(), native_ids.into());
        }
        message.role = match native.message.role.as_str() {
            "user" => Role::User,
            "system" => Role::System,
            _ => Role::Assistant,
        };

        let mut choice = Choice::new(0, message);
        choice.finish_reason = finish_reason;
        choice.reasoning_content = native.message.thinking.clone();

        let mut response = ChatResponse::new(native.model.clone(), vec![choice]);
        response.usage = usage;
        Ok(response)
    }
}

impl FromProviderStreamEvent for OllamaChat {
    /// Native streaming is NDJSON: one [`OllamaChatResponse`] per line, not
    /// SSE. Feed each line to the decoder rather than an SSE frame parser.
    type Event = OllamaChatResponse;

    fn is_terminal_event(event: &Self::Event) -> bool {
        event.done
    }

    fn uses_done_marker() -> bool {
        false
    }

    fn tool_call_semantics() -> StreamToolCallSemantics {
        StreamToolCallSemantics::Complete
    }

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        Self::from_stream_event_with_state(event, None, &mut Default::default())
    }

    fn from_stream_event_with_state(
        event: Self::Event,
        _raw: Option<&serde_json::Value>,
        state: &mut crate::convert::StreamConversionState,
    ) -> Result<Option<ChatStreamChunk>, ConvertError> {
        if let Some(message) = event.provider_error() {
            return Err(ConvertError::ProviderError {
                message: message.into(),
            });
        }

        let finish_reason = if event.done {
            event.finish_reason()
        } else {
            None
        };
        let usage = if event.done { event.usage() } else { None };

        let mut delta = StreamDelta::default();
        if !event.message.content.is_empty() {
            delta.content = Some(event.message.content.clone());
        }
        delta.reasoning_content = event.message.thinking.clone();
        if !event.message.role.is_empty() {
            delta.role = Some(Role::Assistant);
        }
        // The index is positional within *this* line. `tool_call_semantics()`
        // tells the decoder to renumber onto a stream-wide sequence rather than
        // merge two unrelated calls that both arrived first in their own line.
        for (index, call) in event.message.tool_calls.iter().enumerate() {
            let native_id = call.native_id()?;
            let id = native_id.map_or_else(
                || format!("ollama-tool-{}", state.ollama_tool_count),
                str::to_owned,
            );
            state.ollama_tool_count = state.ollama_tool_count.checked_add(1).ok_or_else(|| {
                ConvertError::UnsupportedFeature {
                    feature: "Ollama tool identity limit".into(),
                }
            })?;
            let mut tool = StreamToolCallDelta {
                index: index as u32,
                id: Some(id),
                function: Some(StreamFunctionDelta {
                    name: Some(call.function.name.clone()),
                    arguments: Some(encode_arguments(&call.function.arguments)),
                    ..Default::default()
                }),
                ..Default::default()
            };
            if native_id.is_some() {
                tool.extra.insert(NATIVE_ID_MARKER.into(), true.into());
            }
            delta.tool_calls.push(tool);
        }
        check_distinct_ids(
            delta
                .tool_calls
                .iter()
                .filter_map(|call| call.id.as_deref()),
        )?;

        let mut choice = StreamChoice::new(0, delta);
        choice.finish_reason = finish_reason;

        let mut chunk = ChatStreamChunk::new(event.model.clone(), vec![choice]);
        chunk.usage = usage;
        Ok(Some(chunk))
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::{IntoProviderRequest, ProviderMeta};
    use crate::types::{Message, Role};
    use serde_json::json;

    fn basic_request() -> ChatRequest {
        ChatRequest {
            model: "qwen3-coder:latest".into(),
            messages: vec![Message {
                role: Role::User,
                content: crate::types::Content::Text("hello".into()),
                name: None,
                tool_calls: vec![],
                tool_call_id: None,
                reasoning_content: None,
                cache_control: None,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn provider_meta() {
        assert_eq!(
            OllamaOpenAi::default_base_url(),
            "http://localhost:11434/v1"
        );
        assert_eq!(OllamaOpenAi::chat_completions_path(), "/chat/completions");
    }

    #[test]
    fn into_provider_request_preserves_fields() {
        let req = basic_request();
        let native = OllamaChat::into_provider_request(&req).unwrap();
        assert_eq!(native.base.model, "qwen3-coder:latest");
        assert_eq!(native.think, None);
        assert_eq!(native.options, None);
    }

    #[test]
    fn into_provider_request_promotes_think_from_extra() {
        let mut req = basic_request();
        req.extra.insert("think".into(), json!(false));
        let native = OllamaChat::into_provider_request(&req).unwrap();
        assert_eq!(native.think, Some(false));
        assert!(!native.base.extra.contains_key("think"));
    }

    #[test]
    fn into_provider_request_preserves_non_boolean_think_in_extra() {
        let mut req = basic_request();
        req.extra.insert("think".into(), json!("false"));
        let native = OllamaChat::into_provider_request(&req).unwrap();
        assert_eq!(native.think, None);
        assert_eq!(native.base.extra.get("think"), Some(&json!("false")));
    }

    #[test]
    fn ollama_request_serializes_correctly() {
        let mut req = basic_request();
        req.temperature = Some(0.7);
        let mut native = OllamaChat::into_provider_request(&req).unwrap();
        native.think = Some(false);
        native.options = Some(OllamaOptions {
            num_ctx: Some(8192),
            seed: Some(42),
            ..Default::default()
        });

        let json = serde_json::to_value(&native).unwrap();
        assert_eq!(json["model"], "qwen3-coder:latest");
        assert_eq!(json["think"], false);
        assert_eq!(json["options"]["num_ctx"], 8192);
        assert_eq!(json["options"]["seed"], 42);
        assert!(json.get("temperature").is_none());
        // Explicit native options replace options supplied through canonical conversion.
        assert_eq!(json["options"]["num_ctx"], 8192);
    }

    #[test]
    fn ollama_options_skips_none_fields() {
        let opts = OllamaOptions {
            num_ctx: Some(4096),
            ..Default::default()
        };
        let json = serde_json::to_value(&opts).unwrap();
        assert_eq!(json["num_ctx"], 4096);
        assert!(json.get("seed").is_none());
        assert!(json.get("temperature").is_none());
    }

    #[test]
    fn from_provider_response_is_passthrough() {
        use crate::types::{Choice, FinishReason, Message, Role};

        let response = ChatResponse {
            id: Some("chatcmpl-test".into()),
            model: "qwen3-coder:latest".into(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: crate::types::Content::Text("pong".into()),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    reasoning_content: None,
                    cache_control: None,
                    ..Default::default()
                },
                finish_reason: Some(FinishReason::Stop),
                reasoning_content: None,
                ..Default::default()
            }],
            usage: None,
            ..Default::default()
        };
        let result = OllamaOpenAi::from_provider_response(response.clone().into()).unwrap();
        assert_eq!(result, response);
    }

    #[test]
    fn from_stream_event_is_passthrough() {
        use crate::types::{StreamChoice, StreamDelta};

        let chunk = ChatStreamChunk {
            id: Some("chatcmpl-stream".into()),
            model: "qwen3-coder:latest".into(),
            choices: vec![StreamChoice {
                index: 0,
                delta: StreamDelta {
                    role: None,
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
        let result = OllamaOpenAi::from_stream_event(chunk.clone().into()).unwrap();
        assert_eq!(result, Some(chunk));
    }

    #[test]
    fn from_convert_to_ollama_request() {
        let req = basic_request();
        let native: OllamaChatRequest = req.clone().into();
        assert_eq!(native.base.model, req.model);
        assert!(native.think.is_none());
    }

    /// The documented `/api/chat` tool-call response, verbatim from
    /// `ollama/ollama` `docs/api.md`.
    fn tool_call_line(done: bool) -> serde_json::Value {
        json!({
            "model": "llama3.2",
            "created_at": "2025-07-07T20:22:19.184789Z",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "function": { "name": "get_weather", "arguments": { "city": "Tokyo" } } }
                ]
            },
            "done": done
        })
    }

    #[test]
    fn native_tool_calls_reach_the_canonical_response() {
        // They were decoded and then dropped on the floor: both conversions
        // copied text and thinking and never looked at `message.tool_calls`,
        // while the README advertised Ollama tool calling as supported. A model
        // correctly requesting a tool produced an empty assistant message.
        let native: OllamaChatResponse = serde_json::from_value(tool_call_line(true)).unwrap();
        assert_eq!(native.message.tool_calls.len(), 1);

        let response = OllamaChat::from_provider_response(native).unwrap();
        let calls = &response.choices[0].message.tool_calls;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        // Canonical arguments are a JSON *string*; Ollama sends an object.
        assert_eq!(calls[0].function.arguments, r#"{"city":"Tokyo"}"#);
        assert!(!calls[0].id.is_empty(), "a call needs a usable identifier");
    }

    #[test]
    fn native_tool_calls_reach_the_stream_delta() {
        let native: OllamaChatResponse = serde_json::from_value(tool_call_line(false)).unwrap();
        let chunk = OllamaChat::from_stream_event(native).unwrap().unwrap();
        let calls = &chunk.choices[0].delta.tool_calls;
        assert_eq!(calls.len(), 1);
        let function = calls[0].function.as_ref().unwrap();
        assert_eq!(function.name.as_deref(), Some("get_weather"));
        assert_eq!(function.arguments.as_deref(), Some(r#"{"city":"Tokyo"}"#));
    }

    #[test]
    fn a_mid_stream_error_object_is_an_error_not_an_empty_chunk() {
        // Ollama commits HTTP 200 before generation starts, so a runner crash
        // arrives as a payload. Every field of OllamaChatResponse has a serde
        // default, so this line decoded into an all-empty response whose
        // `error` landed in `extra`; normalization then dropped the empty chunk
        // and returned Ok(None), making a failed generation look idle.
        let line = json!({ "error": "model requires more system memory" });
        let native: OllamaChatResponse = serde_json::from_value(line).unwrap();

        let error = OllamaChat::from_stream_event(native.clone()).unwrap_err();
        assert!(
            matches!(&error, ConvertError::ProviderError { message } if message.contains("system memory")),
            "unexpected error: {error}"
        );
        // The non-streaming path has the same shape and the same trap.
        assert!(matches!(
            OllamaChat::from_provider_response(native),
            Err(ConvertError::ProviderError { .. })
        ));
    }

    #[test]
    fn an_ordinary_chunk_with_an_unrelated_error_field_still_decodes() {
        // The error check must key on the documented field, not on anything
        // that merely looks like it, or a future `error_count` breaks decoding.
        let line = json!({
            "model": "llama3.2",
            "message": { "role": "assistant", "content": "hi" },
            "error_recovery_attempts": 0,
            "done": false
        });
        let native: OllamaChatResponse = serde_json::from_value(line).unwrap();
        let chunk = OllamaChat::from_stream_event(native).unwrap().unwrap();
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("hi"));
    }

    #[test]
    fn replayed_tool_calls_go_out_in_ollamas_object_shape() {
        // Ollama unmarshals `arguments` into a map. Sending the canonical
        // JSON-encoded string -- OpenAI's shape -- is rejected with HTTP 400,
        // so an assistant turn could not be replayed into history at all.
        let mut request = basic_request();
        request.messages.push(Message {
            role: Role::Assistant,
            content: crate::types::Content::Text(String::new()),
            tool_calls: vec![ToolCall {
                id: "ollama-tool-0".into(),
                r#type: ToolType::Function,
                function: FunctionCall {
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Toronto"}"#.into(),
                },
            }],
            ..Message::default()
        });

        let native = OllamaChat::into_provider_request(&request).unwrap();
        let wire = serde_json::to_value(&native).unwrap();
        let calls = &wire["messages"][1]["tool_calls"];
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(
            calls[0]["function"]["arguments"],
            json!({"city": "Toronto"})
        );
        assert!(
            calls[0]["function"]["arguments"].is_object(),
            "arguments must be an object on the wire, not a string"
        );
    }
}

#[cfg(test)]
mod native_request_regressions {
    use super::*;
    use serde_json::json;

    #[test]
    fn maps_controls_and_original_schema_to_native_fields() {
        let request = serde_json::from_value(json!({"model":"m","messages":[],"temperature":0.1,"top_p":0.8,"max_tokens":12,"stop":["end"],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"integer","minimum":0},"strict":true}}})).unwrap();
        let native = OllamaChat::into_provider_request(&request).unwrap();
        let wire = serde_json::to_value(native).unwrap();
        assert_eq!(
            wire["options"],
            json!({"temperature":0.1,"top_p":0.8,"num_predict":12,"stop":["end"]})
        );
        assert_eq!(wire["format"], json!({"type":"integer","minimum":0}));
        for field in [
            "temperature",
            "top_p",
            "max_tokens",
            "stop",
            "response_format",
        ] {
            assert!(wire.get(field).is_none());
        }
    }

    #[test]
    fn conflicts_and_unpromised_tool_constraints_are_refused() {
        for extra in [
            json!({"temperature":0.1,"options":{"temperature":0.2}}),
            json!({"options":[]}),
            json!({"tool_choice":"required"}),
            json!({"format":"json","response_format":{"type":"text"}}),
        ] {
            let mut value = json!({"model":"m","messages":[]});
            value
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let request = serde_json::from_value(value).unwrap();
            assert!(OllamaChat::into_provider_request(&request).is_err());
        }
    }

    #[test]
    fn canonical_tool_result_and_thinking_continue_natively() {
        let request = serde_json::from_value(json!({"model":"m","messages":[
            {"role":"assistant","content":"","reasoning_content":"thought","tool_calls":[{"id":"local-id","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}}]},
            {"role":"tool","tool_call_id":"local-id","content":"sunny"}]})).unwrap();
        let wire =
            serde_json::to_value(OllamaChat::into_provider_request(&request).unwrap()).unwrap();
        assert_eq!(wire["messages"][0]["thinking"], "thought");
        assert_eq!(
            wire["messages"][0]["tool_calls"][0]["function"]["arguments"],
            json!({"city":"Paris"})
        );
        assert_eq!(wire["messages"][1]["tool_name"], "weather");
        assert!(wire["messages"][1].get("tool_call_id").is_none());
    }
}

#[cfg(test)]
mod hostile_continuation {
    use super::*;
    #[test]
    fn received_thinking_survives_message_replay() {
        for thinking in [None, Some(""), Some("réflexion 😀\nexacte")] {
            let native: OllamaChatResponse = serde_json::from_value(serde_json::json!({
                "model":"m", "done":true,
                "message":{"role":"assistant", "content":"answer", "thinking":thinking}
            }))
            .unwrap();
            let response = OllamaChat::from_provider_response(native).unwrap();
            let choice = &response.choices[0];
            assert_eq!(choice.reasoning_content.as_deref(), thinking);
            assert_eq!(choice.message.reasoning_content.as_deref(), thinking);
            let request: ChatRequest = serde_json::from_value(serde_json::json!({
                "model":"m", "messages":[choice.message.clone()]
            }))
            .unwrap();
            let wire =
                serde_json::to_value(OllamaChat::into_provider_request(&request).unwrap()).unwrap();
            match thinking {
                Some(text) => assert_eq!(wire["messages"][0]["thinking"], text),
                None => assert!(wire["messages"][0].get("thinking").is_none()),
            }
        }
    }

    #[test]
    fn duplicate_ids_in_one_assistant_turn_are_ambiguous() {
        let request = serde_json::from_value(serde_json::json!({"model":"m","messages":[
            {"role":"assistant","content":"","tool_calls":[
                {"id":"same","type":"function","function":{"name":"first","arguments":"{}"}},
                {"id":"same","type":"function","function":{"name":"second","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"same","content":"result"}]}))
        .unwrap();
        assert!(OllamaChat::into_provider_request(&request).is_err());
    }
}
