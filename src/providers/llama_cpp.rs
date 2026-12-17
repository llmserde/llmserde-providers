//! llama.cpp compatibility module.
//!
//! llama.cpp is close enough to OpenAI's wire format that the canonical
//! [`ChatRequest`] still does most of the work, but it also exposes request and
//! response fields that are useful enough to model explicitly.
//!
//! # Usage
//!
//! ```rust,no_run
//! use llmserde_providers::convert::IntoProviderRequest;
//! use llmserde_providers::providers::llama_cpp::{LlamaCpp, LlamaCppReasoningFormat, LlamaCppRequest};
//! use llmserde_providers::types::{ChatRequest, Content, Message, Role};
//!
//! let canonical = ChatRequest {
//!     model: "Qwen3-Coder-30B".into(),
//!     messages: vec![Message {
//!         role: Role::User,
//!         content: Content::Text("Return a JSON object with a summary field.".into()),
//!         ..Default::default()
//!     }],
//!     ..Default::default()
//! };
//!
//! let mut native: LlamaCppRequest = LlamaCpp::into_provider_request(&canonical).unwrap();
//! native.reasoning_format = Some(LlamaCppReasoningFormat::Deepseek);
//! native.parse_tool_calls = Some(true);
//! native.chat_template_kwargs = Some(
//!     serde_json::json!({"enable_thinking": false})
//!         .as_object()
//!         .unwrap()
//!         .clone(),
//! );
//!
//! let json = serde_json::to_string(&native).unwrap();
//! ```

use serde::{Deserialize, Serialize};

use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use crate::types::{ChatRequest, ChatResponse, ChatStreamChunk, ResponseFormat};

/// Marker type for llama.cpp's OpenAI-compatible server.
///
/// The typed request and response structs in this module expose llama.cpp
/// fields that do not fit cleanly into the canonical OpenAI subset.
#[derive(Debug, Clone, Copy)]
pub struct LlamaCpp;

/// Arbitrary keyword arguments forwarded to llama.cpp's chat-template engine.
pub type LlamaCppChatTemplateKwargs = serde_json::Map<String, serde_json::Value>;

/// Request-side reasoning controls exposed by llama.cpp.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum LlamaCppReasoningFormat {
    #[default]
    /// Let llama.cpp choose the model's default reasoning mode.
    Auto,
    #[serde(rename = "none")]
    /// Disable provider-side reasoning formatting.
    None,
    /// Use DeepSeek-compatible reasoning tags.
    Deepseek,
    /// Use the legacy DeepSeek reasoning tag format.
    DeepseekLegacy,
}

/// llama.cpp-specific response-format encoding.
///
/// llama.cpp accepts a raw `schema` object rather than OpenAI's nested
/// `json_schema` wrapper, so canonical [`ResponseFormat::JsonSchema`] values
/// are normalized into this representation during conversion.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LlamaCppResponseFormat {
    /// Unstructured text output.
    Text,
    /// JSON object output, optionally constrained by a schema.
    JsonObject {
        #[serde(skip_serializing_if = "Option::is_none")]
        /// Optional schema used to constrain the JSON object output.
        schema: Option<serde_json::Value>,
    },
    /// JSON output constrained by a raw schema object.
    JsonSchema {
        /// JSON Schema document sent directly to llama.cpp.
        schema: serde_json::Value,
    },
}

/// Per-request timing metrics reported by llama.cpp responses.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct LlamaCppTimings {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tokens served from the prompt cache.
    pub cache_n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Number of prompt tokens evaluated.
    pub prompt_n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Total prompt processing time in milliseconds.
    pub prompt_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Average prompt processing time per token in milliseconds.
    pub prompt_per_token_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Prompt processing throughput in tokens per second.
    pub prompt_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Number of completion tokens predicted.
    pub predicted_n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Total completion generation time in milliseconds.
    pub predicted_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Average completion generation time per token in milliseconds.
    pub predicted_per_token_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Completion generation throughput in tokens per second.
    pub predicted_per_second: Option<f64>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Typed llama.cpp request body for `/v1/chat/completions`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LlamaCppRequest {
    #[serde(flatten)]
    /// Canonical request fields shared with OpenAI-compatible providers.
    pub base: ChatRequest,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// llama.cpp-specific response-format encoding.
    pub response_format: Option<LlamaCppResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Extra variables injected into the selected chat template.
    pub chat_template_kwargs: Option<LlamaCppChatTemplateKwargs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Provider-specific reasoning control mode.
    pub reasoning_format: Option<LlamaCppReasoningFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Force reasoning tags to remain open in the rendered output.
    pub thinking_forced_open: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Ask llama.cpp to parse tool calls from assistant text.
    pub parse_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Allow multiple tool calls in a single completion.
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Request per-token timing metrics in streamed responses.
    pub timings_per_token: Option<bool>,
}

impl From<ChatRequest> for LlamaCppRequest {
    fn from(mut base: ChatRequest) -> Self {
        // Only move formats we can represent completely. The flattened base
        // emits extended formats (including json_object with a schema) intact.
        let response_format = match base.response_format.take() {
            Some(ResponseFormat::Text) => Some(LlamaCppResponseFormat::Text),
            Some(ResponseFormat::JsonObject) => {
                Some(LlamaCppResponseFormat::JsonObject { schema: None })
            }
            Some(ResponseFormat::JsonSchema { json_schema }) => {
                Some(LlamaCppResponseFormat::JsonSchema {
                    schema: json_schema.schema,
                })
            }
            other => {
                base.response_format = other;
                None
            }
        };
        Self {
            base,
            response_format,
            chat_template_kwargs: None,
            reasoning_format: None,
            thinking_forced_open: None,
            parse_tool_calls: None,
            parallel_tool_calls: None,
            timings_per_token: None,
        }
    }
}

/// Typed llama.cpp response body with optional timing metrics.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct LlamaCppChatResponse {
    #[serde(flatten)]
    /// Canonical response fields shared with OpenAI-compatible providers.
    pub base: ChatResponse,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional llama.cpp timing metrics.
    pub timings: Option<LlamaCppTimings>,
    #[serde(flatten)]
    /// Additional llama.cpp-specific response fields.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl LlamaCppChatResponse {
    /// Wrap a canonical response as a typed llama.cpp response.
    ///
    /// `timings` and `extra` are left empty; assign them directly afterwards.
    #[must_use]
    pub fn new(base: ChatResponse) -> Self {
        Self {
            base,
            timings: None,
            extra: serde_json::Map::new(),
        }
    }
}

/// Typed llama.cpp streaming event.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct LlamaCppStreamChunk {
    #[serde(flatten)]
    /// Canonical streaming chunk fields.
    pub base: ChatStreamChunk,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional llama.cpp timing metrics.
    pub timings: Option<LlamaCppTimings>,
    #[serde(flatten)]
    /// Additional llama.cpp-specific streaming fields.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn take_bool(extra: &mut serde_json::Map<String, serde_json::Value>, key: &str) -> Option<bool> {
    let value = extra.get(key).and_then(|value| value.as_bool())?;
    extra.remove(key);
    Some(value)
}

fn take_object(
    extra: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<LlamaCppChatTemplateKwargs> {
    let value = extra.remove(key)?;
    match value {
        serde_json::Value::Object(map) => Some(map),
        _ => {
            // Not an object — put it back.
            extra.insert(key.to_owned(), value);
            None
        }
    }
}

fn take_reasoning_format(
    extra: &mut serde_json::Map<String, serde_json::Value>,
) -> Option<LlamaCppReasoningFormat> {
    let value = extra.remove("reasoning_format")?;
    serde_json::from_value::<LlamaCppReasoningFormat>(value).ok()
}

impl ProviderMeta for LlamaCpp {
    fn default_base_url() -> &'static str {
        "http://localhost:8080/v1"
    }

    fn chat_completions_path() -> &'static str {
        "/chat/completions"
    }
}

impl IntoProviderRequest for LlamaCpp {
    type Native = LlamaCppRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request_owned(request.clone())
    }

    /// Owned conversion — avoids cloning the base request.
    fn into_provider_request_owned(request: ChatRequest) -> Result<Self::Native, ConvertError> {
        let mut native = LlamaCppRequest::from(request);
        native.chat_template_kwargs = take_object(&mut native.base.extra, "chat_template_kwargs");
        native.reasoning_format = take_reasoning_format(&mut native.base.extra);
        native.thinking_forced_open = take_bool(&mut native.base.extra, "thinking_forced_open");
        native.parse_tool_calls = take_bool(&mut native.base.extra, "parse_tool_calls");
        native.parallel_tool_calls = take_bool(&mut native.base.extra, "parallel_tool_calls");
        native.timings_per_token = take_bool(&mut native.base.extra, "timings_per_token");
        Ok(native)
    }
}

impl FromProviderResponse for LlamaCpp {
    type Native = LlamaCppChatResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        Ok(native.base)
    }
}

impl FromProviderStreamEvent for LlamaCpp {
    type Event = LlamaCppStreamChunk;

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        Ok(Some(event.base))
    }
}

impl LlamaCppStreamChunk {
    /// Wrap a canonical streaming chunk as a typed llama.cpp event.
    ///
    /// `timings` and `extra` are left empty; assign them directly afterwards.
    #[must_use]
    pub fn new(base: ChatStreamChunk) -> Self {
        Self {
            base,
            timings: None,
            extra: serde_json::Map::new(),
        }
    }
}
