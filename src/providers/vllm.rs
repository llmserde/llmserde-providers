//! vLLM's `/v1/chat/completions` adapter, available with `openai`.
//!
//! Shared chat fields, tools, response formats and request extras use the
//! OpenAI-shaped canonical types. vLLM's native `reasoning` field is mapped to
//! canonical `reasoning_content`; the original native field stays in `extra`.
//! The legacy `reasoning_content` spelling is also accepted. Equal non-null
//! spellings mean one value, unequal spellings are rejected, and null means no
//! reasoning text. Other non-string reasoning values are rejected.
//!
//! Requests encode reasoning as `reasoning`, not the legacy spelling. When
//! editing a received message, clear its retained `extra["reasoning"]` before
//! replacing or removing canonical reasoning. Conflicting non-null values are
//! rejected rather than silently choosing between the edited and native views.
//!
//! Native extras survive response/event conversion, but the generic accumulator
//! only assembles modeled fields. Capture original JSON/events separately for
//! wire replay: an accumulated response is not a full native transcript archive.
//! Model, template and server configuration still determine supported features;
//! this adapter does not cover vLLM's other APIs or validate tool arguments.
//!
//! Contract: <https://docs.vllm.ai/en/latest/features/reasoning_outputs/>.

use serde_json::Value;

use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
    StreamTextSemantics, StreamToolCallSemantics,
};
use crate::providers::reasoning::resolve_reasoning;
use crate::providers::wire::wire_type;
use crate::types::{ChatRequest, ChatResponse, ChatStreamChunk};

/// Marker for vLLM's Chat Completions surface, including reasoning conversion.
#[derive(Debug, Clone, Copy)]
pub struct Vllm;

wire_type!(VllmChatRequest, ChatRequest, "request body");
wire_type!(VllmChatResponse, ChatResponse, "response body");
wire_type!(VllmStreamChunk, ChatStreamChunk, "streaming chunk");

impl ProviderMeta for Vllm {
    fn default_base_url() -> &'static str {
        "http://localhost:8000/v1"
    }

    fn chat_completions_path() -> &'static str {
        "/chat/completions"
    }
}

impl IntoProviderRequest for Vllm {
    type Native = VllmChatRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request_owned(request.clone())
    }

    fn into_provider_request_owned(mut request: ChatRequest) -> Result<Self::Native, ConvertError> {
        for message in &mut request.messages {
            resolve_reasoning(
                &mut message.reasoning_content,
                &message.extra,
                "messages[].reasoning",
            )?;
            // A manually constructed extra map may also carry the legacy key.
            // Resolve it above, then emit only vLLM's current native spelling.
            message.extra.remove("reasoning_content");
            if let Some(reasoning) = message.reasoning_content.take() {
                message
                    .extra
                    .insert("reasoning".into(), Value::String(reasoning));
            }
        }
        Ok(VllmChatRequest(request))
    }
}

impl FromProviderResponse for Vllm {
    type Native = VllmChatResponse;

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

impl FromProviderStreamEvent for Vllm {
    type Event = VllmStreamChunk;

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

    fn text_semantics() -> StreamTextSemantics {
        StreamTextSemantics::Delta
    }

    fn tool_call_semantics() -> StreamToolCallSemantics {
        StreamToolCallSemantics::Fragmented
    }
}
