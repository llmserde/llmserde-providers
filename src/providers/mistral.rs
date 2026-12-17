//! Mistral API provider.
//!
//! Requests use the canonical [`ChatRequest`] shape. [Reasoning responses]
//! can interleave thinking and answer chunks, even in a single stream event.
//! The decoder joins each channel separately, exposing only answer text as
//! content. Thinking text goes to `reasoning_content`. Unsupported chunks such
//! as references inside thinking fail the whole response or stream event.
//! Signed or annotated thinking blocks are also retained in
//! `extra["mistral_thinking_blocks"]`
//! on the message or individual delta. The stream accumulator joins text only
//! for these blocks. Capture the original payload for exact multi-turn replay.
//!
//! [Reasoning responses]: https://docs.mistral.ai/inference/conversations/reasoning

mod decode;

use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use crate::types::{ChatRequest, ChatResponse, ChatStreamChunk};

/// Marker type for Mistral API.
#[derive(Debug, Clone, Copy)]
pub struct Mistral;

use crate::providers::wire::wire_type;

wire_type!(MistralChatRequest, ChatRequest, "request body");
wire_type!(
    MistralChatResponse,
    ChatResponse,
    "response body",
    deserialize_with = "decode::response"
);
wire_type!(
    MistralStreamChunk,
    ChatStreamChunk,
    "streaming chunk",
    deserialize_with = "decode::stream"
);

impl ProviderMeta for Mistral {
    fn default_base_url() -> &'static str {
        "https://api.mistral.ai/v1"
    }

    fn chat_completions_path() -> &'static str {
        "/chat/completions"
    }
}

impl IntoProviderRequest for Mistral {
    type Native = MistralChatRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Ok(MistralChatRequest(request.clone()))
    }

    /// Zero-clone: Mistral's wire shape is the canonical shape.
    fn into_provider_request_owned(request: ChatRequest) -> Result<Self::Native, ConvertError> {
        Ok(MistralChatRequest(request))
    }
}

impl FromProviderResponse for Mistral {
    type Native = MistralChatResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        Ok(native.into_inner())
    }
}

impl FromProviderStreamEvent for Mistral {
    type Event = MistralStreamChunk;

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        Ok(Some(event.into_inner()))
    }
}
