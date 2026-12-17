use crate::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use crate::types::{ChatRequest, ChatResponse, ChatStreamChunk};
use crate::wire_controls::{WireControl, WireSurface};

/// Marker type for OpenAI's hosted API and documented OpenAI-compatible
/// targets that match the canonical wire format closely enough to reuse it.
///
/// Use this marker with a custom base URL for targets such as:
///
/// - DeepSeek: `https://api.deepseek.com/v1`
/// - OpenRouter: `https://openrouter.ai/api/v1`
/// - Groq: `https://api.groq.com/openai/v1`
/// - xAI: `https://api.x.ai/v1`
/// - Together AI: `https://api.together.ai/v1`
/// - Cohere compatibility API: `https://api.cohere.ai/compatibility/v1`
///
/// llama.cpp has its own typed compatibility module at
/// [`crate::providers::llama_cpp::LlamaCpp`] because it exposes extra request
/// and response fields beyond the plain OpenAI subset.
/// vLLM uses [`crate::providers::vllm::Vllm`] to normalize its native
/// `reasoning` field into the canonical reasoning channel.
#[derive(Debug, Clone, Copy)]
pub struct OpenAi;

use crate::providers::wire::wire_type;

wire_type!(OpenAiChatRequest, ChatRequest, "request body");
wire_type!(OpenAiChatResponse, ChatResponse, "response body");
wire_type!(OpenAiStreamChunk, ChatStreamChunk, "streaming chunk");

impl ProviderMeta for OpenAi {
    fn serves_surface(surface: WireSurface) -> bool {
        matches!(
            surface,
            WireSurface::OpenAiChat | WireSurface::OpenRouterChat
        )
    }

    fn supported_controls(surface: WireSurface) -> &'static [WireControl] {
        if Self::serves_surface(surface) {
            surface.supported_controls()
        } else {
            &[]
        }
    }

    fn default_base_url() -> &'static str {
        "https://api.openai.com/v1"
    }

    fn chat_completions_path() -> &'static str {
        "/chat/completions"
    }
}

impl IntoProviderRequest for OpenAi {
    type Native = OpenAiChatRequest;

    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError> {
        Ok(OpenAiChatRequest(request.clone()))
    }

    /// Zero-clone: the wire shape is the canonical shape, so this only wraps.
    fn into_provider_request_owned(request: ChatRequest) -> Result<Self::Native, ConvertError> {
        Ok(OpenAiChatRequest(request))
    }
}

impl FromProviderResponse for OpenAi {
    type Native = OpenAiChatResponse;

    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError> {
        Ok(native.into_inner())
    }
}

impl FromProviderStreamEvent for OpenAi {
    type Event = OpenAiStreamChunk;

    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError> {
        let chunk = event.into_inner();
        // OpenRouter's documented HTTP-200 error envelope uses both a
        // top-level error object and finish_reason:"error". Do not classify
        // ordinary content, nested metadata or a null error as this envelope.
        if let Some(error) = chunk
            .extra
            .get("error")
            .and_then(serde_json::Value::as_object)
        {
            if chunk.choices.iter().any(|choice| {
                matches!(&choice.finish_reason, Some(crate::types::FinishReason::Other(reason)) if reason == "error")
            }) {
                let code = match error.get("code") {
                    Some(serde_json::Value::String(code)) => bounded_diagnostic(code, 128).to_owned(),
                    Some(serde_json::Value::Number(code)) => code.to_string(),
                    _ => "unknown_error".to_owned(),
                };
                let message = bounded_diagnostic(
                    error.get("message").and_then(serde_json::Value::as_str)
                        .unwrap_or("provider stream failed"),
                    4096,
                );
                return Err(ConvertError::ProviderError {
                    message: format!("{code}: {message}").into_boxed_str(),
                });
            }
        }
        Ok(Some(chunk))
    }
}

// This caps the retained diagnostic, not the input frame. Framing/transport
// limits remain separate. Slice only at a UTF-8 boundary.
fn bounded_diagnostic(value: &str, max: usize) -> &str {
    let mut end = value.len().min(max);
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}
