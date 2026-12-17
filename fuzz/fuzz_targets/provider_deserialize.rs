#![no_main]

use libfuzzer_sys::fuzz_target;
use llmserde_providers::convert::{FromProviderResponse, FromProviderStreamEvent};
use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};

fn fuzz_stream_decoder<P: FromProviderStreamEvent>(input: &str, event_type: Option<&str>) {
    let mut decoder = GenericStreamDecoder::<P>::new();
    let mut accumulator = StreamAccumulator::new();

    for _ in 0..2 {
        if let Ok(Some(chunk)) = decoder.decode_data(input, event_type) {
            accumulator.push(&chunk);
        }
    }

    let _ = accumulator.current_text();
    let _ = accumulator.current_reasoning();
    let _ = accumulator.is_complete();
    let _ = accumulator.finish();
}

fuzz_target!(|data: &[u8]| {
    let Ok(input) = std::str::from_utf8(data) else {
        return;
    };

    // Try deserializing fuzzed JSON as each provider's native types, then
    // converting to canonical types. Must never panic — only Ok or Err.

    // OpenAI
    {
        use llmserde_providers::providers::openai::{
            OpenAi, OpenAiChatResponse, OpenAiStreamChunk,
        };
        if let Ok(native) = serde_json::from_str::<OpenAiChatResponse>(input) {
            let _ = OpenAi::from_provider_response(native);
        }
        if let Ok(event) = serde_json::from_str::<OpenAiStreamChunk>(input) {
            let _ = OpenAi::from_stream_event(event);
        }
        fuzz_stream_decoder::<OpenAi>(input, None);
    }

    // Anthropic
    {
        use llmserde_providers::providers::anthropic::{
            Anthropic, AnthropicResponse, AnthropicStreamEvent,
        };
        if let Ok(native) = serde_json::from_str::<AnthropicResponse>(input) {
            let _ = Anthropic::from_provider_response(native);
        }
        if let Ok(event) = serde_json::from_str::<AnthropicStreamEvent>(input) {
            let _ = Anthropic::from_stream_event(event);
        }
        fuzz_stream_decoder::<Anthropic>(input, Some("content_block_delta"));
        fuzz_stream_decoder::<Anthropic>(input, Some("message_delta"));
    }

    // Google
    {
        use llmserde_providers::providers::google::{Google, GoogleResponse, GoogleStreamChunk};
        if let Ok(native) = serde_json::from_str::<GoogleResponse>(input) {
            let _ = Google::from_provider_response(native);
        }
        if let Ok(event) = serde_json::from_str::<GoogleStreamChunk>(input) {
            let _ = Google::from_stream_event(event);
        }
        fuzz_stream_decoder::<Google>(input, None);
    }

    // Mistral
    {
        use llmserde_providers::providers::mistral::{
            Mistral, MistralChatResponse, MistralStreamChunk,
        };
        if let Ok(native) = serde_json::from_str::<MistralChatResponse>(input) {
            let _ = Mistral::from_provider_response(native);
        }
        if let Ok(event) = serde_json::from_str::<MistralStreamChunk>(input) {
            let _ = Mistral::from_stream_event(event);
        }
        fuzz_stream_decoder::<Mistral>(input, None);
    }

    // Ollama native and OpenAI-compatible surfaces are different protocols.
    {
        use llmserde_providers::providers::ollama::{OllamaChat, OllamaChatResponse, OllamaOpenAi};
        use llmserde_providers::IntoProviderRequest;
        if let Ok(request) = serde_json::from_str::<llmserde_providers::types::ChatRequest>(input) {
            if let Ok(native) = OllamaChat::into_provider_request(&request) {
                let _ = serde_json::to_vec(&native);
            }
        }
        if let Ok(native) = serde_json::from_str::<OllamaChatResponse>(input) {
            let _ = OllamaChat::from_provider_response(native.clone());
            let _ = OllamaChat::from_stream_event(native);
        }
        fuzz_stream_decoder::<OllamaChat>(input, None);
        fuzz_stream_decoder::<OllamaOpenAi>(input, None);
    }

    // llama.cpp
    {
        use llmserde_providers::providers::llama_cpp::{
            LlamaCpp, LlamaCppChatResponse, LlamaCppStreamChunk,
        };
        if let Ok(native) = serde_json::from_str::<LlamaCppChatResponse>(input) {
            let _ = LlamaCpp::from_provider_response(native);
        }
        if let Ok(event) = serde_json::from_str::<LlamaCppStreamChunk>(input) {
            let _ = LlamaCpp::from_stream_event(event);
        }
        fuzz_stream_decoder::<LlamaCpp>(input, None);
    }

    // vLLM's reasoning mapping differs from the OpenAI pass-through adapter.
    {
        use llmserde_providers::providers::vllm::{Vllm, VllmChatResponse, VllmStreamChunk};
        use llmserde_providers::IntoProviderRequest;
        if let Ok(request) = serde_json::from_str::<llmserde_providers::types::ChatRequest>(input) {
            if let Ok(native) = Vllm::into_provider_request(&request) {
                let _ = serde_json::to_vec(&native);
            }
        }
        if let Ok(native) = serde_json::from_str::<VllmChatResponse>(input) {
            let _ = Vllm::from_provider_response(native);
        }
        if let Ok(event) = serde_json::from_str::<VllmStreamChunk>(input) {
            let _ = Vllm::from_stream_event(event);
        }
        fuzz_stream_decoder::<Vllm>(input, None);
    }
});
