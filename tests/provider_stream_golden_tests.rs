use llmserde_providers::providers::anthropic::Anthropic;
use llmserde_providers::providers::google::Google;
use llmserde_providers::providers::llama_cpp::LlamaCpp;
use llmserde_providers::providers::ollama::{OllamaChat, OllamaOpenAi};
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};
use llmserde_providers::types::Role;

#[test]
fn openai_fixture_decodes_to_canonical_delta() {
    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let raw = include_str!("fixtures/openai_stream_chunk.json").trim();

    let chunk = decoder.decode_data(raw, None).unwrap().unwrap();
    assert_eq!(chunk.choices[0].delta.role, Some(Role::Assistant));
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("Hello"));
}

#[test]
fn anthropic_fixture_maps_reasoning_delta() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let raw = include_str!("fixtures/anthropic_thinking_delta.json").trim();

    let chunk = decoder
        .decode_data(raw, Some("content_block_delta"))
        .unwrap()
        .unwrap();
    assert_eq!(
        chunk.choices[0].delta.reasoning_content.as_deref(),
        Some("deliberating")
    );
}

#[test]
fn anthropic_signature_fixture_is_protocol_metadata() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let raw = include_str!("fixtures/anthropic_signature_delta.json").trim();

    let chunk = decoder
        .decode_data(raw, Some("content_block_delta"))
        .unwrap()
        .unwrap();
    assert!(chunk.choices[0].delta.content.is_none());
    assert_eq!(
        chunk.choices[0].delta.extra["anthropic_event"],
        serde_json::from_str::<serde_json::Value>(raw).unwrap()
    );
}

/// Gemini chunks carry increments. The envelope repeats on every chunk; the
/// text inside it does not, which is what this crate previously mistook for
/// snapshot semantics.
#[test]
fn google_delta_fixtures_pass_through_unchanged() {
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let first = include_str!("fixtures/google_stream_delta_hello.json").trim();
    let second = include_str!("fixtures/google_stream_delta_world.json").trim();

    let first_chunk = decoder.decode_data(first, None).unwrap().unwrap();
    let second_chunk = decoder.decode_data(second, None).unwrap().unwrap();

    assert_eq!(second_chunk.model, "gemini-2.5-pro");
    assert_eq!(
        second_chunk.choices[0].finish_reason,
        Some(llmserde_providers::types::FinishReason::Stop)
    );
    assert_eq!(second_chunk.usage.as_ref().unwrap().total_tokens, 5);
    assert_eq!(
        first_chunk.choices[0].delta.content.as_deref(),
        Some("Hello")
    );
    assert_eq!(
        second_chunk.choices[0].delta.content.as_deref(),
        Some(" world")
    );
}

/// Ollama's OpenAI-compatible surface streams OpenAI-shaped SSE chunks.
#[test]
fn ollama_openai_fixture_passthrough_is_canonical() {
    let mut decoder = GenericStreamDecoder::<OllamaOpenAi>::new();
    let raw = include_str!("fixtures/ollama_stream_chunk.json").trim();

    let chunk = decoder.decode_data(raw, None).unwrap().unwrap();
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("pong"));
}

/// Ollama's native `/api/chat` streams NDJSON with an entirely different
/// shape. Feeding one to the other is what the adapter split prevents.
#[test]
fn ollama_native_ndjson_decodes_to_canonical() {
    let mut decoder = GenericStreamDecoder::<OllamaChat>::new();

    let delta = include_str!("fixtures/ollama_native_stream_chunk.json").trim();
    let chunk = decoder.decode_data(delta, None).unwrap().unwrap();
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("pong"));
    assert!(chunk.choices[0].finish_reason.is_none());

    let final_line = include_str!("fixtures/ollama_native_stream_final.json").trim();
    let last = decoder.decode_data(final_line, None).unwrap().unwrap();
    assert_eq!(
        last.choices[0].finish_reason,
        Some(llmserde_providers::types::FinishReason::Stop)
    );
    let usage = last.usage.expect("token counts arrive on the final line");
    assert_eq!(usage.prompt_tokens, 11);
    assert_eq!(usage.completion_tokens, 4);
    assert_eq!(usage.total_tokens, 15);
}

/// An OpenAI-shaped chunk must not silently decode through the native adapter.
#[test]
fn native_adapter_does_not_accept_openai_chunks_as_content() {
    let mut decoder = GenericStreamDecoder::<OllamaChat>::new();
    let openai_shaped = include_str!("fixtures/ollama_stream_chunk.json").trim();

    // The native shape has no `choices`, so nothing is recovered from it.
    let decoded = decoder.decode_data(openai_shaped, None).unwrap();
    assert!(
        decoded.is_none_or(|chunk| chunk
            .choices
            .iter()
            .all(|choice| choice.delta.content.is_none())),
        "an OpenAI chunk must not yield native content"
    );
}

#[test]
fn llama_cpp_fixture_passthrough_is_canonical() {
    let mut decoder = GenericStreamDecoder::<LlamaCpp>::new();
    let raw = include_str!("fixtures/llama_cpp_stream_chunk.json").trim();

    let chunk = decoder.decode_data(raw, None).unwrap().unwrap();
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("pong"));
}

#[test]
fn openai_fixture_accumulates_to_response() {
    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let mut accumulator = StreamAccumulator::new();
    let first = include_str!("fixtures/openai_stream_chunk.json").trim();
    let second = r#"{"id":"chatcmpl_fixture","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}"#;

    for raw in [first, second] {
        if let Some(chunk) = decoder.decode_data(raw, None).unwrap() {
            accumulator.push(&chunk);
        }
    }

    let response = accumulator.finish();
    assert_eq!(
        response.choices[0].message.content.to_string(),
        "Hello world"
    );
    assert_eq!(response.usage.unwrap().total_tokens, 6);
}

#[test]
fn anthropic_provider_error_is_bounded_and_cannot_become_completion() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let event = include_str!("fixtures/anthropic_stream_error.json");
    let error = decoder.decode_data(event, Some("error")).unwrap_err();
    assert!(matches!(
        &error,
        llmserde_providers::stream::StreamError::Convert(
            llmserde_providers::convert::ConvertError::ProviderError { .. }
        )
    ));
    assert!(error.to_string().contains("overloaded_error: Overloaded"));
    assert!(!decoder.is_complete());
    assert!(decoder
        .decode_data(r#"{"type":"message_stop"}"#, None)
        .is_err());
    assert!(!decoder.is_complete());
    let event = serde_json::json!({"type":"error","error":{"type":"x".repeat(10000),"message":"💥".repeat(10000)}});
    let error = GenericStreamDecoder::<Anthropic>::new()
        .decode_data(&event.to_string(), None)
        .unwrap_err();
    assert!(error.to_string().len() < 5000);
}
