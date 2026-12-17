//! Payloads copied from the vendors' own documented response shapes.
//!
//! These exist because the previous fixtures encoded the implementation's
//! assumptions rather than the vendors' contracts, so the suite stayed green
//! while real responses were rejected or silently stripped.

use llmserde_providers::types::{ChatResponse, Content};
use serde_json::json;

/// OpenAI assistant messages that carry only tool calls send `content: null`.
/// See the official openai-openapi response model.
#[test]
fn openai_tool_call_response_with_null_content_is_accepted() {
    let payload = json!({
        "id": "chatcmpl-abc",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let response: ChatResponse =
        serde_json::from_value(payload).expect("a documented OpenAI response must deserialize");
    assert_eq!(response.choices[0].message.content, Content::None);
    assert_eq!(response.choices[0].message.tool_calls.len(), 1);
}

/// Gemini's wire format is camelCase throughout.
#[test]
fn gemini_camel_case_response_preserves_metadata() {
    use llmserde_providers::providers::google::GoogleResponse;

    let payload = json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": "hi"}]},
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 4,
            "totalTokenCount": 14
        },
        "modelVersion": "gemini-1.5-pro"
    });

    let response: GoogleResponse =
        serde_json::from_value(payload).expect("documented Gemini response must deserialize");

    assert_eq!(
        response.candidates[0].finish_reason.as_deref(),
        Some("STOP")
    );
    assert_eq!(response.model_version.as_deref(), Some("gemini-1.5-pro"));
    let usage = response.usage_metadata.expect("usageMetadata must survive");
    assert_eq!(usage.prompt_token_count, Some(10));
    assert_eq!(usage.total_token_count, Some(14));
}

/// Serialising a Gemini request must emit camelCase names the API accepts.
#[test]
fn gemini_request_serialises_camel_case() {
    use llmserde_providers::convert::IntoProviderRequest;
    use llmserde_providers::providers::google::{Google, GoogleRequest};
    use llmserde_providers::types::{ChatRequest, Message, Role};

    let canonical = ChatRequest {
        model: "gemini-1.5-pro".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("hi".to_owned()),
            ..Message::default()
        }],
        max_tokens: Some(64),
        ..ChatRequest::default()
    };

    let native: GoogleRequest = Google::into_provider_request(&canonical).expect("convert");
    let wire = serde_json::to_value(&native).expect("serialise");

    if let Some(config) = wire.get("generationConfig") {
        assert!(
            config.get("maxOutputTokens").is_some(),
            "generationConfig must use camelCase: {config}"
        );
    }
    assert!(
        wire.get("generation_config").is_none(),
        "snake_case must not appear on the Gemini wire: {wire}"
    );
}

/// Anthropic's terminal `message_delta` carries only `output_tokens`.
/// See Anthropic's documented streaming contract.
#[test]
fn anthropic_terminal_usage_without_input_tokens_is_accepted() {
    use llmserde_providers::providers::anthropic::AnthropicStreamEvent;

    let payload = json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 42}
    });

    let event: AnthropicStreamEvent = serde_json::from_value(payload)
        .expect("documented Anthropic terminal event must deserialize");

    match event {
        AnthropicStreamEvent::MessageDelta { usage, .. } => {
            let usage = usage.expect("usage present");
            assert_eq!(usage.input_tokens, None, "absent count must stay absent");
            assert_eq!(usage.output_tokens, Some(42));
        }
        other => panic!("expected MessageDelta, got {other:?}"),
    }
}

/// Choice and tool-call indices arrive from the network and size collections,
/// so an unbounded value is a remote memory-exhaustion vector.
#[test]
fn hostile_stream_indices_are_rejected_before_allocating() {
    use llmserde_providers::providers::openai::OpenAi;
    use llmserde_providers::stream::{
        GenericStreamDecoder, StreamAccumulator, StreamDecoder, StreamError,
    };
    use llmserde_providers::types::{ChatStreamChunk, StreamChoice, StreamDelta};

    let hostile_choice =
        r#"{"id":"c","model":"m","choices":[{"index":4294967295,"delta":{"content":"x"}}]}"#;
    let mut decoder: GenericStreamDecoder<OpenAi> = GenericStreamDecoder::new();
    assert!(matches!(
        decoder.decode_data(hostile_choice, None),
        Err(StreamError::IndexOutOfRange { kind: "choice", .. })
    ));

    let hostile_tool = r#"{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":4294967295,"id":"t"}]}}]}"#;
    let mut decoder: GenericStreamDecoder<OpenAi> = GenericStreamDecoder::new();
    assert!(matches!(
        decoder.decode_data(hostile_tool, None),
        Err(StreamError::IndexOutOfRange {
            kind: "tool call",
            ..
        })
    ));

    // The accumulator cannot report an error, so it must drop rather than allocate.
    let mut accumulator = StreamAccumulator::new();
    accumulator.push(&ChatStreamChunk::new(
        "m",
        vec![StreamChoice::new(u32::MAX, StreamDelta::text("x"))],
    ));
    assert_eq!(accumulator.finish().choices.len(), 0);

    // Ordinary indices must be unaffected.
    let ok = r#"{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}"#;
    let mut decoder: GenericStreamDecoder<OpenAi> = GenericStreamDecoder::new();
    assert!(decoder.decode_data(ok, None).is_ok());
}

/// Delta-vs-snapshot is a documented per-provider contract, not something a
/// generic prefix heuristic can infer.
#[test]
fn repeated_deltas_are_not_mistaken_for_snapshots() {
    use llmserde_providers::providers::{google::Google, openai::OpenAi};
    use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};

    fn openai_text(parts: &[&str]) -> String {
        let mut decoder: GenericStreamDecoder<OpenAi> = GenericStreamDecoder::new();
        let mut accumulator = StreamAccumulator::new();
        for text in parts {
            let data = format!(
                r#"{{"id":"c","model":"m","choices":[{{"index":0,"delta":{{"content":"{text}"}}}}]}}"#
            );
            if let Ok(Some(chunk)) = decoder.decode_data(&data, None) {
                accumulator.push(&chunk);
            }
        }
        accumulator.current_text().to_owned()
    }

    // A model emitting the same token twice is ordinary; the second occurrence
    // was previously mistaken for a repeated snapshot and dropped.
    assert_eq!(openai_text(&["ha", "ha"]), "haha");
    // A delta that happens to extend the previous one is likewise not a snapshot.
    assert_eq!(openai_text(&["foo", "foobar"]), "foofoobar");
    assert_eq!(openai_text(&["a", "b"]), "ab");

    // Gemini streams increments too. It was declared snapshot-style on the
    // reasoning that each chunk is a whole `GenerateContentResponse` envelope
    // -- but the envelope repeats, the text inside it does not. Google's own
    // SDKs concatenate: `python-genai` prints `chunk.text` with `end=''`, and
    // `js-genai` documents `generateContentStream` as yielding "chunks as
    // they're generated".
    let mut decoder: GenericStreamDecoder<Google> = GenericStreamDecoder::new();
    let mut accumulator = StreamAccumulator::new();
    for text in ["ha", "ha"] {
        let data = format!(
            r#"{{"candidates":[{{"content":{{"role":"model","parts":[{{"text":"{text}"}}]}}}}]}}"#
        );
        if let Ok(Some(chunk)) = decoder.decode_data(&data, None) {
            accumulator.push(&chunk);
        }
    }
    assert_eq!(accumulator.current_text(), "haha");
}

/// Providers add finish reasons regularly. Collapsing an unrecognised one into
/// a valueless `Other` discarded information the provider deliberately sent.
#[test]
fn unknown_finish_reasons_are_preserved_verbatim() {
    use llmserde_providers::types::FinishReason;

    let payload = json!({
        "id": "chatcmpl-1",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "some_future_reason"
        }]
    });

    let response: ChatResponse = serde_json::from_value(payload).expect("deserializes");
    match &response.choices[0].finish_reason {
        Some(FinishReason::Other(reason)) => assert_eq!(reason, "some_future_reason"),
        other => panic!("expected the provider's wording to survive, got {other:?}"),
    }

    // Known reasons still map to their canonical variants.
    let known = json!({
        "id": "c", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""},
                     "finish_reason": "length"}]
    });
    let response: ChatResponse = serde_json::from_value(known).expect("deserializes");
    assert_eq!(
        response.choices[0].finish_reason,
        Some(FinishReason::Length)
    );
}
