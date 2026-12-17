//! Synthetic contract-derived cases, not live OpenRouter evidence.
//! Source: https://openrouter.ai/docs/api_reference/streaming (2026-10-09),
//! "Errors after the response is committed" and "The final usage chunk".
//! Oracle: top-level error + error finish is a provider failure, forever latched;
//! repeated clean finish with accounting data does not append answer text.
#![cfg(feature = "openai")]

use llmserde_providers::{
    convert::ConvertError,
    providers::openai::OpenAi,
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder, StreamError},
};
use serde_json::{json, Value};

fn frame(content: &str, finish: Value) -> Value {
    json!({"model":"synthetic", "choices":[{
        "index":0,"delta":{"content":content},"finish_reason":finish}]})
}

#[test]
fn error_first_or_after_output_is_diagnostic_and_permanently_failed() {
    for partial in [false, true] {
        for code in [json!(503), json!("server_error")] {
            let mut decoder = GenericStreamDecoder::<OpenAi>::new();
            if partial {
                decoder
                    .decode_data(&frame("hello", Value::Null).to_string(), None)
                    .unwrap();
            }
            let mut error = frame("", json!("error"));
            error["error"] = json!({"code":code, "message":"Provider disconnected — 雪"});
            let failure = decoder.decode_data(&error.to_string(), None).unwrap_err();
            let StreamError::Convert(ConvertError::ProviderError { message }) = failure else {
                panic!("expected the provider diagnostic, got {failure}");
            };
            let expected_code = if code.is_number() {
                "503"
            } else {
                "server_error"
            };
            assert_eq!(
                &*message,
                format!("{expected_code}: Provider disconnected — 雪")
            );
            for next in [
                "[DONE]".to_owned(),
                frame("success", json!("stop")).to_string(),
            ] {
                assert!(matches!(
                    decoder.decode_data(&next, None),
                    Err(StreamError::PreviouslyFailed)
                ));
                assert!(!decoder.is_complete());
                assert!(!decoder.is_done());
            }
        }
    }
}

#[test]
fn diagnostic_retention_is_bounded_at_utf8_boundaries_with_safe_fallbacks() {
    for details in [
        json!({"code":"雪".repeat(100), "message":"é".repeat(5000)}),
        json!({"code":[], "message":{}}),
    ] {
        let mut error = frame("", json!("error"));
        error["error"] = details;
        let failure = GenericStreamDecoder::<OpenAi>::new()
            .decode_data(&error.to_string(), None)
            .unwrap_err();
        let StreamError::Convert(ConvertError::ProviderError { message }) = failure else {
            panic!("wrong error");
        };
        assert!(message.len() <= 128 + 2 + 4096);
        if error["error"]["code"].is_string() {
            assert_eq!(
                &*message,
                format!("{}: {}", "雪".repeat(42), "é".repeat(2048))
            );
        } else {
            assert_eq!(&*message, "unknown_error: provider stream failed");
        }
    }
}

#[test]
fn ordinary_error_text_nested_metadata_and_null_error_are_not_provider_failures() {
    for extra in [
        json!({"error":null}),
        json!({"metadata":{"error":{"message":"nested"}}}),
        json!({"error":{"message":"unrelated"}}),
    ] {
        let mut chunk = frame("the word error is ordinary text", json!("stop"));
        chunk
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let mut decoder = GenericStreamDecoder::<OpenAi>::new();
        let value = decoder
            .decode_data(&chunk.to_string(), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            value.choices[0].delta.content.as_deref(),
            Some("the word error is ordinary text")
        );
        decoder.decode_data("[DONE]", None).unwrap();
        assert!(decoder.is_complete());
    }
}

#[test]
fn repeated_finish_accounting_frame_preserves_answer_and_usage() {
    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let mut accumulated = StreamAccumulator::new();
    let mut accounting = frame("", json!("stop"));
    accounting["usage"] = json!({"prompt_tokens":3,"completion_tokens":2,"total_tokens":5});
    for frame in [frame("answer", json!("stop")), accounting] {
        let chunk = decoder
            .decode_data(&frame.to_string(), None)
            .unwrap()
            .unwrap();
        accumulated.push(&chunk);
    }
    decoder.decode_data("[DONE]", None).unwrap();
    assert!(decoder.is_complete());
    let result = serde_json::to_value(accumulated.finish()).unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "answer");
    assert_eq!(result["usage"]["total_tokens"], 5);
}
