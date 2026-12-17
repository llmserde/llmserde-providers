#![cfg(feature = "ollama")]

// Synthetic payloads independently adapted from Ollama v0.33.3:
// https://github.com/ollama/ollama/blob/v0.33.3/openai/openai.go
// Message.Reasoning, Delta.Reasoning, ToChatCompletion, ToStreamChunks and
// FromChatRequest. Retrieved 2026-10-13; live local captures exposed the gap.
// Alias collision cases below specify our admission policy, not vendor output.
use llmserde_providers::convert::{
    FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest,
};
use llmserde_providers::providers::ollama::{
    OllamaOpenAi, OllamaOpenAiResponse, OllamaOpenAiStreamChunk,
};
use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};
use llmserde_providers::types::ChatRequest;
use serde_json::{json, Value};

fn response(fields: Value) -> Value {
    let mut message = json!({"role":"assistant", "content":"5"});
    message
        .as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    json!({"id":"chatcmpl-local", "model":"qwen3:8b", "choices":[
        {"index":0,"message":message,"finish_reason":"stop"}
    ]})
}

fn chunk(fields: Value) -> Value {
    json!({"id":"chatcmpl-local", "model":"qwen3:8b", "choices":[
        {"index":0,"delta":fields,"finish_reason":null}
    ]})
}

#[test]
fn response_and_delta_alias_policy_retains_native_extras() {
    for (fields, expected) in [
        (json!({"reasoning":"考える"}), Some("考える")),
        (json!({"reasoning_content":"legacy"}), Some("legacy")),
        (
            json!({"reasoning":"same","reasoning_content":"same"}),
            Some("same"),
        ),
        (
            json!({"reasoning":null,"reasoning_content":"legacy"}),
            Some("legacy"),
        ),
        (
            json!({"reasoning":"native","reasoning_content":null}),
            Some("native"),
        ),
        (json!({"reasoning":""}), Some("")),
        (json!({"reasoning":null}), None),
        (json!({}), None),
    ] {
        let wire = response(fields.clone());
        let native: OllamaOpenAiResponse = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(&native).unwrap()["choices"][0]["message"].get("reasoning"),
            fields.get("reasoning")
        );
        let canonical = OllamaOpenAi::from_provider_response(native).unwrap();
        let message = &canonical.choices[0].message;
        assert_eq!(message.reasoning_content.as_deref(), expected);
        assert_eq!(message.extra.get("reasoning"), fields.get("reasoning"));
        assert_eq!(serde_json::to_value(&message.content).unwrap(), "5");
        let native: OllamaOpenAiStreamChunk =
            serde_json::from_value(chunk(fields.clone())).unwrap();
        let converted = OllamaOpenAi::from_stream_event(native).unwrap().unwrap();
        assert_eq!(
            converted.choices[0].delta.reasoning_content.as_deref(),
            expected
        );
        assert_eq!(
            converted.choices[0].delta.extra.get("reasoning"),
            fields.get("reasoning")
        );
    }
}

#[test]
fn malformed_and_conflicting_aliases_fail_without_echoing_reasoning() {
    for fields in [
        json!({"reasoning":"secret native","reasoning_content":"secret legacy"}),
        json!({"reasoning":false}),
        json!({"reasoning":42}),
        json!({"reasoning":[]}),
        json!({"reasoning":{"secret":true}}),
        json!({"reasoning_content":false}),
    ] {
        let converted = serde_json::from_value::<OllamaOpenAiResponse>(response(fields.clone()))
            .map_err(|e| e.to_string())
            .and_then(|native| {
                OllamaOpenAi::from_provider_response(native).map_err(|e| e.to_string())
            });
        let error = converted.unwrap_err();
        assert!(!error.contains("secret"));
        let mut decoder = GenericStreamDecoder::<OllamaOpenAi>::new();
        assert!(decoder
            .decode_data(&chunk(fields).to_string(), None)
            .is_err());
        assert!(decoder.decode_data("[DONE]", None).is_err());
        assert!(decoder
            .decode_data(&chunk(json!({"content":"later"})).to_string(), None)
            .is_err());
    }
}

#[test]
fn all_choices_are_converted_and_a_later_conflict_rejects_the_response() {
    let mut wire = response(json!({"reasoning":"first"}));
    wire["choices"].as_array_mut().unwrap().push(json!({
        "index":1, "message":{"role":"assistant","content":"6","reasoning":"second"}, "finish_reason":"stop"
    }));
    let result =
        OllamaOpenAi::from_provider_response(serde_json::from_value(wire.clone()).unwrap())
            .unwrap();
    assert_eq!(
        result.choices[1].message.reasoning_content.as_deref(),
        Some("second")
    );
    wire["choices"][1]["message"]["reasoning_content"] = json!("conflict");
    assert!(OllamaOpenAi::from_provider_response(serde_json::from_value(wire).unwrap()).is_err());
}

#[test]
fn response_and_accumulated_history_use_native_request_spelling_once() {
    let canonical = OllamaOpenAi::from_provider_response(
        serde_json::from_value(response(json!({"reasoning":"step"}))).unwrap(),
    )
    .unwrap();
    let mut request = ChatRequest {
        model: "qwen3:8b".into(),
        messages: vec![canonical.choices[0].message.clone()],
        ..Default::default()
    };
    let before = request.clone();
    let borrowed =
        serde_json::to_value(OllamaOpenAi::into_provider_request(&request).unwrap()).unwrap();
    let owned =
        serde_json::to_value(OllamaOpenAi::into_provider_request_owned(request.clone()).unwrap())
            .unwrap();
    assert_eq!(borrowed, owned);
    assert_eq!(request, before);
    assert_eq!(borrowed["messages"][0]["reasoning"], "step");
    assert!(borrowed["messages"][0].get("reasoning_content").is_none());
    request.messages[0].reasoning_content = Some("edited".into());
    assert!(OllamaOpenAi::into_provider_request(&request).is_err());
    request.messages[0].extra.remove("reasoning");
    let body =
        serde_json::to_value(OllamaOpenAi::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(body["messages"][0]["reasoning"], "edited");
    request.messages[0].reasoning_content = None;
    let body =
        serde_json::to_value(OllamaOpenAi::into_provider_request(&request).unwrap()).unwrap();
    assert!(body["messages"][0].get("reasoning").is_none());
    request.messages[0]
        .extra
        .insert("reasoning_content".into(), json!("manual legacy"));
    let body =
        serde_json::to_value(OllamaOpenAi::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(body["messages"][0]["reasoning"], "manual legacy");
    assert!(body["messages"][0].get("reasoning_content").is_none());
    request.messages[0]
        .extra
        .insert("reasoning".into(), json!(false));
    assert!(OllamaOpenAi::into_provider_request(&request).is_err());
}

#[test]
fn reasoning_deltas_accumulate_once_alongside_tools_and_usage() {
    let mut decoder = GenericStreamDecoder::<OllamaOpenAi>::new();
    let mut accumulator = StreamAccumulator::new();
    for event in [
        chunk(json!({"role":"assistant","reasoning":"ha","reasoning_content":"ha"})),
        chunk(json!({"reasoning":"ha","content":""})),
        chunk(
            json!({"content":"5", "tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"triage","arguments":"{\"urgent\":"}}]}),
        ),
        chunk(json!({"tool_calls":[{"index":0,"function":{"arguments":"true}"}}]})),
        json!({"id":"chatcmpl-local","model":"qwen3:8b","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
        json!({"id":"chatcmpl-local","model":"qwen3:8b","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}),
    ] {
        accumulator.push(
            &decoder
                .decode_data(&event.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    assert_eq!(accumulator.current_reasoning(), Some("haha"));
    assert_eq!(accumulator.current_text(), "5");
    assert!(decoder.decode_data("[DONE]", None).unwrap().is_none());
    assert!(decoder.is_done());
    let result = accumulator.finish();
    assert_eq!(result.usage.unwrap().total_tokens, 8);
    let message = &result.choices[0].message;
    assert_eq!(message.reasoning_content.as_deref(), Some("haha"));
    assert!(!message.extra.contains_key("reasoning"));
    assert_eq!(message.tool_calls[0].id, "call_a");
    assert_eq!(
        message.tool_calls[0].function.arguments,
        "{\"urgent\":true}"
    );
    let request = ChatRequest {
        model: "qwen3:8b".into(),
        messages: vec![message.clone()],
        ..Default::default()
    };
    let body =
        serde_json::to_value(OllamaOpenAi::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(body["messages"][0]["reasoning"], "haha");
    assert!(body["messages"][0].get("reasoning_content").is_none());
}
