#![cfg(feature = "openai")]

use llmserde_providers::convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
    StreamTextSemantics, StreamToolCallSemantics,
};
use llmserde_providers::providers::vllm::{Vllm, VllmChatResponse, VllmStreamChunk};
use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};
use llmserde_providers::types::{ChatRequest, ChatResponse, Message};
use serde_json::{json, Value};

fn response(message_fields: Value) -> Value {
    let mut message = json!({"role": "assistant", "content": "answer"});
    message
        .as_object_mut()
        .unwrap()
        .extend(message_fields.as_object().unwrap().clone());
    json!({
        "id": "vllm-test", "model": "test-model", "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
    })
}

fn convert_response(fields: Value) -> Result<ChatResponse, ConvertError> {
    Vllm::from_provider_response(serde_json::from_value(response(fields))?)
}

fn chunk(delta: Value) -> Value {
    json!({"id": "vllm-test", "model": "test-model", "choices": [{
        "index": 0, "delta": delta, "finish_reason": null
    }]})
}

#[test]
fn provider_metadata_and_declared_semantics() {
    assert_eq!(Vllm::default_base_url(), "http://localhost:8000/v1");
    assert_eq!(Vllm::chat_completions_path(), "/chat/completions");
    assert_eq!(Vllm::text_semantics(), StreamTextSemantics::Delta);
    assert_eq!(
        Vllm::tool_call_semantics(),
        StreamToolCallSemantics::Fragmented
    );
}

#[test]
fn current_legacy_equal_empty_null_and_absent_reasoning() {
    for (fields, expected) in [
        (json!({"reasoning": "step"}), Some("step")),
        (json!({"reasoning_content": "step"}), Some("step")),
        (
            json!({"reasoning": "step", "reasoning_content": "step"}),
            Some("step"),
        ),
        (
            json!({"reasoning": null, "reasoning_content": "step"}),
            Some("step"),
        ),
        (
            json!({"reasoning": "step", "reasoning_content": null}),
            Some("step"),
        ),
        (json!({"reasoning": ""}), Some("")),
        (json!({"reasoning": null}), None),
        (json!({"reasoning_content": null}), None),
        (json!({}), None),
    ] {
        let canonical = convert_response(fields.clone()).unwrap();
        let message = &canonical.choices[0].message;
        assert_eq!(message.reasoning_content.as_deref(), expected, "{fields}");
        assert_eq!(message.extra.get("reasoning"), fields.get("reasoning"));

        let native = serde_json::from_value::<VllmStreamChunk>(chunk(fields.clone())).unwrap();
        let canonical = Vllm::from_stream_event(native).unwrap().unwrap();
        assert_eq!(
            canonical.choices[0].delta.reasoning_content.as_deref(),
            expected
        );
        assert_eq!(
            canonical.choices[0].delta.extra.get("reasoning"),
            fields.get("reasoning")
        );
    }
}

#[test]
fn conflicting_reasoning_rejected_without_output_in_error() {
    let fields = json!({"reasoning": "private native", "reasoning_content": "private legacy"});
    let error = convert_response(fields.clone()).unwrap_err();
    assert!(matches!(error, ConvertError::InvalidField { .. }));
    assert!(!error.to_string().contains("private"));
    let native = serde_json::from_value::<VllmStreamChunk>(chunk(fields)).unwrap();
    assert!(matches!(
        Vllm::from_stream_event(native),
        Err(ConvertError::InvalidField { .. })
    ));
}

#[test]
fn malformed_reasoning_types_are_rejected_in_both_spellings() {
    for key in ["reasoning", "reasoning_content"] {
        for malformed in [json!(3), json!(false), json!([]), json!({"text": "step"})] {
            let fields = json!({key: malformed});
            assert!(convert_response(fields.clone()).is_err(), "{fields}");
            let mut decoder = GenericStreamDecoder::<Vllm>::new();
            assert!(decoder
                .decode_data(&chunk(fields).to_string(), None)
                .is_err());
            assert!(decoder
                .decode_data(&chunk(json!({"content": "later"})).to_string(), None)
                .is_err());
        }
    }
}

#[test]
fn native_response_and_chunk_extras_remain_observable() {
    let mut wire = response(json!({"reasoning": "step", "native_message": {"flag": true}}));
    wire["prompt_token_ids"] = json!([1, 2]);
    wire["choices"][0]["stop_reason"] = json!(7);
    wire["usage"]["native_usage"] = json!({"cached": 1});
    let native: VllmChatResponse = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(&native).unwrap(), wire);
    let canonical = Vllm::from_provider_response(native).unwrap();
    assert_eq!(canonical.extra["prompt_token_ids"], json!([1, 2]));
    assert_eq!(canonical.choices[0].extra["stop_reason"], json!(7));
    assert_eq!(
        canonical.choices[0].message.extra["native_message"],
        json!({"flag": true})
    );
    assert_eq!(
        canonical.usage.as_ref().unwrap().extra["native_usage"],
        json!({"cached": 1})
    );
    assert!(canonical.raw.is_none()); // Raw capture remains caller-owned.

    let mut wire = chunk(json!({"reasoning": "step", "native_delta": [1, 2]}));
    wire["usage"] = Value::Null;
    wire["native_event"] = json!(true);
    wire["choices"][0]["native_choice"] = json!(false);
    let native: VllmStreamChunk = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(&native).unwrap(), wire);
    let canonical = Vllm::from_stream_event(native).unwrap().unwrap();
    assert_eq!(canonical.extra["native_event"], json!(true));
    assert_eq!(canonical.choices[0].extra["native_choice"], json!(false));
    assert_eq!(
        canonical.choices[0].delta.extra["native_delta"],
        json!([1, 2])
    );
}

#[test]
fn request_preserves_schema_tools_choices_and_server_extras() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "local-model", "messages": [{"role": "user", "content": "forecast"}],
        "tools": [{"type": "function", "function": {"name": "forecast", "parameters": {
            "type": "object", "properties": {"days": {"type": "integer"}}, "required": ["days"]
        }}}],
        "tool_choice": {"type": "function", "function": {"name": "forecast"}},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "forecast", "strict": true, "schema": {"type": "object"}
        }},
        "top_k": 40, "min_p": 0.1, "structured_outputs": {"choice": ["sun", "rain"]},
        "chat_template_kwargs": {"enable_thinking": true}, "include_reasoning": true,
        "parallel_tool_calls": false
    }))
    .unwrap();
    let before = serde_json::to_value(&request).unwrap();
    let borrowed = Vllm::into_provider_request(&request).unwrap();
    let owned = Vllm::into_provider_request_owned(request).unwrap();
    assert_eq!(serde_json::to_value(borrowed).unwrap(), before);
    assert_eq!(serde_json::to_value(owned).unwrap(), before);
    for choice in [json!("auto"), json!("none"), json!("required")] {
        let mut input = before.clone();
        input["tool_choice"] = choice.clone();
        let request = serde_json::from_value(input).unwrap();
        let body = serde_json::to_value(Vllm::into_provider_request(&request).unwrap()).unwrap();
        assert_eq!(body["tool_choice"], choice);
    }
}

#[test]
fn response_reused_as_request_emits_current_reasoning_once() {
    for fields in [
        json!({"reasoning": "step"}),
        json!({"reasoning_content": "step"}),
        json!({"reasoning": "step", "reasoning_content": "step"}),
    ] {
        let canonical = convert_response(fields).unwrap();
        let request = ChatRequest {
            model: "test-model".into(),
            messages: vec![canonical.choices[0].message.clone()],
            ..Default::default()
        };
        let body = serde_json::to_value(Vllm::into_provider_request(&request).unwrap()).unwrap();
        assert_eq!(body["messages"][0]["reasoning"], "step");
        assert!(body["messages"][0].get("reasoning_content").is_none());
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("step")
        );
    }
}

#[test]
fn outgoing_collisions_and_explicit_native_clear() {
    let mut message = Message {
        reasoning_content: Some("edited".into()),
        ..Default::default()
    };
    message.extra.insert("reasoning".into(), json!("original"));
    let mut request = ChatRequest {
        model: "test-model".into(),
        messages: vec![message],
        ..Default::default()
    };
    assert!(matches!(
        Vllm::into_provider_request(&request),
        Err(ConvertError::InvalidField { .. })
    ));
    request.messages[0].extra.remove("reasoning");
    let body = serde_json::to_value(Vllm::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(body["messages"][0]["reasoning"], "edited");
    request.messages[0].reasoning_content = None;
    let body = serde_json::to_value(Vllm::into_provider_request(&request).unwrap()).unwrap();
    assert!(body["messages"][0].get("reasoning").is_none());

    request.messages[0]
        .extra
        .insert("reasoning_content".into(), json!("legacy"));
    let body = serde_json::to_value(Vllm::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(body["messages"][0]["reasoning"], "legacy");
    assert!(body["messages"][0].get("reasoning_content").is_none());
    request.messages[0]
        .extra
        .insert("reasoning".into(), json!("different"));
    assert!(Vllm::into_provider_request(&request).is_err());
    request.messages[0]
        .extra
        .insert("reasoning".into(), json!(false));
    assert!(Vllm::into_provider_request(&request).is_err());
}

#[test]
fn delta_stream_accumulates_reasoning_text_tools_and_usage_without_archiving_extras() {
    let events = [
        chunk(
            json!({"role": "assistant", "reasoning": "ha", "reasoning_content": "ha", "native_delta": 1}),
        ),
        chunk(json!({"reasoning": "ha"})),
        chunk(
            json!({"content": "OK", "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "forecast", "arguments": "{\"days\":"}}]}),
        ),
        chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "3}"}}]})),
        json!({"id": "vllm-test", "model": "test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
        json!({"id": "vllm-test", "model": "test-model", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}}),
    ];
    let mut decoder = GenericStreamDecoder::<Vllm>::new();
    let mut accumulator = StreamAccumulator::new();
    for event in events {
        let delta = decoder
            .decode_data(&event.to_string(), None)
            .unwrap()
            .unwrap();
        accumulator.push(&delta);
    }
    assert_eq!(accumulator.current_reasoning(), Some("haha"));
    assert_eq!(accumulator.current_text(), "OK");
    assert!(decoder.decode_data("[DONE]", None).unwrap().is_none());
    assert!(decoder.is_done());
    let response = accumulator.finish();
    let message = &response.choices[0].message;
    assert_eq!(message.reasoning_content.as_deref(), Some("haha"));
    assert_eq!(message.tool_calls[0].id, "call_1");
    assert_eq!(message.tool_calls[0].function.arguments, "{\"days\":3}");
    assert_eq!(response.usage.unwrap().total_tokens, 8);
    assert!(!message.extra.contains_key("native_delta"));
    assert!(!message.extra.contains_key("reasoning"));
}

#[test]
fn weight_versions_survive_native_and_canonical_but_not_stream_accumulation() {
    // Location from vllm f60edcc (reviewed 2026-10-28; added by b3a7e2f,
    // 2026-10-17): per-choice `weight_versions: list[{version, start, end}]`,
    // returned only when the request sets `return_weight_versions: true`; when
    // streaming, only on each choice's last chunk. Values are synthetic.
    let spans =
        json!([{"version": "w1", "start": 0, "end": 3}, {"version": "w2", "start": 3, "end": 5}]);

    let request: ChatRequest = serde_json::from_value(json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "return_weight_versions": true
    }))
    .unwrap();
    let native = Vllm::into_provider_request(&request).unwrap();
    assert_eq!(
        serde_json::to_value(native).unwrap()["return_weight_versions"],
        true
    );

    let mut wire = response(json!({}));
    wire["choices"][0]["weight_versions"] = spans.clone();
    let native: VllmChatResponse = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(&native).unwrap(), wire);
    let canonical = Vllm::from_provider_response(native).unwrap();
    assert_eq!(canonical.choices[0].extra["weight_versions"], spans);

    let mut last = json!({"id": "vllm-test", "model": "test-model", "choices": [{
        "index": 0, "delta": {"content": "!"}, "finish_reason": "stop"
    }]});
    last["choices"][0]["weight_versions"] = spans.clone();
    let mut decoder = GenericStreamDecoder::<Vllm>::new();
    let mut accumulator = StreamAccumulator::new();
    for event in [chunk(json!({"role": "assistant", "content": "ok"})), last] {
        let delta = decoder
            .decode_data(&event.to_string(), None)
            .unwrap()
            .unwrap();
        if let Some(choice) = delta.choices.first() {
            if choice.finish_reason.is_some() {
                assert_eq!(choice.extra["weight_versions"], spans);
            }
        }
        accumulator.push(&delta);
    }
    // Documented module limitation: the generic accumulator assembles modelled
    // fields only. Callers needing spans read them from the final event.
    let response = accumulator.finish();
    assert_eq!(
        serde_json::to_value(&response.choices[0].message.content).unwrap(),
        "ok!"
    );
    assert!(!response.choices[0].extra.contains_key("weight_versions"));
}
