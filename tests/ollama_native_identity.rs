#![cfg(feature = "ollama")]
//! Synthetic /api/chat continuations, including older Ollama replies without IDs.
//! Reference: https://github.com/ollama/ollama/blob/1d3e7b7cc6b70af7816cf832f30f6901d66a06bb/api/types.go#L211-L237

use llmserde_providers::{
    providers::ollama::{OllamaChat, OllamaChatResponse, OllamaOpenAi},
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder, StreamError},
    types::{ChatRequest, Message},
    FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest,
};
use serde_json::{from_value, json, to_value, Value};

fn response(calls: &[Value], done: bool) -> OllamaChatResponse {
    from_value(json!({"model":"example","message":{
        "role":"assistant","content":"","tool_calls":calls
    },"done":done}))
    .unwrap()
}

fn call(city: &str, id: Option<&str>) -> Value {
    let mut call = json!({"function":{"name":"weather","arguments":{"city":city}}});
    if let Some(id) = id {
        call["id"] = id.into();
    }
    call
}

fn replay(assistant: &Message) -> Value {
    // Reply in reverse order to two calls to the same function.
    let mut messages = vec![to_value(assistant).unwrap()];
    for call in assistant.tool_calls.iter().rev() {
        messages.push(json!({"role":"tool","content":"sunny","tool_call_id":call.id}));
    }
    let req: ChatRequest = from_value(json!({"model":"example","messages":messages})).unwrap();
    let wire = to_value(OllamaChat::into_provider_request(&req).unwrap()).unwrap();
    let compat = to_value(OllamaOpenAi::into_provider_request(&req).unwrap()).unwrap();
    for body in [&wire, &compat] {
        assert!(body["messages"][0].get("ollama_native_tool_ids").is_none());
    }
    assert_eq!(&req.messages[0], assistant);
    wire["messages"].clone()
}

#[test]
fn native_ids_survive_replay_including_ids_that_look_like_fallbacks() {
    let calls = [
        call("Paris", Some("ollama-tool-0")),
        call("Rome", Some("call_xyz")),
    ];
    let full = OllamaChat::from_provider_response(response(&calls, true)).unwrap();
    let assistant = &full.choices[0].message;
    assert_eq!(assistant.tool_calls[0].id, "ollama-tool-0");
    assert_eq!(assistant.tool_calls[1].id, "call_xyz");
    let messages = replay(assistant);
    assert_eq!(messages[0]["tool_calls"], json!(calls));
    assert_eq!(messages[1]["tool_call_id"], "call_xyz");
    assert_eq!(messages[2]["tool_call_id"], "ollama-tool-0");
    for i in [1, 2] {
        assert_eq!(messages[i]["tool_name"], "weather");
    }
    let chunk = OllamaChat::from_stream_event(response(&calls, false))
        .unwrap()
        .unwrap();
    assert_eq!(
        chunk.choices[0].delta.tool_calls[1].id.as_deref(),
        Some("call_xyz")
    );
}

#[test]
fn mixed_identity_matches_across_ndjson_record_boundaries_and_full_response() {
    let calls = [
        call("Tokyo", Some("call_1")),
        call("Paris", None),
        call("Rome", Some("ollama-tool-2")),
        call("Milan", None),
    ];
    let full = OllamaChat::from_provider_response(response(&calls, true)).unwrap();
    let assistant = &full.choices[0].message;
    assert_eq!(assistant.tool_calls[1].id, "ollama-tool-1");
    assert_eq!(assistant.tool_calls[3].id, "ollama-tool-3");
    for width in 1..=calls.len() {
        let mut decoder = GenericStreamDecoder::<OllamaChat>::new();
        let mut acc = StreamAccumulator::new();
        for record in calls.chunks(width) {
            let frame = serde_json::to_string(&response(record, false)).unwrap();
            acc.push(&decoder.decode_data(&frame, None).unwrap().unwrap());
            assert!(!decoder.is_complete());
        }
        let terminal = serde_json::to_string(&response(&[], true)).unwrap();
        acc.push(&decoder.decode_data(&terminal, None).unwrap().unwrap());
        assert!(decoder.is_complete());
        let reply = acc.finish();
        let assembled = &reply.choices[0].message;
        assert_eq!(assembled, assistant);
        let messages = replay(assembled);
        assert_eq!(messages[0]["tool_calls"], json!(calls));
        assert!(messages[1].get("tool_call_id").is_none());
        assert_eq!(messages[2]["tool_call_id"], "ollama-tool-2");
        assert!(messages[3].get("tool_call_id").is_none());
        assert_eq!(messages[4]["tool_call_id"], "call_1");
    }
}

#[test]
fn native_ndjson_rejects_the_compatible_sse_terminator() {
    let mut decoder = GenericStreamDecoder::<OllamaChat>::new();
    assert!(decoder.decode_data("[DONE]", None).is_err());
    assert!(!decoder.is_complete());
}

#[test]
fn absent_null_and_empty_ids_keep_name_only_replay() {
    for value in [Value::Null, json!("")] {
        let mut item = call("Rome", None);
        item["id"] = value;
        let reply = OllamaChat::from_provider_response(response(&[item], true)).unwrap();
        let assistant = &reply.choices[0].message;
        assert_eq!(assistant.tool_calls[0].id, "ollama-tool-0");
        assert!(assistant.extra.is_empty());
        let messages = replay(assistant);
        assert!(messages[0]["tool_calls"][0].get("id").is_none());
        assert!(messages[1].get("tool_call_id").is_none());
        assert_eq!(messages[1]["tool_name"], "weather");
    }
}

#[test]
fn identity_is_scoped_to_the_assistant_turn_even_when_ids_recur() {
    let mut messages = Vec::new();
    for id in [Some("ollama-tool-0"), None, Some("ollama-tool-0")] {
        let mut item = call("Paris", id);
        item["function"]["index"] = json!(7);
        let full = OllamaChat::from_provider_response(response(&[item], true)).unwrap();
        messages.push(to_value(&full.choices[0].message).unwrap());
        messages.push(json!({"role":"tool","content":"sunny","tool_call_id":"ollama-tool-0"}));
    }
    let req = from_value(json!({"model":"example","messages":messages})).unwrap();
    let wire = to_value(OllamaChat::into_provider_request_owned(req).unwrap()).unwrap();
    let turns = wire["messages"].as_array().unwrap();
    assert_eq!(turns.len(), 6);
    for (index, pair) in turns.chunks(2).enumerate() {
        let expected = (index != 1).then_some("ollama-tool-0");
        assert_eq!(pair[0]["tool_calls"][0]["id"].as_str(), expected);
        assert_eq!(pair[1]["tool_call_id"].as_str(), expected);
        assert_eq!(pair[1]["tool_name"], "weather");
    }
}

#[test]
fn duplicate_ids_and_collisions_with_generated_ids_are_refused() {
    for ids in [
        [Some("same"), Some("same")],
        [None, Some("ollama-tool-0")],
        [Some("ollama-tool-1"), None],
    ] {
        let calls = [call("Oslo", ids[0]), call("Lima", ids[1])];
        assert!(OllamaChat::from_provider_response(response(&calls, true)).is_err());
        assert!(OllamaChat::from_stream_event(response(&calls, false)).is_err());
        let mut decoder = GenericStreamDecoder::<OllamaChat>::new();
        let mut decode = |items: &[Value]| {
            decoder.decode_data(
                &serde_json::to_string(&response(items, false)).unwrap(),
                None,
            )
        };
        decode(&calls[..1]).unwrap();
        assert!(matches!(
            decode(&calls[1..]),
            Err(StreamError::ConflictingToolIdentity { index: 1 })
        ));
        assert!(matches!(decode(&[]), Err(StreamError::PreviouslyFailed)));
    }
}

#[test]
fn malformed_id_is_not_silently_substituted() {
    let mut item = call("Rome", None);
    item["id"] = json!(42);
    let response = response(&[item], true);
    assert!(OllamaChat::from_provider_response(response.clone()).is_err());
    assert!(OllamaChat::from_stream_event(response).is_err());
}

#[test]
fn model_defined_thinking_levels_round_trip_on_the_request_wire() {
    for think in [json!("high"), json!("off"), Value::Null, json!(false)] {
        let req = from_value(json!({"model":"example","messages":[],"think":think})).unwrap();
        let native = OllamaChat::into_provider_request(&req).unwrap();
        assert_eq!(native.think, think.as_bool());
        let wire = to_value(native).unwrap();
        assert_eq!(wire.get("think"), Some(&think));
    }
}
