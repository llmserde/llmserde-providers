//! Synthetic chat-completion fixtures based on
//! <https://docs.mistral.ai/inference/conversations/reasoning> and
//! <https://github.com/mistralai/client-python/blob/main/docs/models/thinkchunk.md>.
//! No live calls or model-generated traces.
#![cfg(feature = "mistral")]

use llmserde_providers::{
    providers::mistral::{Mistral, MistralChatResponse, MistralStreamChunk},
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder, StreamError},
    types::{Content, FinishReason, Role},
    FromProviderResponse,
};
use serde_json::{json, Value};

fn text(s: &str) -> Value {
    json!({"type":"text", "text":s})
}

fn thinking(s: &str) -> Value {
    json!({"type":"thinking", "thinking":[text(s)]})
}

fn reply(content: Value) -> Value {
    json!({"id":"example","model":"mistral-large-4","created":42,"usage":null,"choices":[{
        "index":0,"message":{"role":"assistant","content":content,"tool_calls":null,"prefix":false},
        "finish_reason":"stop","logprobs":null
    }]})
}

fn event(content: Value) -> Value {
    json!({"model":"mistral-large-4","choices":[{
        "index":0,"delta":{"content":content,"tool_calls":null,"metadata":{"source":"test"}}
    }]})
}

#[test]
fn mixed_reply_separates_reasoning_without_altering_json_or_metadata() {
    let block = json!({"type":"thinking","thinking":[text("step"),text(" 1")],"signature":"opaque","closed":true});
    let wire = reply(json!([
        block,
        thinking(", step 2"),
        text("{\"ok\":"),
        text("true}")
    ]));
    let native: MistralChatResponse = serde_json::from_value(wire).unwrap();
    let response = Mistral::from_provider_response(native).unwrap();
    assert_eq!(response.extra["created"], 42);
    let choice = &response.choices[0];
    assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
    assert_eq!(choice.extra["logprobs"], Value::Null);
    assert_eq!(choice.reasoning_content.as_deref(), Some("step 1, step 2"));
    let message = &choice.message;
    assert_eq!(message.role, Role::Assistant);
    assert_eq!(message.content, Content::from("{\"ok\":true}"));
    assert_eq!(message.reasoning_content, choice.reasoning_content);
    assert!(message.tool_calls.is_empty());
    assert_eq!(message.extra["prefix"], false);
    assert_eq!(message.extra["mistral_thinking_blocks"], json!([block]));
}

#[test]
fn stream_handles_thinking_transition_plain_text_and_done() {
    let mut decoder = GenericStreamDecoder::<Mistral>::new();
    let mut accumulator = StreamAccumulator::new();
    let mut closing = thinking(" B");
    closing["closed"] = json!(true);
    for (wire, expected_answer, expected_trace) in [
        (json!([thinking("A")]), None, Some("A")),
        (
            json!([closing, text("{\"x\":")]),
            Some("{\"x\":"),
            Some(" B"),
        ),
        (json!([text("1"), text("2")]), Some("12"), None),
        (json!("}"), Some("}"), None),
    ] {
        let chunk = decoder
            .decode_data(&event(wire).to_string(), None)
            .unwrap()
            .unwrap();
        let delta = &chunk.choices[0].delta;
        assert_eq!(delta.content.as_deref(), expected_answer);
        assert_eq!(delta.reasoning_content.as_deref(), expected_trace);
        assert_eq!(delta.extra["metadata"]["source"], "test");
        assert!(delta.tool_calls.is_empty());
        if expected_trace == Some(" B") {
            assert_eq!(delta.extra["mistral_thinking_blocks"], json!([closing]));
        }
        accumulator.push(&chunk);
    }
    let mut final_event = event(Value::Null);
    final_event["choices"][0]["finish_reason"] = json!("stop");
    accumulator.push(
        &decoder
            .decode_data(&final_event.to_string(), None)
            .unwrap()
            .unwrap(),
    );
    assert!(decoder.decode_data("[DONE]", None).unwrap().is_none());
    assert!(decoder.is_complete());
    let response = accumulator.finish();
    let choice = &response.choices[0];
    assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
    assert_eq!(choice.message.content, Content::from("{\"x\":12}"));
    assert_eq!(choice.reasoning_content.as_deref(), Some("A B"));
    assert_eq!(choice.message.reasoning_content, choice.reasoning_content);
}

#[test]
fn plain_and_multipart_replies_and_tool_calls_keep_their_shape() {
    for content in [
        json!("answer"),
        json!([text("a"), text("b")]),
        json!([{"type":"image_url","image_url":{"url":"https://example.org/a"}}]),
        Value::Null,
    ] {
        let mut wire = reply(content);
        wire["choices"][0]["message"]
            .as_object_mut()
            .unwrap()
            .remove("tool_calls");
        let native: MistralChatResponse = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(serde_json::to_value(native).unwrap(), wire);
    }
    let mut wire = reply(json!([thinking("tool needed")]));
    wire["choices"][0]["message"]["tool_calls"] =
        json!([{"id":"call","type":"function","function":{"name":"lookup","arguments":"{}"}}]);
    let response: MistralChatResponse = serde_json::from_value(wire).unwrap();
    let message = &response.as_ref().choices[0].message;
    assert_eq!(message.content, Content::None);
    assert_eq!(message.reasoning_content.as_deref(), Some("tool needed"));
    assert_eq!(message.tool_calls[0].id, "call");
}

#[test]
fn each_choice_keeps_its_own_answer_reasoning_and_tool_calls() {
    let mut wire = event(json!([thinking("one"), text("ok")]));
    wire["choices"]
        .as_array_mut()
        .unwrap()
        .push(json!({"index":1, "delta":{
            "role":"assistant", "content":[thinking("two")],
            "tool_calls":[{"index":0,"id":"call","function":{"name":"lookup","arguments":"{}"}}]
        }}));
    let chunk: MistralStreamChunk = serde_json::from_value(wire.clone()).unwrap();
    let choices = &chunk.as_ref().choices;
    assert_eq!(choices[0].delta.reasoning_content.as_deref(), Some("one"));
    assert_eq!(choices[0].delta.content.as_deref(), Some("ok"));
    assert!(choices[0].delta.tool_calls.is_empty());
    assert_eq!(choices[1].delta.reasoning_content.as_deref(), Some("two"));
    assert_eq!(choices[1].delta.content, None);
    assert_eq!(choices[1].delta.tool_calls[0].id.as_deref(), Some("call"));
    wire["choices"][1]["delta"]["content"] = json!([{"type":"future"}]);
    assert!(serde_json::from_value::<MistralStreamChunk>(wire).is_err());
}

#[test]
fn malformed_or_unsupported_chunks_reject_whole_replies_and_poison_streams() {
    for invalid in [
        json!({"type":"thinking"}),
        json!({"type":"thinking","thinking":"wrong"}),
        json!({"type":"thinking","thinking":[text("ok"),{"type":"text","text":null}]}),
        json!({"type":"thinking","thinking":[{"type":"reference","text":"wrong"}]}),
        json!({"type":"thinking","thinking":[],"signature":true}),
        json!({"type":"text","text":42}),
        json!({"type":"future","text":"ignored?"}),
        json!({"type":"image_url","image_url":{"url":"https://example.org/a"}}),
        json!(null),
    ] {
        let content = json!([thinking("trace"), text("{}"), invalid]);
        assert!(serde_json::from_value::<MistralChatResponse>(reply(content.clone())).is_err());
        let mut decoder = GenericStreamDecoder::<Mistral>::new();
        decoder
            .decode_data(&event(json!("{}")).to_string(), None)
            .unwrap();
        assert!(decoder
            .decode_data(&event(content).to_string(), None)
            .is_err());
        for next in [event(json!("more")).to_string(), "[DONE]".to_owned()] {
            assert!(matches!(
                decoder.decode_data(&next, None),
                Err(StreamError::PreviouslyFailed)
            ));
        }
        assert!(!decoder.is_done());
        assert!(!decoder.is_complete());
    }
}

#[test]
fn conflicting_reasoning_and_duplicate_content_are_errors() {
    let mut wire = reply(json!([thinking("a")]));
    wire["choices"][0]["reasoning_content"] = json!("b");
    assert!(serde_json::from_value::<MistralChatResponse>(wire).is_err());
    let mut wire = event(json!([thinking("a")]));
    wire["choices"][0]["delta"]["reasoning_content"] = json!("b");
    assert!(serde_json::from_value::<MistralStreamChunk>(wire).is_err());
    let wire = r#"{"model":"test","choices":[{"index":0,"delta":{"content":[],"content":"ok"}}]}"#;
    assert!(serde_json::from_str::<MistralStreamChunk>(wire).is_err());
}
