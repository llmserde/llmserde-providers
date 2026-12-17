#![cfg(feature = "openai")]

//! Synthetic cases derived from oMLX, not live captures.
//! Source: https://github.com/jundot/omlx/blob/5dcfe2430b73a86e871de13019c93e047f0aba9a/omlx/api/openai_models.py
//! Serialization: https://github.com/jundot/omlx/blob/5dcfe2430b73a86e871de13019c93e047f0aba9a/omlx/server.py#L4562
//! AssistantMessage.content is optional; server replies exclude None fields.

use llmserde_providers::providers::openai::{OpenAi, OpenAiChatResponse};
use llmserde_providers::types::{ChatRequest, Content, Message};
use llmserde_providers::{FromProviderResponse, IntoProviderRequest};
use serde_json::{json, Value};

fn response(message: Value) -> Value {
    json!({"id":"omlx-test","model":"local-model","choices":[{
        "index":0,"message":message,"finish_reason":"stop"
    }]})
}

#[test]
fn absent_response_content_is_absence_not_empty_text() {
    for message in [
        json!({"role":"assistant","reasoning_content":"inspect the source"}),
        json!({"role":"assistant","tool_calls":[{"id":"call_1","type":"function",
            "function":{"name":"read_file","arguments":"{\"path\":\"src/lib.rs\"}"}}]}),
        json!({"role":"assistant","refusal":"declined"}),
        json!({"role":"assistant"}),
    ] {
        let native: OpenAiChatResponse = serde_json::from_value(response(message.clone())).unwrap();
        let canonical = OpenAi::from_provider_response(native).unwrap();
        let actual = &canonical.choices[0].message;
        assert_eq!(actual.content, Content::None);
        let encoded = serde_json::to_value(actual).unwrap();
        for (key, value) in message.as_object().unwrap() {
            assert_eq!(&encoded[key], value, "{key}");
        }
        // Canonical encoding is not an archive of field presence or wire bytes.
        assert_eq!(encoded.get("content"), Some(&Value::Null));
        assert!(canonical.raw.is_none());
    }
}

#[test]
fn explicit_null_empty_text_and_parts_remain_distinct() {
    for (wire, expected) in [
        (Value::Null, Content::None),
        (json!(""), Content::Text(String::new())),
        (json!([]), Content::Parts(vec![])),
    ] {
        let native: OpenAiChatResponse =
            serde_json::from_value(response(json!({"role":"assistant","content":wire}))).unwrap();
        assert_eq!(native.as_ref().choices[0].message.content, expected);
    }
}

#[test]
fn malformed_fields_are_not_recovered_as_absence() {
    for content in [
        json!(7),
        json!(true),
        json!({"text":"not a content part array"}),
    ] {
        assert!(serde_json::from_value::<OpenAiChatResponse>(response(
            json!({"role":"assistant","content":content})
        ))
        .is_err());
    }
    for message in [
        json!({"content":"missing role"}),
        json!({"role":null}),
        json!({"role":"assistant","reasoning_content":7}),
        json!({"role":"assistant","tool_calls":false}),
        json!({"role":"assistant","tool_calls":[{"id":"x","type":"function",
            "function":{"name":"read_file","arguments":{}}}]}),
    ] {
        assert!(serde_json::from_value::<OpenAiChatResponse>(response(message)).is_err());
    }
    assert!(serde_json::from_str::<Message>(
        r#"{"role":"assistant","content":null,"content":"second"}"#
    )
    .is_err());
}

#[test]
fn reasoning_and_tool_continuation_use_the_existing_chat_codec() {
    let native: OpenAiChatResponse = serde_json::from_value(response(json!({
        "role":"assistant","reasoning_content":"inspect source",
        "tool_calls":[{"id":"call_1","type":"function","function":{
            "name":"read_file","arguments":"{\"path\":\"src/lib.rs\"}"}}],
        "server_annotation":{"opaque":true}
    })))
    .unwrap();
    let assistant = OpenAi::from_provider_response(native)
        .unwrap()
        .choices
        .remove(0)
        .message;
    let request = ChatRequest {
        model: "local-model".into(),
        messages: vec![assistant],
        ..Default::default()
    };
    let body = serde_json::to_value(OpenAi::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(body["messages"][0]["reasoning_content"], "inspect source");
    assert!(body["messages"][0].get("reasoning").is_none());
    assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "call_1");
    assert_eq!(
        body["messages"][0]["server_annotation"],
        json!({"opaque":true})
    );
}
