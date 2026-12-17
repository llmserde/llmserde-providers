//! Offline controls shared with the source-only deployment harness.
#![cfg(feature = "openai")]

use llmserde_providers::types::{ChatResponse, Content, FinishReason};
use serde_json::{json, Value};

#[path = "support/hosted.rs"]
mod hosted;
use hosted::{valid_structured_reply, valid_tool_reply};

#[test]
fn smoke_qualification_requires_an_unambiguous_completed_reply() {
    let expected = json!({"backend":"demo","status":"ok"}).to_string();
    let mut reply: ChatResponse = serde_json::from_value(json!({
        "model":"offline","choices":[{"index":0,"finish_reason":"stop",
            "message":{"role":"assistant","content":expected}}]
    }))
    .unwrap();
    assert!(valid_structured_reply(&reply, "demo"));
    assert!(!valid_structured_reply(&reply, "other"));
    for reason in [
        None,
        Some(FinishReason::Length),
        Some(FinishReason::ContentFilter),
        Some(FinishReason::Other("error".into())),
    ] {
        reply.choices[0].finish_reason = reason;
        assert!(!valid_structured_reply(&reply, "demo"));
    }
    reply.choices[0].finish_reason = Some(FinishReason::Stop);
    reply.choices[0]
        .message
        .extra
        .insert("refusal".into(), json!("refused"));
    assert!(!valid_structured_reply(&reply, "demo"));
    reply.choices[0]
        .message
        .extra
        .insert("refusal".into(), Value::Null);
    assert!(valid_structured_reply(&reply, "demo"));
    reply.choices.push(reply.choices[0].clone());
    assert!(!valid_structured_reply(&reply, "demo"));
    reply.choices.pop();
    for invalid in [
        "  ",
        r#"["demo","ok"]"#,
        "{}",
        r#"{"backend":"demo","status":"ok","status":"ok"}"#,
        r#"{"backend":"demo","status":"ok","other":true}"#,
    ] {
        reply.choices[0].message.content = Content::Text(invalid.to_owned());
        assert!(!valid_structured_reply(&reply, "demo"));
    }
}

#[test]
fn smoke_qualification_needs_complete_tool_arguments() {
    let mut reply: ChatResponse = serde_json::from_value(json!({
        "model":"offline","choices":[{"index":0,"finish_reason":"tool_calls",
        "message":{"role":"assistant","content":null,"tool_calls":[
            {"id":"call_1","type":"function","function":{"name":"search_code",
            "arguments":json!({"pattern":"TODO","path":"src/"}).to_string()}}
        ]}}]
    }))
    .unwrap();
    assert!(valid_tool_reply(&reply));
    reply.choices[0].finish_reason = Some(FinishReason::Length);
    assert!(!valid_tool_reply(&reply));
    reply.choices[0].finish_reason = Some(FinishReason::ToolCalls);
    for invalid in [
        "{",
        "{}",
        r#"["TODO","src/"]"#,
        r#"{"pattern":"other","path":"src/"}"#,
        r#"{"path":"src/","pattern":42}"#,
    ] {
        reply.choices[0].message.tool_calls[0].function.arguments = invalid.into();
        assert!(!valid_tool_reply(&reply));
    }
}
