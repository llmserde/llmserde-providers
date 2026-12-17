//! Synthetic OpenRouter Chat Completions frames and next-turn request bodies.
//! No network, provider credentials or real reasoning transcripts.
#![cfg(feature = "openai")]

use llmserde_providers::{
    convert::{FromProviderResponse, IntoProviderRequest},
    providers::openai::OpenAi,
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder},
    types::{ChatRequest, ChatResponse, ChatStreamChunk},
};
use serde_json::{json, Value};

fn frame(index: u32, delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id":"fixture", "model":"offline",
        "choices":[{"index":index, "delta":delta, "finish_reason":finish}]
    })
}

fn push(acc: &mut StreamAccumulator, index: u32, delta: Value) {
    let c: ChatStreamChunk = serde_json::from_value(frame(index, delta, None)).unwrap();
    acc.push(&c);
}

fn next_request(response: &ChatResponse) -> Value {
    let mut request: ChatRequest = serde_json::from_value(json!({
        "model":"offline",
        "messages":[{"role":"user","content":"look up 42"}],
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{
            "type":"object","properties":{"id":{"type":"integer"}}
        }}}]
    }))
    .unwrap();
    request.messages.push(response.choices[0].message.clone());
    request.messages.push(
        serde_json::from_value(json!({"role":"tool","tool_call_id":"call_42","content":"done"}))
            .unwrap(),
    );
    serde_json::to_value(OpenAi::into_provider_request(&request).unwrap()).unwrap()
}

#[test]
fn streamed_tool_replay_matches_the_whole_reply_with_reused_indices() {
    let details = json!([
        {"type":"reasoning.summary","summary":"ha ha","index":0,"format":"openai-responses-v1"},
        {"type":"reasoning.encrypted","data":"opaque-1","index":0,"id":"e1"},
        {"type":"reasoning.encrypted","data":"opaque-2","index":0,"id":"e2"}
    ]);
    let tool = json!({"id":"call_42","type":"function","function":{"name":"lookup","arguments":"{\"id\":42}"}});
    let whole = OpenAi::from_provider_response(serde_json::from_value(json!({
        "model":"offline","choices":[{"index":0,"finish_reason":"tool_calls",
            "message":{"role":"assistant","content":null,"reasoning_details":details,"tool_calls":[tool]}}]
    })).unwrap()).unwrap();
    let expected = next_request(&whole);
    assert_eq!(expected["messages"][1]["reasoning_details"], details);
    assert_eq!(expected["messages"][1]["tool_calls"][0], tool);

    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let mut acc = StreamAccumulator::new();
    for delta in [
        json!({"role":"assistant","reasoning_details":[{"type":"reasoning.summary","summary":"ha","index":0}]}),
        json!({"reasoning_details":[{"type":"reasoning.summary","summary":" ha","index":0,"format":"openai-responses-v1"}]}),
        json!({"reasoning_details":[details[1],details[2]]}),
        json!({"tool_calls":[{"index":0,"id":"call_42","type":"function","function":{"name":"lookup","arguments":"{\"id\":"}}]}),
        json!({"tool_calls":[{"index":0,"function":{"arguments":"42}"}}]}),
        json!({}),
    ] {
        let finish = (delta == json!({})).then_some("tool_calls");
        let chunk = decoder
            .decode_data(&frame(0, delta.clone(), finish).to_string(), None)
            .unwrap()
            .unwrap();
        if let Some(raw) = delta.get("reasoning_details") {
            assert_eq!(&chunk.choices[0].delta.extra["reasoning_details"], raw);
        }
        acc.push(&chunk);
    }
    assert!(decoder.decode_data("[DONE]", None).unwrap().is_none());
    assert!(decoder.is_complete());
    assert!(acc.is_complete());
    assert!(!acc.has_invalid_reasoning_details(0));
    assert_eq!(next_request(&acc.snapshot()), expected);
    assert_eq!(next_request(&acc.finish()), expected);
}

#[test]
fn late_signature_closes_one_text_block_and_the_next_starts_fresh() {
    let mut acc = StreamAccumulator::new();
    for delta in [
        json!({"reasoning_details":[{"type":"reasoning.text","text":"⚡","id":null,"signature":null}]}),
        json!({"reasoning_details":[{"type":"reasoning.text","text":"⚡","id":"a"}]}),
        json!({"content":"reply"}),
        json!({"reasoning_details":[{"type":"reasoning.text","signature":"first","format":"anthropic-claude-v1"}]}),
        json!({"reasoning_details":[{"type":"reasoning.text","text":"b","signature":"second"}]}),
    ] {
        push(&mut acc, 0, delta);
    }
    let result = acc.finish();
    let message = &result.choices[0].message;
    assert_eq!(message.content.to_string(), "reply");
    assert_eq!(
        message.extra["reasoning_details"],
        json!([
            {"type":"reasoning.text","text":"⚡⚡","id":"a","signature":"first","format":"anthropic-claude-v1"},
            {"type":"reasoning.text","text":"b","signature":"second"}
        ])
    );
}

#[test]
fn interleaved_streams_keep_choice_local_fragments_and_snapshot_boundaries() {
    let mut acc = StreamAccumulator::new();
    push(
        &mut acc,
        4,
        json!({"reasoning_details":[
            {"type":"reasoning.text","text":"late","signature":""}
        ]}),
    );
    push(
        &mut acc,
        1,
        json!({"reasoning_details":[
            {"type":"reasoning.text","text":"other"}
        ]}),
    );
    let before = acc.snapshot();
    push(
        &mut acc,
        4,
        json!({"reasoning_details":[
            {"type":"reasoning.text","text":" update","signature":"closed"}
        ]}),
    );
    push(
        &mut acc,
        1,
        json!({"reasoning_details":[
            {"type":"reasoning.text","text":" choice"}
        ]}),
    );
    assert!(!acc.is_complete());
    let after = acc.finish();
    assert_eq!(
        before.choices[1].message.extra["reasoning_details"][0]["text"],
        "late"
    );
    assert_eq!(
        after.choices[1].message.extra["reasoning_details"],
        json!([
            {"type":"reasoning.text","text":"late update","signature":"closed"}
        ])
    );
    assert_eq!(
        after.choices[0].message.extra["reasoning_details"],
        json!([
            {"type":"reasoning.text","text":"other choice"}
        ])
    );
}

#[test]
fn preserve_block_boundaries_wire_order_and_unknown_extensions_without_index_allocation() {
    let items = json!([
        {"type":"reasoning.summary","summary":"x","id":"a","index":4294967295_u32},
        {"type":"reasoning.summary","summary":"y","id":"b","index":4294967295_u32},
        {"type":"reasoning.summary","summary":"z","id":"b","index":0},
        {"type":"reasoning.text","text":"a","future":1},
        {"type":"reasoning.text","text":"b","future":2},
        {"type":"reasoning.future","payload":{"kept":true}},
        {"type":"reasoning.future","payload":{"kept":true}}
    ]);
    let mut acc = StreamAccumulator::new();
    push(&mut acc, 0, json!({"reasoning_details":items}));
    assert_eq!(
        acc.finish().choices[0].message.extra["reasoning_details"],
        items
    );
}

#[test]
fn absent_null_and_empty_are_separate_from_encrypted_and_plain_reasoning_channels() {
    let mut acc = StreamAccumulator::new();
    push(
        &mut acc,
        5,
        json!({"reasoning_details":[],"reasoning_content":"first"}),
    );
    push(
        &mut acc,
        3,
        json!({"reasoning_content":"a","encrypted_content":"opaque"}),
    );
    push(
        &mut acc,
        0,
        json!({"reasoning_details":null,"content":"ok"}),
    );
    push(
        &mut acc,
        5,
        json!({"reasoning_details":null,"reasoning_content":"second"}),
    );
    push(&mut acc, 3, json!({"reasoning_content":"b"}));
    let choices = acc.finish().choices;
    assert_eq!(choices.len(), 3);
    assert!(choices[0].message.extra.is_empty());
    assert_eq!(choices[1].message.reasoning_content.as_deref(), Some("ab"));
    assert_eq!(choices[1].message.extra.len(), 1);
    assert_eq!(choices[1].message.extra["encrypted_content"], "opaque");
    assert_eq!(choices[2].message.extra["reasoning_details"], json!([]));
    assert_eq!(
        choices[2].message.reasoning_content.as_deref(),
        Some("firstsecond")
    );
}

#[test]
fn malformed_frames_suppress_only_the_affected_sequence_even_after_more_frames() {
    let good = json!([{"type":"reasoning.summary","summary":"valid"}]);
    for bad in [
        json!(false),
        json!([null]),
        json!([{}]),
        json!([{"type":"reasoning.text","signature":12}]),
        json!([{"type":"reasoning.summary","summary":false}]),
        json!([{"type":"reasoning.encrypted"}]),
        json!([{"type":"reasoning.text","index":-1}]),
    ] {
        let mut acc = StreamAccumulator::new();
        push(&mut acc, 2, json!({"reasoning_details":good}));
        push(&mut acc, 2, json!({"reasoning_details":bad}));
        push(&mut acc, 0, json!({"reasoning_details":good}));
        push(
            &mut acc,
            2,
            json!({"reasoning_details":good, "content":"reply"}),
        );
        assert!(acc.has_invalid_reasoning_details(2));
        assert!(!acc.has_invalid_reasoning_details(0));
        assert!(!acc.has_invalid_encrypted_content(2));
        let choices = acc.finish().choices;
        assert_eq!(choices[0].message.extra["reasoning_details"], good);
        assert!(!choices[1].message.extra.contains_key("reasoning_details"));
        assert_eq!(choices[1].message.content.to_string(), "reply");
    }
}
