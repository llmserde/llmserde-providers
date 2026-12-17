//! Decoder and accumulator integrity regressions for streamed provider events.
//!
//! Each case is a synthetic input that either violates stream ordering or
//! identity, or exercises a fragment pattern a decoder is allowed to see. The
//! parser rejects the former rather than manufacturing a usable tool call, and
//! preserves the latter: server-tool blocks stay protocol data and never
//! become caller `tool_calls`, partial or unapplied native input is retained as
//! evidence and refuses replay, and a closed content block cannot be reopened
//! by a late delta.
//!
//! These regressions are not part of the conformance corpus and do not expand
//! its coverage; `conformance/SOURCES.md` records the contracts they were
//! derived from.

use llmserde_providers::{
    providers::{anthropic::Anthropic, openai::OpenAi},
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder, StreamError},
};
#[test]
fn contradictory_tool_identity_is_rejected() {
    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let mut acc = StreamAccumulator::new();
    for (n, (id, name, args)) in [("call_a", "first", "{}"), ("call_b", "second", "{}")]
        .into_iter()
        .enumerate()
    {
        let data=serde_json::json!({"model":"audit","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":args}}]}}]}).to_string();
        if n == 0 {
            acc.push(&decoder.decode_data(&data, None).unwrap().unwrap());
        } else {
            assert!(matches!(
                decoder.decode_data(&data, None),
                Err(StreamError::ConflictingToolIdentity { index: 0 })
            ));
        }
    }
    assert!(!decoder.is_complete());
    assert!(decoder.decode_data("[DONE]", None).is_err());
}
#[test]
fn orphan_anthropic_arguments_are_rejected() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let data = r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#;
    assert!(matches!(
        decoder.decode_data(data, None),
        Err(StreamError::Convert(
            llmserde_providers::convert::ConvertError::MissingField { .. }
        ))
    ));
    assert!(!decoder.is_complete());
    assert!(decoder
        .decode_data(r#"{"type":"message_stop"}"#, None)
        .is_err());
}
#[test]
#[cfg(feature = "openai-responses")]
fn responses_mixed_refusal_text_is_not_duplicated() {
    use llmserde_providers::responses::{OutputItem, ResponseAccumulator, ResponseStreamEvent};
    let mut acc = ResponseAccumulator::new();
    for value in [
        serde_json::json!({"type":"response.created","response":{"id":"r","status":"in_progress","output":[]},"sequence_number":0}),
        serde_json::json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m","role":"assistant","content":[]},"sequence_number":1}),
        serde_json::json!({"type":"response.refusal.delta","output_index":0,"content_index":0,"item_id":"m","delta":"No","sequence_number":2}),
        serde_json::json!({"type":"response.output_text.delta","output_index":0,"content_index":1,"item_id":"m","delta":"Alternative","sequence_number":3}),
    ] {
        let event: ResponseStreamEvent = serde_json::from_value(value).unwrap();
        acc.push(&event).unwrap();
    }
    let response = acc.accumulated().unwrap();
    let OutputItem::Message(m) = &response.output[0] else {
        panic!()
    };
    assert_eq!(
        serde_json::to_value(&m.content).unwrap(),
        serde_json::json!([
            {"type":"refusal","refusal":"No"},
            {"type":"output_text","text":"Alternative","annotations":[]}
        ])
    );
}

#[test]
fn refusal_only_delta_is_preserved() {
    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let frame = r#"{"model":"audit","choices":[{"index":0,"delta":{"refusal":"Cannot comply"}}]}"#;
    let chunk = decoder
        .decode_data(frame, None)
        .unwrap()
        .expect("refusal is observable output");
    assert_eq!(chunk.choices[0].delta.extra["refusal"], "Cannot comply");
}

#[test]
fn anthropic_legitimate_argument_fragments_keep_identity() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let mut acc = StreamAccumulator::new();
    let start = r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"weather","input":{}}}"#;
    acc.push(&decoder.decode_data(start, None).unwrap().unwrap());
    for fragment in ["{", "}"] {
        let event = serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":fragment}});
        acc.push(
            &decoder
                .decode_data(&event.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    let r = acc.finish();
    let call = &r.choices[0].message.tool_calls[0];
    assert_eq!(call.id, "toolu_1");
    assert_eq!(call.function.name, "weather");
    assert_eq!(call.function.arguments, "{}");
}

#[test]
fn accumulated_refusal_preserves_fragments_and_null() {
    let mut decoder = GenericStreamDecoder::<OpenAi>::new();
    let mut acc = StreamAccumulator::new();
    for refusal in [
        serde_json::Value::Null,
        serde_json::json!("Cannot "),
        serde_json::json!("comply"),
    ] {
        let raw=serde_json::json!({"model":"audit","choices":[{"index":0,"delta":{"refusal":refusal}}]}).to_string();
        acc.push(&decoder.decode_data(&raw, None).unwrap().unwrap());
    }
    assert_eq!(
        acc.finish().choices[0].message.extra["refusal"],
        "Cannot comply"
    );
}

#[test]
fn anthropic_server_blocks_are_protocol_data_not_caller_calls() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let mut acc = StreamAccumulator::new();
    let frames = [
        serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{},"future":null}}),
        serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}),
        serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"weather\"}"}}),
        serde_json::json!({"type":"content_block_stop","index":0}),
        serde_json::json!({"type":"content_block_start","index":1,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"title":"é","url":"https://example.org"}]}}),
        serde_json::json!({"type":"content_block_stop","index":1}),
        serde_json::json!({"type":"message_stop"}),
    ];
    for frame in frames {
        let chunk = decoder
            .decode_data(&frame.to_string(), None)
            .unwrap()
            .unwrap();
        assert!(chunk.choices[0].delta.tool_calls.is_empty());
        assert_eq!(chunk.choices[0].delta.extra["anthropic_event"], frame);
        acc.push(&chunk);
    }
    assert!(decoder.is_complete());
    let result = acc.finish();
    let message = &result.choices[0].message;
    assert!(message.tool_calls.is_empty());
    assert_eq!(
        message.extra["anthropic_content"][0],
        serde_json::json!({"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"weather"},"future":null})
    );
    assert_eq!(
        message.extra["anthropic_content"][1]["content"][0]["title"],
        "é"
    );
}

#[test]
fn anthropic_raw_content_replays_unknown_fields_and_tools() {
    use llmserde_providers::convert::{FromProviderResponse, IntoProviderRequest};
    use llmserde_providers::providers::anthropic::AnthropicResponse;
    use llmserde_providers::types::ChatRequest;
    let blocks = serde_json::json!([
        {"type":"text","text":"Hello","citations":null,"future":{"v":1}},
        {"type":"server_tool_use","id":"srv_1","name":"web_search","input":{},"future":null},
        {"type":"web_search_tool_result","tool_use_id":"srv_1","content":[]}
    ]);
    let native: AnthropicResponse =
        serde_json::from_value(serde_json::json!({"id":"m","model":"audit","content":blocks}))
            .unwrap();
    let response = Anthropic::from_provider_response(native).unwrap();
    assert_eq!(
        response.choices[0].message.extra["anthropic_content"],
        blocks
    );
    assert_eq!(response.choices[0].message.content.to_string(), "Hello");
    let mut request = ChatRequest {
        model: "audit".into(),
        messages: vec![response.choices[0].message.clone()],
        ..Default::default()
    };
    request.extra.insert(
        "anthropic_tools".into(),
        serde_json::json!([{"type":"web_search_20250305","name":"web_search","max_uses":1}]),
    );
    let wire = serde_json::to_value(Anthropic::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(wire["messages"][0]["content"], blocks);
    assert_eq!(wire["tools"][0]["type"], "web_search_20250305");
    assert!(wire.get("anthropic_tools").is_none());
}

#[test]
fn incomplete_native_input_retains_evidence_and_refuses_replay_until_discarded() {
    use llmserde_providers::convert::IntoProviderRequest;
    use llmserde_providers::providers::anthropic::clear_anthropic_content;
    use llmserde_providers::types::{ChatRequest, Content};
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let mut acc = StreamAccumulator::new();
    for event in [
        serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}),
        serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}),
        serde_json::json!({"type":"content_block_stop","index":0}),
        serde_json::json!({"type":"message_stop"}),
    ] {
        acc.push(
            &decoder
                .decode_data(&event.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    let mut message = acc.finish().choices.remove(0).message;
    assert_eq!(message.extra["anthropic_content_incomplete"], true);
    assert_eq!(
        message.extra["anthropic_partial_blocks"][0]["input_json"],
        "{\"q\":"
    );
    let mut request = ChatRequest {
        model: "audit".into(),
        messages: vec![message.clone()],
        ..Default::default()
    };
    assert!(Anthropic::into_provider_request(&request).is_err());
    clear_anthropic_content(&mut message);
    message.content = Content::Text("Explicit replacement".into());
    request.messages = vec![message];
    let wire = serde_json::to_value(Anthropic::into_provider_request(&request).unwrap()).unwrap();
    assert_eq!(
        wire["messages"][0]["content"][0]["text"],
        "Explicit replacement"
    );
}

#[test]
fn input_delta_after_block_stop_is_rejected() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    decoder
        .decode_data(
            include_str!("fixtures/anthropic_server_tool_start.json"),
            None,
        )
        .unwrap();
    decoder
        .decode_data(r#"{"type":"content_block_stop","index":0}"#, None)
        .unwrap();
    assert!(decoder.decode_data(r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,None).is_err());
    assert!(!decoder.is_complete());
}

#[test]
fn malformed_native_block_and_unapplied_delta_do_not_panic_or_replay() {
    use llmserde_providers::convert::IntoProviderRequest;
    use llmserde_providers::types::{ChatRequest, ChatStreamChunk, StreamChoice, StreamDelta};
    let mut acc = StreamAccumulator::new();
    for event in [
        serde_json::json!({"type":"content_block_start","index":0,"content_block":null}),
        serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":{"url":"x"}}}),
        serde_json::json!({"type":"content_block_stop","index":0}),
        serde_json::json!({"type":"message_stop"}),
    ] {
        let mut delta = StreamDelta::default();
        delta.extra.insert("anthropic_event".into(), event);
        acc.push(&ChatStreamChunk::new(
            "audit",
            vec![StreamChoice::new(0, delta)],
        ));
    }
    let response = acc.finish();
    assert_eq!(
        response.choices[0].message.extra["anthropic_content_incomplete"],
        true
    );
    let request = ChatRequest {
        model: "audit".into(),
        messages: vec![response.choices[0].message.clone()],
        ..Default::default()
    };
    assert!(Anthropic::into_provider_request(&request).is_err());
}

#[test]
fn duplicate_native_block_start_does_not_replace_observed_content() {
    use llmserde_providers::types::{ChatStreamChunk, StreamChoice, StreamDelta};
    let original = serde_json::json!({
        "type":"content_block_start","index":0,
        "content_block":{"type":"text","text":"original"}
    });
    let replacement = serde_json::json!({
        "type":"content_block_start","index":0,
        "content_block":{"type":"text","text":"replacement"}
    });
    let mut accumulator = StreamAccumulator::new();
    for event in [
        original,
        replacement.clone(),
        serde_json::json!({"type":"content_block_stop","index":0}),
        serde_json::json!({"type":"message_stop"}),
    ] {
        let mut delta = StreamDelta::default();
        delta.extra.insert("anthropic_event".into(), event);
        accumulator.push(&ChatStreamChunk::new(
            "audit",
            vec![StreamChoice::new(0, delta)],
        ));
    }
    let response = accumulator.finish();
    let extra = &response.choices[0].message.extra;
    assert_eq!(extra["anthropic_content"][0]["text"], "original");
    assert_eq!(extra["anthropic_content_incomplete"], true);
    assert_eq!(
        extra["anthropic_unapplied_events"],
        serde_json::json!([replacement])
    );
}

#[test]
fn caller_tool_after_server_blocks_has_no_phantom_calls() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let mut acc = StreamAccumulator::new();
    for event in [
        serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}),
        serde_json::json!({"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"caller3","name":"f","input":{}}}),
        serde_json::json!({"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
    ] {
        acc.push(
            &decoder
                .decode_data(&event.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    let response = acc.finish();
    let calls = &response.choices[0].message.tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "caller3");
    assert_eq!(calls[0].function.arguments, "{}");
}

#[test]
fn stateless_server_start_preserves_protocol_metadata() {
    use llmserde_providers::convert::FromProviderStreamEvent;
    use llmserde_providers::providers::anthropic::AnthropicStreamEvent;
    let event: AnthropicStreamEvent =
        serde_json::from_str(include_str!("fixtures/anthropic_server_tool_start.json")).unwrap();
    let chunk = Anthropic::from_stream_event(event).unwrap().unwrap();
    assert!(chunk.choices[0].delta.tool_calls.is_empty());
    assert_eq!(
        chunk.choices[0].delta.extra["anthropic_event"]["content_block"]["type"],
        "server_tool_use"
    );
}

#[test]
fn native_response_content_roundtrip_preserves_fields_but_honors_edits() {
    use llmserde_providers::providers::anthropic::{AnthropicContentBlock, AnthropicResponse};
    let blocks = serde_json::json!([{"type":"server_tool_use","id":"s","name":"web_search","input":{},"future_field":null}]);
    let mut response: AnthropicResponse =
        serde_json::from_value(serde_json::json!({"id":"m","model":"audit","content":blocks}))
            .unwrap();
    assert_eq!(serde_json::to_value(&response).unwrap()["content"], blocks);
    if let AnthropicContentBlock::ServerToolUse { input, .. } = &mut response.content[0] {
        *input = serde_json::json!({"query":"edit"});
    }
    assert_eq!(
        serde_json::to_value(&response).unwrap()["content"][0]["input"],
        serde_json::json!({"query":"edit"})
    );
}

fn assert_closed_block_rejects_delta(block: serde_json::Value, delta: serde_json::Value) {
    use llmserde_providers::convert::IntoProviderRequest;
    use llmserde_providers::types::{ChatRequest, ChatStreamChunk, StreamChoice, StreamDelta};
    let start = serde_json::json!({"type":"content_block_start","index":0,"content_block":block});
    let stop = serde_json::json!({"type":"content_block_stop","index":0});
    let late = serde_json::json!({"type":"content_block_delta","index":0,"delta":delta});
    // Explicit accumulator callers must not bypass lifecycle preservation.
    let mut acc = StreamAccumulator::new();
    for event in [
        &start,
        &stop,
        &late,
        &serde_json::json!({"type":"message_stop"}),
    ] {
        let mut delta = StreamDelta::default();
        delta.extra.insert("anthropic_event".into(), event.clone());
        acc.push(&ChatStreamChunk::new(
            "audit",
            vec![StreamChoice::new(0, delta)],
        ));
    }
    let response = acc.finish();
    let message = &response.choices[0].message;
    assert_eq!(message.extra["anthropic_content"][0], block);
    assert_eq!(message.extra["anthropic_content_incomplete"], true);
    assert_eq!(
        message.extra["anthropic_unapplied_events"],
        serde_json::json!([late])
    );
    let request = ChatRequest {
        model: "audit".into(),
        messages: vec![message.clone()],
        ..Default::default()
    };
    assert!(Anthropic::into_provider_request(&request).is_err());
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    decoder.decode_data(&start.to_string(), None).unwrap();
    decoder.decode_data(&stop.to_string(), None).unwrap();
    assert!(decoder.decode_data(&late.to_string(), None).is_err());
    assert!(decoder
        .decode_data(r#"{"type":"message_stop"}"#, None)
        .is_err());
    assert!(!decoder.is_complete());
}

#[test]
fn closed_block_refuses_late_text() {
    assert_closed_block_rejects_delta(
        serde_json::json!({"type":"text","text":"original"}),
        serde_json::json!({"type":"text_delta","text":"late"}),
    );
}
#[test]
fn closed_block_refuses_late_thinking() {
    assert_closed_block_rejects_delta(
        serde_json::json!({"type":"thinking","thinking":"original","signature":"s"}),
        serde_json::json!({"type":"thinking_delta","thinking":"late"}),
    );
}
#[test]
fn closed_block_refuses_late_signature() {
    assert_closed_block_rejects_delta(
        serde_json::json!({"type":"thinking","thinking":"original","signature":"s"}),
        serde_json::json!({"type":"signature_delta","signature":"late"}),
    );
}
#[test]
fn closed_block_refuses_late_citation() {
    assert_closed_block_rejects_delta(
        serde_json::json!({"type":"text","text":"original","citations":[]}),
        serde_json::json!({"type":"citations_delta","citation":{"url":"late"}}),
    );
}
#[test]
fn closed_block_refuses_late_input() {
    assert_closed_block_rejects_delta(
        serde_json::json!({"type":"server_tool_use","id":"s","name":"web_search","input":{}}),
        serde_json::json!({"type":"input_json_delta","partial_json":"{\"late\":true}"}),
    );
}
#[test]
fn closed_block_refuses_unknown_late_delta() {
    assert_closed_block_rejects_delta(
        serde_json::json!({"type":"text","text":"original"}),
        serde_json::json!({"type":"future_delta","future":"late"}),
    );
}

#[test]
fn adjacent_open_blocks_remain_usable_after_previous_stop() {
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    let mut acc = StreamAccumulator::new();
    for index in 0..2 {
        for event in [
            serde_json::json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}}),
            serde_json::json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":format!("block{index}")}}),
            serde_json::json!({"type":"content_block_stop","index":index}),
        ] {
            acc.push(
                &decoder
                    .decode_data(&event.to_string(), None)
                    .unwrap()
                    .unwrap(),
            );
        }
    }
    acc.push(
        &decoder
            .decode_data(r#"{"type":"message_stop"}"#, None)
            .unwrap()
            .unwrap(),
    );
    let response = acc.finish();
    let extra = &response.choices[0].message.extra;
    assert_eq!(
        extra["anthropic_content"],
        serde_json::json!([{"type":"text","text":"block0"},{"type":"text","text":"block1"}])
    );
    assert!(!extra.contains_key("anthropic_content_incomplete"));
    assert!(decoder.is_complete());
}
