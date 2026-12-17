//! Synthetic GenerateContent regressions, not live model observations.
//! Expectations: ordered text Parts concatenate; complete object-valued calls
//! are distinct proposals, including repeated calls to the same function.
//! See conformance/SOURCES.md for the independent upstream contract.
#![cfg(feature = "google")]
use llmserde_providers::{
    convert::{FromProviderResponse, IntoProviderRequest},
    providers::google::Google,
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder},
    types::{ChatRequest, Content},
};
use serde_json::json;

#[test]
fn inline_media_preprocessing_metadata_is_outside_the_google_part_subset() {
    use llmserde_providers::providers::google::GooglePart;
    // go-genai 5f4fcf0, types.go. These are input-media modifiers.
    for (mime, field, metadata) in [
        (
            "image/png",
            "imageMetadata",
            json!({"referenceType":"MASK"}),
        ),
        ("audio/wav", "audioMetadata", json!({"startOffset":"1s"})),
        (
            "application/pdf",
            "documentMetadata",
            json!({"startPage":1}),
        ),
        (
            "text/csv",
            "spreadsheetMetadata",
            json!({"visibleCells":"A1:B2"}),
        ),
    ] {
        let mut part = json!({"inlineData":{"mimeType":mime,"data":"YQ=="}});
        let plain: GooglePart = serde_json::from_value(part.clone()).unwrap();
        assert_eq!(serde_json::to_value(plain).unwrap(), part);
        part[field] = metadata;
        assert!(serde_json::from_value::<GooglePart>(part.clone()).is_err());
        // If encountered in a candidate, this shape cannot enter either
        // conversion path. No live response is implied by this placement.
        let event = json!({"candidates":[{"content":{"role":"model","parts":[part]}}]});
        assert!(
            serde_json::from_value::<<Google as FromProviderResponse>::Native>(event.clone())
                .is_err()
        );
        let mut decoder = GenericStreamDecoder::<Google>::new();
        assert!(decoder.decode_data(&event.to_string(), None).is_err());
    }
}

#[test]
fn text_parts_do_not_gain_separators_in_either_path() {
    let wire = json!({"candidates":[{"content":{"role":"model","parts":[
        {"text":"ab"},{"text":"cd"},{"text":"\né"}
    ]},"finishReason":"STOP"}]});
    let response =
        Google::from_provider_response(serde_json::from_value(wire.clone()).unwrap()).unwrap();
    assert_eq!(
        response.choices[0].message.content,
        Content::Text("abcd\né".into())
    );
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let chunk = decoder
        .decode_data(&wire.to_string(), None)
        .unwrap()
        .unwrap();
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("abcd\né"));
}

#[test]
fn complete_calls_stay_distinct_across_and_within_events() {
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let mut accumulator = StreamAccumulator::new();
    for parts in [
        json!([{"functionCall":{"name":"lookup","args":{"n":1}}}]),
        json!([{"functionCall":{"name":"lookup","args":{"n":2}}},
               {"functionCall":{"name":"summarize","args":{"n":3}}}]),
    ] {
        let event = json!({"candidates":[{"content":{"role":"model","parts":parts}}]});
        accumulator.push(
            &decoder
                .decode_data(&event.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    let response = accumulator.finish();
    let calls = &response.choices[0].message.tool_calls;
    assert_eq!(calls.len(), 3);
    let mut ids = std::collections::HashSet::new();
    for (i, call) in calls.iter().enumerate() {
        assert!(!call.id.is_empty());
        assert!(ids.insert(&call.id), "synthetic IDs must not collide");
        assert_eq!(
            call.function.name,
            if i == 2 { "summarize" } else { "lookup" }
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&call.function.arguments).unwrap(),
            json!({"n":i+1})
        );
    }
}

#[test]
fn malformed_canonical_arguments_are_not_replaced_by_null() {
    let request: ChatRequest = serde_json::from_value(json!({"model":"test","messages":[{
        "role":"assistant","content":"","tool_calls":[{"id":"call1","type":"function",
        "function":{"name":"lookup","arguments":"PRIVATE_INVALID_ARGUMENTS"}}]
    }]}))
    .unwrap();
    let error = Google::into_provider_request(&request).unwrap_err();
    assert!(!error.to_string().contains("PRIVATE_INVALID_ARGUMENTS"));
}

#[test]
fn partial_argument_markers_refuse_the_response_and_latch_the_stream_decoder() {
    for marker in [
        json!({"partialArgs":[]}),
        json!({"willContinue":true}),
        json!({"willContinue":false}),
    ] {
        let mut call = json!({"name":"lookup","args":{"n":1}});
        call.as_object_mut()
            .unwrap()
            .extend(marker.as_object().unwrap().clone());
        let event = json!({"candidates":[
            {"content":{"role":"model","parts":[{"text":"first candidate"}]}},
            {"content":{"role":"model","parts":[{"text":"prefix"},{"functionCall":call}]}}
        ]});
        let error = Google::from_provider_response(serde_json::from_value(event.clone()).unwrap())
            .unwrap_err();
        assert!(matches!(
            error,
            llmserde_providers::convert::ConvertError::UnsupportedFeature { feature }
                if feature.as_ref() == "Google partial function arguments"
        ));
        let mut decoder = GenericStreamDecoder::<Google>::new();
        assert!(decoder.decode_data(&event.to_string(), None).is_err());
        assert!(!decoder.is_complete());
        assert!(decoder.decode_data("{}", None).is_err());
    }
}

#[test]
fn complete_arguments_survive_absent_or_null_continuation_markers_in_both_paths() {
    for call in [
        json!({"name":"lookup","args":{"n":1}}),
        json!({"name":"lookup","args":{"n":1},"willContinue":null,"partialArgs":null}),
    ] {
        let event =
            json!({"candidates":[{"content":{"role":"model","parts":[{"functionCall":call}]}}]});
        let response =
            Google::from_provider_response(serde_json::from_value(event.clone()).unwrap()).unwrap();
        let chunk = GenericStreamDecoder::<Google>::new()
            .decode_data(&event.to_string(), None)
            .unwrap()
            .unwrap();
        let complete = &response.choices[0].message.tool_calls[0].function;
        let streamed = chunk.choices[0].delta.tool_calls[0]
            .function
            .as_ref()
            .unwrap();
        assert_eq!(complete.name, "lookup");
        assert_eq!(complete.arguments, r#"{"n":1}"#);
        assert_eq!(streamed.name.as_ref(), Some(&complete.name));
        assert_eq!(streamed.arguments.as_ref(), Some(&complete.arguments));
    }
}

// https://ai.google.dev/gemini-api/docs/thought-signatures?generate-content=true
// Parallel calls share a model turn. Only the first call carries a signature.
#[test]
fn signed_parallel_calls_replay_in_order_and_only_echo_native_ids() {
    let parts = json!([
        {"text":"Checking "},
        {"text":"now.","thoughtSignature":"c2lnLTE="},
        {"functionCall":{"id":"native-1","name":"lookup","args":{"city":"Paris"}},"thoughtSignature":"c2lnLTI="},
        {"functionCall":{"name":"lookup","args":{"city":"London"}}}
    ]);
    let event =
        json!({"candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}]});
    let full = Google::from_provider_response(serde_json::from_value(event).unwrap()).unwrap();
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let mut acc = StreamAccumulator::new();
    for (i, part) in parts.as_array().unwrap().iter().enumerate() {
        let wire = json!({"candidates":[{"content":{"role":"model","parts":[part]},
            "finishReason":(i==3).then_some("STOP")}]});
        acc.push(
            &decoder
                .decode_data(&wire.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    for response in [full, acc.finish()] {
        let msg = &response.choices[0].message;
        assert_eq!(msg.content, Content::Text("Checking now.".into()));
        assert_eq!(msg.extra["google_parts"], parts);
        assert_eq!(msg.tool_calls[0].id, "native-1");
        assert_ne!(msg.tool_calls[1].id, "native-1");
        let req: ChatRequest = serde_json::from_value(json!({"model":"fixture","messages":[
            msg,
            {"role":"tool","name":"lookup","tool_call_id":"native-1","content":"{\"temp\":12}"},
            {"role":"tool","name":"lookup","tool_call_id":msg.tool_calls[1].id,"content":"{\"temp\":10}"}
        ]})).unwrap();
        for native in [
            Google::into_provider_request(&req).unwrap(),
            Google::into_provider_request_owned(req.clone()).unwrap(),
        ] {
            let encoded = serde_json::to_value(native).unwrap();
            assert_eq!(
                encoded["contents"],
                json!([
                    {"role":"model","parts":parts},
                    {"role":"user","parts":[
                        {"functionResponse":{"id":"native-1","name":"lookup","response":{"temp":12}}},
                        {"functionResponse":{"name":"lookup","response":{"temp":10}}}
                    ]}
                ])
            );
        }
        let mut reordered = req;
        reordered.messages.swap(1, 2);
        assert!(Google::into_provider_request(&reordered).is_err());
    }
}

#[test]
fn late_empty_signed_text_and_signature_only_parts_keep_candidate_boundaries() {
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let mut acc = StreamAccumulator::new();
    for candidates in [
        json!([
            {"index":2,"content":{"role":"model","parts":[{"text":"a"},{"text":"b"}]}},
            {"index":0,"content":{"role":"model","parts":[{"text":"cd"}]}},
            {"index":1,"content":{"role":"model","parts":[{"text":"plain"}]},"finishReason":"STOP"}
        ]),
        json!([{"index":0,"content":{"role":"model","parts":[{"thoughtSignature":"c2lnLTE="}]}}]),
        json!([{"index":2,"content":{"role":"model","parts":[{"text":"","thoughtSignature":"c2lnLTI="}]},"finishReason":"STOP"}]),
        json!([{"index":0,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]),
    ] {
        let wire = json!({"candidates":candidates});
        acc.push(
            &decoder
                .decode_data(&wire.to_string(), None)
                .unwrap()
                .unwrap(),
        );
    }
    let response = acc.finish();
    assert_eq!(response.choices.len(), 3);
    assert_eq!(
        response.choices[1].message.content,
        Content::Text("plain".into())
    );
    assert!(response.choices[1].message.extra.is_empty());
    for (index, text, parts) in [
        (
            0,
            "cd",
            json!([{"text":"cd"},{"thoughtSignature":"c2lnLTE="}]),
        ),
        (
            2,
            "ab",
            json!([{"text":"a"},{"text":"b"},{"text":"","thoughtSignature":"c2lnLTI="}]),
        ),
    ] {
        let msg = &response.choices[index].message;
        assert_eq!(msg.content, Content::Text(text.into()));
        assert_eq!(msg.extra["google_parts"], parts);
        let req: ChatRequest = serde_json::from_value(
            json!({"model":"fixture","messages":[msg,{"role":"user","content":"more"}]}),
        )
        .unwrap();
        let native = Google::into_provider_request(&req).unwrap();
        assert_eq!(
            serde_json::to_value(native).unwrap()["contents"][0]["parts"],
            parts
        );
    }
}

#[test]
fn stale_or_malformed_signed_history_cannot_override_canonical_edits() {
    let wire = json!({"candidates":[{"content":{"role":"model","parts":[
        {"text":"before"},{"functionCall":{"name":"lookup","args":{"n":1}},"thoughtSignature":"PRIVATE_SIGNATURE"}
    ]},"finishReason":"STOP"}]});
    let response = Google::from_provider_response(serde_json::from_value(wire).unwrap()).unwrap();
    for edit in 0..10 {
        let mut msg = response.choices[0].message.clone();
        match edit {
            0 => msg.content = Content::Text("after".into()),
            1 => msg.tool_calls[0].function.name = "different".into(),
            2 => msg.tool_calls[0].function.arguments = "{}".into(),
            3 => msg.tool_calls[0].id = "other".into(),
            4 => msg.tool_calls.clear(),
            5 => msg.role = llmserde_providers::types::Role::User,
            6 => msg.extra["google_parts"][1]["thoughtSignature"] = json!(false),
            7 => msg.extra["google_parts"][1]["functionCall"]["willContinue"] = json!(true),
            8 => msg.extra["google_parts"][1]["thought"] = json!(true),
            _ => {
                msg.extra.remove("google_parts");
            }
        }
        let req = ChatRequest {
            messages: vec![msg],
            ..Default::default()
        };
        let error = Google::into_provider_request(&req).unwrap_err();
        assert!(!error.to_string().contains("PRIVATE_SIGNATURE"));
        assert!(Google::into_provider_request_owned(req).is_err());
    }
}

#[test]
fn signed_partial_calls_unsupported_siblings_and_empty_signatures_are_rejected() {
    use llmserde_providers::providers::google::GoogleResponse;
    for part in [
        json!({"text":"x","thoughtSignature":"sig","thought":true}),
        json!({"text":"x","thoughtSignature":"sig","speechMetadata":{}}),
        json!({"text":"x","thoughtSignature":""}),
        json!({"text":"x","thoughtSignature":null}),
        json!({"functionCall":{"name":"f","args":{},"partialArgs":[]},"thoughtSignature":"sig"}),
        json!({"functionCall":{"name":"f","args":{},"willContinue":false},"thoughtSignature":"sig"}),
        json!({"functionCall":{"name":"f","args":[]},"thoughtSignature":"sig"}),
        json!({"functionCall":{"name":"f","args":{},"id":2},"thoughtSignature":"sig"}),
        json!({"functionCall":{"name":"f","args":{}},"text":"x","thoughtSignature":"sig"}),
    ] {
        let wire = json!({"candidates":[{"content":{"role":"model","parts":[part]}}]});
        if let Ok(native) = serde_json::from_value::<GoogleResponse>(wire.clone()) {
            assert!(Google::from_provider_response(native).is_err(), "{wire}");
        }
        assert!(
            GenericStreamDecoder::<Google>::new()
                .decode_data(&wire.to_string(), None)
                .is_err(),
            "{wire}"
        );
    }
}

#[test]
fn signed_tool_results_require_matching_calls_and_encode_objects() {
    let wire = json!({"candidates":[{"content":{"role":"model","parts":[
        {"functionCall":{"name":"lookup","args":{}},"thoughtSignature":"c2ln"}
    ]},"finishReason":"STOP"}]});
    let response = Google::from_provider_response(serde_json::from_value(wire).unwrap()).unwrap();
    let msg = &response.choices[0].message;
    let mut req: ChatRequest = serde_json::from_value(json!({"model":"fixture","messages":[
        msg, {"role":"user","content":"new prompt"}
    ]}))
    .unwrap();
    assert!(Google::into_provider_request(&req).is_err());
    for (result, output) in [
        ("raw text", json!("raw text")),
        ("[1,2]", json!([1, 2])),
        ("false", json!(false)),
    ] {
        req.messages[1] = serde_json::from_value(json!({
            "role":"tool","name":"lookup","tool_call_id":msg.tool_calls[0].id,"content":result
        }))
        .unwrap();
        let native = Google::into_provider_request(&req).unwrap();
        assert_eq!(
            serde_json::to_value(native).unwrap()["contents"][1]["parts"][0],
            json!({"functionResponse":{"name":"lookup","response":{"output":output}}})
        );
    }
}

#[test]
fn signed_stream_snapshots_need_a_stop_for_each_candidate() {
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let mut acc = StreamAccumulator::new();
    let event = json!({"candidates":[
        {"index":3,"content":{"role":"model","parts":[{"functionCall":{"name":"lookup","args":{}},"thoughtSignature":"c2ln"}]}},
        {"index":1,"content":{"role":"model","parts":[{"functionCall":{"name":"lookup","args":{}},"thoughtSignature":"c2lnMg=="}]},"finishReason":"STOP"}
    ]});
    acc.push(
        &decoder
            .decode_data(&event.to_string(), None)
            .unwrap()
            .unwrap(),
    );
    let partial = acc.snapshot();
    assert_ne!(
        partial.choices[0].message.tool_calls[0].id,
        partial.choices[1].message.tool_calls[0].id
    );
    for choice in &partial.choices {
        let req = ChatRequest {
            messages: vec![choice.message.clone()],
            ..Default::default()
        };
        assert_eq!(
            Google::into_provider_request(&req).is_ok(),
            choice.index == 1
        );
    }
    let final_event = json!({"candidates":[{"index":3,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]});
    acc.push(
        &decoder
            .decode_data(&final_event.to_string(), None)
            .unwrap()
            .unwrap(),
    );
    for choice in acc.finish().choices {
        let req = ChatRequest {
            messages: vec![choice.message],
            ..Default::default()
        };
        let wire = serde_json::to_value(Google::into_provider_request(&req).unwrap()).unwrap();
        assert_eq!(
            wire["contents"][0]["parts"],
            event["candidates"][usize::from(choice.index == 1)]["content"]["parts"]
        );
    }
}

#[test]
fn ambiguous_native_indices_and_ids_never_merge_signed_proposals() {
    for candidates in [
        json!([
            {"index":1,"content":{"role":"model","parts":[{"text":"a","thoughtSignature":"sig"}]}},
            {"index":1,"content":{"role":"model","parts":[{"text":"b"}]}}
        ]),
        json!([{"index":-1,"content":{"role":"model","parts":[{"text":"a","thoughtSignature":"sig"}]}}]),
        json!([{"content":{"role":"user","parts":[{"text":"a","thoughtSignature":"sig"}]}}]),
        json!([{"content":{"role":"model","parts":[
            {"functionCall":{"id":"duplicate","name":"lookup","args":{}},"thoughtSignature":"sig"},
            {"functionCall":{"id":"duplicate","name":"other","args":{}}}
        ]}}]),
    ] {
        let wire = json!({"candidates":candidates});
        let native = serde_json::from_value(wire.clone()).unwrap();
        assert!(Google::from_provider_response(native).is_err());
        assert!(GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .is_err());
    }
}

#[test]
fn signed_full_history_without_successful_completion_cannot_be_replayed() {
    for reason in [json!(null), json!("MAX_TOKENS"), json!("SAFETY")] {
        let wire = json!({"candidates":[{"content":{"role":"model","parts":[
            {"text":"partial","thoughtSignature":"c2ln"}
        ]},"finishReason":reason}]});
        let reply = Google::from_provider_response(serde_json::from_value(wire).unwrap()).unwrap();
        let request = ChatRequest {
            messages: vec![reply.choices[0].message.clone()],
            ..Default::default()
        };
        assert!(Google::into_provider_request(&request).is_err());
    }
}
