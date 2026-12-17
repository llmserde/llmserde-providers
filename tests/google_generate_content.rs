//! Synthetic Gemini v1beta REST fixtures for both GenerateContent paths.
//! https://aistudio.google.com/docs/structured-output?generate-content=true#rest
//! https://ai.google.dev/api/generate-content
//! https://docs.cloud.google.com/gemini/platform/models/capabilities/configure-safety-filters
#![cfg(feature = "google")]

use llmserde_providers::{
    convert::{ConvertError, FromProviderResponse, IntoProviderRequest},
    providers::google::{Google, GoogleGenerationConfig, GoogleResponse},
    stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder},
    types::{ChatRequest, FinishReason, ResponseFormat},
};
use serde_json::{from_value, json, to_string, to_value, Value};

#[test]
fn rest_json_mode_and_schema_use_text_response_format_and_preserve_sampling() {
    let schema =
        json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]});
    let mut request: ChatRequest = from_value(json!({
        "model":"fixture","messages":[{"role":"user","content":[
            {"type":"text","text":"extract"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},
            {"type":"input_audio","input_audio":{"data":"Yg==","format":"wav"}}
        ]}],
        "temperature":0.5,"top_p":0.7,"max_tokens":20,"stop":["END"],
        "response_format":{"type":"json_schema","json_schema":{"name":"recipe","schema":schema}}
    }))
    .unwrap();
    for mode in ["schema", "json", "text"] {
        let mut expected = json!({
            "temperature":0.5,"topP":0.7,"maxOutputTokens":20,"stopSequences":["END"]
        });
        if mode != "text" {
            expected["responseFormat"] = json!({"text":{"mimeType":"APPLICATION_JSON"}});
        }
        match mode {
            "schema" => expected["responseFormat"]["text"]["schema"] = schema.clone(),
            "json" => request.response_format = Some(ResponseFormat::JsonObject),
            _ => request.response_format = Some(ResponseFormat::Text),
        }
        for native in [
            Google::into_provider_request(&request).unwrap(),
            Google::into_provider_request_owned(request.clone()).unwrap(),
        ] {
            let wire = to_value(&native).unwrap();
            assert_eq!(wire["generationConfig"], expected);
            assert_eq!(
                wire["contents"][0]["parts"],
                json!([
                    {"text":"extract"},
                    {"inlineData":{"mimeType":"image/png","data":"YQ=="}},
                    {"inlineData":{"mimeType":"audio/wav","data":"Yg=="}}
                ])
            );
            assert_eq!(
                serde_json::from_str::<Value>(&to_string(&native).unwrap()).unwrap(),
                wire
            );
            assert_eq!(native, from_value(wire).unwrap());
        }
    }
}

#[test]
fn native_config_reads_legacy_json_and_keeps_non_json_mime_types() {
    let expected = json!({"responseFormat":{"text":{"mimeType":"APPLICATION_JSON","schema":{"type":"string"}}}});
    for field in [
        "responseSchema",
        "responseJsonSchema",
        "_responseJsonSchema",
    ] {
        let config: GoogleGenerationConfig = from_value(json!({
            "responseMimeType":"application/json",field:{"type":"string"}
        }))
        .unwrap();
        assert_eq!(to_value(config).unwrap(), expected);
    }
    for wire in [
        json!({"responseMimeType":"text/x.enum","responseSchema":{"type":"STRING","enum":["yes","no"]}}),
        json!({"responseMimeType":"text/plain"}),
        json!({"responseMimeType":"image/png"}),
    ] {
        let config: GoogleGenerationConfig = from_value(wire.clone()).unwrap();
        assert_eq!(to_value(config).unwrap(), wire);
    }
}

#[test]
fn competing_or_unsupported_native_controls_cannot_disappear() {
    for old in ["responseSchema", "responseJsonSchema", "responseMimeType"] {
        let value = if old == "responseMimeType" {
            json!("application/json")
        } else {
            json!({})
        };
        assert!(from_value::<GoogleGenerationConfig>(json!({
            old:value, "responseFormat":{"text":{"mimeType":"APPLICATION_JSON"}}
        }))
        .is_err());
    }
    for bad in [
        json!({"responseSchema":{},"responseJsonSchema":{}}),
        json!({"response_schema":{},"responseFormat":{"text":{"mimeType":"APPLICATION_JSON"}}}),
        json!({"responseFormat":{"text":{"mimeType":"TEXT_PLAIN","schema":{}}}}),
        json!({"responseFormat":{"text":{"mimeType":"unknown"}}}),
        json!({"responseFormat":{"text":{"mimeType":"APPLICATION_JSON"},"audio":{}}}),
    ] {
        assert!(
            from_value::<GoogleGenerationConfig>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    for key in [
        "generationConfig",
        "generation_config",
        "responseFormat",
        "toolConfig",
        "thinkingConfig",
        "safetySettings",
        "safety_settings",
    ] {
        let mut request = ChatRequest {
            response_format: Some(ResponseFormat::JsonObject),
            ..Default::default()
        };
        request.extra.insert(key.into(), json!({}));
        assert!(Google::into_provider_request(&request).is_err(), "{key}");
        assert!(
            Google::into_provider_request_owned(request).is_err(),
            "{key}"
        );
    }
}

#[test]
fn prompt_blocks_and_provider_errors_fail_both_paths_without_echoing_payloads() {
    for wire in [
        json!({"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"private"},"usageMetadata":{"promptTokenCount":2}}),
        json!({"promptFeedback":{"blockReason":"private"}}),
        json!({"error":{"code":500,"message":"private"}}),
    ] {
        let err = Google::from_provider_response(from_value(wire.clone()).unwrap()).unwrap_err();
        assert!(matches!(err, ConvertError::ProviderError { .. }));
        assert!(!err.to_string().contains("private"));
        let mut decoder = GenericStreamDecoder::<Google>::new();
        let err = decoder.decode_data(&wire.to_string(), None).unwrap_err();
        assert!(!err.to_string().contains("private"));
        assert!(decoder.decode_data("{}", None).is_err());
    }
}

#[test]
fn filtered_candidates_without_content_preserve_reason_and_safety_ratings() {
    let ratings = json!([{"category":"HARM_CATEGORY_HARASSMENT","blocked":true}]);
    for reason in [
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "RECITATION",
        "IMAGE_RECITATION",
        "MODEL_ARMOR",
        "ESCALATION",
    ] {
        let wire =
            json!({"candidates":[{"index":2,"finishReason":reason,"safetyRatings":ratings}]});
        let native: GoogleResponse = from_value(wire.clone()).unwrap();
        assert_eq!(to_value(&native).unwrap()["candidates"], wire["candidates"]);
        let full = Google::from_provider_response(native).unwrap();
        let chunk = GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .unwrap()
            .unwrap();
        assert_eq!(full.choices[0].index, 2);
        assert_eq!(
            full.choices[0].finish_reason,
            Some(FinishReason::ContentFilter)
        );
        assert_eq!(full.choices[0].extra["google_finish_reason"], reason);
        assert_eq!(full.choices[0].extra["safetyRatings"], ratings);
        assert_eq!(
            chunk.choices[0].finish_reason,
            full.choices[0].finish_reason
        );
        assert_eq!(chunk.choices[0].extra, full.choices[0].extra);
        assert_eq!(chunk.choices[0].delta.content, None);
    }
    for candidate in [json!({}), json!({"finishReason":"STOP"})] {
        let wire = json!({"candidates":[candidate]});
        if let Ok(native) = from_value::<GoogleResponse>(wire.clone()) {
            assert!(Google::from_provider_response(native).is_err());
        }
        assert!(GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .is_err());
    }
}

#[test]
fn failed_or_incomplete_candidates_do_not_turn_into_natural_stops() {
    for reason in [
        "MISSING_THOUGHT_SIGNATURE",
        "MALFORMED_FUNCTION_CALL",
        "CONTINUATION",
        "future",
    ] {
        let wire = json!({"candidates":[{"finishReason":reason}]});
        let full = Google::from_provider_response(from_value(wire.clone()).unwrap()).unwrap();
        let chunk = GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            full.choices[0].finish_reason,
            Some(FinishReason::Other(reason.to_owned()))
        );
        assert_eq!(
            chunk.choices[0].finish_reason,
            full.choices[0].finish_reason
        );
        assert!(chunk.choices[0].delta.tool_calls.is_empty());
    }
}

#[test]
fn token_fallback_counts_thoughts_and_tool_prompts_without_double_counting_cache() {
    for (thoughts, reported, expected) in
        [(4, None, 14), (4, Some(20), 20), (u32::MAX, None, u32::MAX)]
    {
        let wire = json!({"usageMetadata":{
            "promptTokenCount":5,"cachedContentTokenCount":2,"candidatesTokenCount":3,
            "thoughtsTokenCount":thoughts,"toolUsePromptTokenCount":2,"totalTokenCount":reported
        }});
        let full = Google::from_provider_response(from_value(wire.clone()).unwrap()).unwrap();
        let chunk = GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .unwrap()
            .unwrap();
        assert_eq!(full.usage, chunk.usage);
        let usage = full.usage.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (5, 3, expected)
        );
    }
}

#[test]
fn usage_only_stream_event_preserves_final_accounting_and_optional_response_id() {
    let mut decoder = GenericStreamDecoder::<Google>::new();
    let mut acc = StreamAccumulator::new();
    let payload = json!({"responseId":"gemini-42","promptFeedback":{"safetyRatings":[]},
        "candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]});
    let full = Google::from_provider_response(from_value(payload.clone()).unwrap()).unwrap();
    assert_eq!(full.id.as_deref(), Some("gemini-42"));
    let chunk = decoder
        .decode_data(&payload.to_string(), None)
        .unwrap()
        .unwrap();
    assert_eq!(chunk.id, full.id);
    acc.push(&chunk);
    let usage = json!({"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":4,"totalTokenCount":11}});
    let tail = decoder
        .decode_data(&usage.to_string(), None)
        .unwrap()
        .unwrap();
    assert!(tail.choices.is_empty());
    acc.push(&tail);
    let result = acc.finish();
    assert_eq!(result.usage.unwrap().total_tokens, 11);
    assert_eq!(result.id, full.id);
    assert_eq!(result.choices.len(), 1);
}

#[test]
fn omitted_function_arguments_become_empty_objects_without_modifying_signed_history() {
    let parts = json!([{"functionCall":{"id":"g1","name":"clock"},"thoughtSignature":"c2ln"}]);
    let wire =
        json!({"candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}]});
    let full = Google::from_provider_response(from_value(wire.clone()).unwrap()).unwrap();
    let mut acc = StreamAccumulator::new();
    acc.push(
        &GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .unwrap()
            .unwrap(),
    );
    for response in [full, acc.finish()] {
        let message = &response.choices[0].message;
        assert_eq!(message.tool_calls[0].function.arguments, "{}");
        assert_eq!(message.extra["google_parts"], parts);
        let request: ChatRequest = from_value(json!({"model":"fixture","messages":[
            message,{"role":"tool","name":"clock","tool_call_id":"g1","content":"{}"}
        ]}))
        .unwrap();
        let replay = to_value(Google::into_provider_request(&request).unwrap()).unwrap();
        assert_eq!(replay["contents"][0]["parts"], parts);
        assert_eq!(
            replay["contents"][1]["parts"][0]["functionResponse"]["id"],
            "g1"
        );
    }
}

#[test]
fn malformed_function_arguments_cannot_reach_tools() {
    for args in [json!(null), json!([]), json!(false), json!("text")] {
        let wire = json!({"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"f","args":args}}]}}]});
        if let Ok(native) = from_value::<GoogleResponse>(wire.clone()) {
            assert!(Google::from_provider_response(native).is_err());
        }
        assert!(GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .is_err());
        let request: ChatRequest = from_value(json!({"model":"fixture","messages":[
            {"role":"assistant","content":"","tool_calls":[
                {"id":"g1","type":"function","function":{"name":"f","arguments":args.to_string()}}
            ]}
        ]}))
        .unwrap();
        assert!(Google::into_provider_request(&request).is_err());
        assert!(Google::into_provider_request_owned(request).is_err());
    }
}
