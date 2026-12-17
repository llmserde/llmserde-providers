//! Synthetic checks against SDK declarations reviewed for the December launch.
//! These tests neither contact vendors nor assert deployment support.
#[cfg(feature = "anthropic")]
#[test]
fn anthropic_tool_result_status_survives_native_request_round_trip() {
    use llmserde_providers::providers::anthropic::{AnthropicContentBlock, AnthropicRequest};
    use serde_json::{from_value, json, to_value};

    for status in ["running", "completed", "failed"] {
        for content in [
            None,
            Some(json!("ok")),
            Some(json!([{"type":"text","text":"ok"}])),
        ] {
            let mut result = json!({"type":"tool_result","tool_use_id":"toolu_1","status":status});
            if let Some(content) = content {
                result["content"] = content;
            }
            let request = json!({"model":"fixture","max_tokens":64,
                "messages":[{"role":"user","content":[result]}]});
            let native: AnthropicRequest = from_value(request.clone()).unwrap();
            assert_eq!(to_value(native).unwrap(), request);
        }
    }
    let extended = json!({"type":"tool_result","tool_use_id":"toolu_1","content":"ok",
        "toolset_name":"example","cache_control":{"type":"ephemeral"}});
    let parsed: AnthropicContentBlock = from_value(extended.clone()).unwrap();
    assert!(matches!(parsed, AnthropicContentBlock::Unknown(_)));
    assert_eq!(to_value(parsed).unwrap(), extended);
    let old =
        json!({"type":"tool_result","tool_use_id":"toolu_1","is_error":true,"content":"failed"});
    let parsed: AnthropicContentBlock = from_value(old.clone()).unwrap();
    assert!(matches!(
        parsed,
        AnthropicContentBlock::ToolResult {
            is_error: Some(true),
            ..
        }
    ));
    assert_eq!(to_value(parsed).unwrap(), old);
}

#[cfg(feature = "google")]
#[test]
fn google_service_tier_is_native_usage_metadata_only() {
    use llmserde_providers::{
        convert::FromProviderResponse,
        providers::google::{Google, GoogleResponse},
        stream::{GenericStreamDecoder, StreamDecoder},
    };
    use serde_json::{from_value, json, to_value};
    let wire = json!({"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],
        "usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3,"totalTokenCount":5,"serviceTier":"priority"}});
    let native: GoogleResponse = from_value(wire.clone()).unwrap();
    assert_eq!(
        native.usage_metadata.as_ref().unwrap().extra["serviceTier"],
        "priority"
    );
    assert_eq!(
        to_value(&native).unwrap()["usageMetadata"],
        wire["usageMetadata"]
    );
    let full = Google::from_provider_response(native).unwrap();
    let chunk = GenericStreamDecoder::<Google>::new()
        .decode_data(&wire.to_string(), None)
        .unwrap()
        .unwrap();
    for usage in [full.usage.unwrap(), chunk.usage.unwrap()] {
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (2, 3, 5)
        );
        assert!(to_value(usage).unwrap().get("serviceTier").is_none());
    }
}

#[cfg(feature = "mistral")]
#[test]
fn mistral_watermarking_preserves_false_true_and_omission() {
    use llmserde_providers::{
        convert::IntoProviderRequest, providers::mistral::Mistral, types::ChatRequest,
    };
    use serde_json::{json, to_value};
    for tier in ["standard_only", "auto", "fast", "priority"] {
        for stream in [false, true] {
            for flag in [None, Some(false), Some(true)] {
                let mut request = ChatRequest {
                    model: "fixture".into(),
                    stream: Some(stream),
                    ..Default::default()
                };
                request.extra.insert("service_tier".into(), json!(tier));
                if let Some(value) = flag {
                    request.extra.insert("watermarking".into(), json!(value));
                }
                for native in [
                    Mistral::into_provider_request(&request).unwrap(),
                    Mistral::into_provider_request_owned(request).unwrap(),
                ] {
                    let wire = to_value(native).unwrap();
                    assert_eq!(
                        wire.get("watermarking"),
                        flag.map(|value| json!(value)).as_ref()
                    );
                    assert_eq!(wire["stream"], stream);
                    assert_eq!(wire["service_tier"], tier);
                }
            }
        }
    }
}

#[cfg(feature = "openai")]
#[test]
fn llama_cpp_penalty_spellings_pass_through_individually() {
    use llmserde_providers::{
        convert::IntoProviderRequest, providers::llama_cpp::LlamaCpp, types::ChatRequest,
    };
    use serde_json::{json, to_value};
    for (field, other) in [
        ("repeat_penalty", "repetition_penalty"),
        ("repetition_penalty", "repeat_penalty"),
    ] {
        let mut request = ChatRequest {
            model: "fixture".into(),
            ..Default::default()
        };
        request.extra.insert(field.into(), json!(1.125));
        for native in [
            LlamaCpp::into_provider_request(&request).unwrap(),
            LlamaCpp::into_provider_request_owned(request).unwrap(),
        ] {
            let wire = to_value(native).unwrap();
            assert_eq!(wire[field], 1.125);
            assert!(wire.get(other).is_none());
        }
    }
}

#[cfg(feature = "openai-responses")]
#[test]
fn new_responses_discriminators_round_trip_without_becoming_function_calls() {
    use llmserde_providers::responses::{OutputItem, Response, ResponseStreamEvent};
    use serde_json::{from_value, json, to_value};

    let items = json!([
     {"type":"reasoning_deadline","id":"d","deadline":"2026-12-12T00:00:00Z","reason":"activated"},
     {"type":"current_time_reminder","id":"r","current_time":"2026-12-11T00:00:00Z"},
     {"type":"clock_call","id":"c","call_id":"c1"},
     {"type":"clock_call_output","id":"co","call_id":"c1","output":"2026-12-11T00:00:00Z"},
     {"type":"video_read_call","id":"v","call_id":"v1","execution":"client","status":"completed"},
     {"type":"video_read_call_output","id":"vo","call_id":"v1","execution":"client","status":"completed"},
     {"type":"video_metadata_call","id":"m","call_id":"m1","execution":"client","status":"completed"},
     {"type":"video_metadata_call_output","id":"mo","call_id":"m1","execution":"client","status":"completed"}
    ]);
    for (n, raw) in items.as_array().unwrap().iter().enumerate() {
        let item: OutputItem = from_value(raw.clone()).unwrap();
        assert!(matches!(item, OutputItem::Unknown(_)));
        assert_eq!(to_value(item).unwrap(), *raw);
        let event = json!({"type":"response.output_item.done","item":raw,"sequence_number":n,"output_index":n});
        let parsed: ResponseStreamEvent = from_value(event.clone()).unwrap();
        assert_eq!(to_value(parsed).unwrap(), event);
    }
    let raw = json!({"id":"resp_x","model":"fixture","error":null,"incomplete_details":null,"status":"completed","output":items});
    let resp: Response = from_value(raw.clone()).unwrap();
    assert!(resp.function_calls().is_empty());
    assert_eq!(to_value(resp).unwrap(), raw);
}

#[cfg(feature = "google")]
#[test]
fn explicit_google_cache_and_logging_settings_are_never_silently_discarded() {
    use llmserde_providers::{
        convert::{ConvertError, IntoProviderRequest},
        providers::google::Google,
        types::ChatRequest,
    };
    for (key, value) in [
        ("cacheControl", serde_json::json!({"mode":"OFF"})),
        ("cache_control", serde_json::json!({"mode":"OFF"})),
        ("store", serde_json::json!(false)),
        ("store", serde_json::json!(true)),
    ] {
        let mut req = ChatRequest::default();
        req.extra.insert(key.into(), value);
        for result in [
            Google::into_provider_request(&req),
            Google::into_provider_request_owned(req),
        ] {
            assert!(matches!(
                result,
                Err(ConvertError::UnsupportedFeature { .. })
            ));
        }
    }
}

#[cfg(feature = "google")]
#[test]
fn signed_media_and_server_tool_part_are_outside_google_subset() {
    use llmserde_providers::{
        providers::google::{Google, GoogleResponse},
        stream::{GenericStreamDecoder, StreamDecoder},
    };
    use serde_json::{from_value, json};
    for part in [
        json!({"inlineData":{"mimeType":"image/png","data":"YQ=="},"thoughtSignature":"YWJj"}),
        json!({"toolCall":{"id":"call-1","toolName":"lookup","args":{}}}),
    ] {
        let wire = json!({"candidates":[{"content":{"role":"model","parts":[part]}}]});
        assert!(from_value::<GoogleResponse>(wire.clone()).is_err());
        assert!(GenericStreamDecoder::<Google>::new()
            .decode_data(&wire.to_string(), None)
            .is_err());
    }
}
