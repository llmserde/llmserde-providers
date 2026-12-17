//! Provider fields with no canonical equivalent must survive a round-trip.
//!
//! Before `ChatResponse`, `Choice` and `TokenUsage` carried `#[serde(flatten)]`
//! `extra` maps, decoding a real provider response silently discarded every
//! field the canonical types did not model — `system_fingerprint`,
//! `service_tier`, per-choice `logprobs`, and whatever a vendor ships next.

use llmserde_providers::convert::FromProviderResponse;
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::ChatResponse;
use serde_json::json;

fn openai_wire_response() -> serde_json::Value {
    json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1_770_000_000,
        "model": "gpt-4o",
        "system_fingerprint": "fp_abc",
        "service_tier": "default",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
            "logprobs": null
        }],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 0}
        }
    })
}

#[test]
fn unmodelled_response_fields_round_trip_verbatim() {
    let wire = openai_wire_response();
    let response: ChatResponse = serde_json::from_value(wire.clone()).expect("deserialize");

    for key in ["object", "created", "system_fingerprint", "service_tier"] {
        assert!(
            response.extra.contains_key(key),
            "`{key}` was dropped instead of preserved in `extra`"
        );
    }
    // Canonical fields must not be duplicated into `extra`.
    for key in ["id", "model", "choices", "usage"] {
        assert!(
            !response.extra.contains_key(key),
            "canonical field `{key}` leaked into `extra`"
        );
    }

    let back = serde_json::to_value(&response).expect("serialize");
    assert_eq!(back, wire, "round-trip is not JSON-value preserving");
}

#[test]
fn unmodelled_choice_fields_round_trip_verbatim() {
    let response: ChatResponse =
        serde_json::from_value(openai_wire_response()).expect("deserialize");

    assert_eq!(
        response.choices[0].extra.get("logprobs"),
        Some(&serde_json::Value::Null),
        "per-choice `logprobs` was dropped"
    );
}

#[test]
fn unmodelled_usage_fields_round_trip_verbatim() {
    let response: ChatResponse =
        serde_json::from_value(openai_wire_response()).expect("deserialize");
    let usage = response.usage.as_ref().expect("usage present");

    assert_eq!(
        usage.extra.get("prompt_tokens_details"),
        Some(&json!({"cached_tokens": 0})),
        "`prompt_tokens_details` was dropped"
    );
}

#[test]
fn conversion_through_the_native_type_is_also_lossless() {
    let wire = openai_wire_response();
    let native: <OpenAi as FromProviderResponse>::Native =
        serde_json::from_value(wire.clone()).expect("deserialize native");

    let canonical = OpenAi::from_provider_response(native).expect("convert");

    assert_eq!(
        serde_json::to_value(&canonical).expect("serialize"),
        wire,
        "the provider adapter lost fields the canonical type preserves"
    );
}

// --- provider-native and streaming surfaces ---------------------------------
//
// The canonical response was made lossless first; these cover the types the
// vendor canary reports drift against. Each fixture uses fields the canary
// found in the vendor's own published contract that this crate does not model.

#[test]
fn anthropic_usage_preserves_cache_accounting() {
    use llmserde_providers::providers::anthropic::Anthropic;

    // `cache_creation_input_tokens` and `cache_read_input_tokens` are how
    // Anthropic reports prompt-cache cost. Dropping them makes spend
    // unattributable.
    let wire = json!({
        "id": "msg_1",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "container": null,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 900,
            "service_tier": "standard"
        }
    });

    let native: <Anthropic as FromProviderResponse>::Native =
        serde_json::from_value(wire.clone()).expect("deserialize");

    let usage = native.usage.as_ref().expect("usage present");
    assert_eq!(
        usage.extra.get("cache_read_input_tokens"),
        Some(&json!(900))
    );
    assert_eq!(
        usage.extra.get("cache_creation_input_tokens"),
        Some(&json!(100))
    );
    assert_eq!(native.extra.get("stop_sequence"), Some(&json!(null)));

    assert_eq!(
        serde_json::to_value(&native).expect("serialize"),
        wire,
        "the Anthropic native response is not lossless"
    );
}

#[test]
fn google_candidate_preserves_grounding_and_thought_token_count() {
    use llmserde_providers::providers::google::Google;

    // `thoughtsTokenCount`, `groundingMetadata` and `safetyRatings` are all
    // response-side Gemini fields with no canonical equivalent.
    let wire = json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": "hi"}]},
            "finishReason": "STOP",
            "safetyRatings": [],
            "groundingMetadata": {"webSearchQueries": ["rust"]},
            "avgLogprobs": -0.5
        }],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 7
        },
        "responseId": "resp-1"
    });

    let native: <Google as FromProviderResponse>::Native =
        serde_json::from_value(wire.clone()).expect("deserialize");

    assert_eq!(native.extra.get("responseId"), Some(&json!("resp-1")));
    assert_eq!(
        native.candidates[0].extra.get("groundingMetadata"),
        Some(&json!({"webSearchQueries": ["rust"]}))
    );
    assert_eq!(
        native
            .usage_metadata
            .as_ref()
            .expect("usage")
            .extra
            .get("thoughtsTokenCount"),
        Some(&json!(7))
    );
}

#[test]
fn october_vendor_additions_remain_native_data_not_completion_guarantees() {
    use llmserde_providers::providers::{anthropic::Anthropic, google::Google};
    use llmserde_providers::types::FinishReason;

    // Field locations come from the official Python/Go SDKs reviewed 2026-10-03.
    // Values are synthetic; this is native JSON retention, not live verification.
    let anthropic = json!({
        "id": "msg-drift", "model": "synthetic",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "diagnostics": {"synthetic_extension": true}
    });
    let native: <Anthropic as FromProviderResponse>::Native =
        serde_json::from_value(anthropic.clone()).unwrap();
    assert_eq!(native.extra["diagnostics"], anthropic["diagnostics"]);
    assert_eq!(
        serde_json::to_value(native).unwrap()["diagnostics"],
        anthropic["diagnostics"]
    );

    let google = json!({"candidates": [{
        "content": {"role": "model", "parts": [{"text": "partial"}]},
        "finishReason": "CONTINUATION", "continuationToken": "c3ludGhldGlj"
    }]});
    let native: <Google as FromProviderResponse>::Native =
        serde_json::from_value(google.clone()).unwrap();
    assert_eq!(
        native.candidates[0].extra["continuationToken"],
        "c3ludGhldGlj"
    );
    // Check these additions, not unrelated absent-versus-null normalization.
    let serialized = serde_json::to_value(&native).unwrap();
    assert_eq!(
        serialized["candidates"][0]["continuationToken"],
        google["candidates"][0]["continuationToken"]
    );
    let canonical = Google::from_provider_response(native).unwrap();
    assert_eq!(
        canonical.choices[0].finish_reason,
        Some(FinishReason::Other("CONTINUATION".into()))
    );

    // GooglePart rejects speech metadata. Do not claim the
    // presence of extra maps on other native types makes this shape supported.
    let mut with_speech = google;
    with_speech["candidates"][0]["content"]["parts"][0]["speechMetadata"] =
        json!({"speaker": "narrator"});
    assert!(
        serde_json::from_value::<<Google as FromProviderResponse>::Native>(with_speech).is_err()
    );
}

#[cfg(feature = "anthropic")]
#[test]
fn anthropic_usage_speed_is_native_data_not_canonical_usage() {
    use llmserde_providers::convert::{FromProviderStreamEvent, IntoProviderRequest};
    use llmserde_providers::providers::anthropic::{Anthropic, AnthropicStreamEvent};
    use llmserde_providers::types::ChatRequest;

    // Location from anthropic-sdk-python f0e30dc (2026-10-14), reviewed
    // 2026-10-28: `Usage.speed: Optional[Literal["standard", "fast"]]` on the
    // Message (and so on `message_start`); `MessageDeltaUsage` has no `speed`.
    // Values are synthetic. Disposition: opaque native retention only.
    let wire = json!({
        "id": "msg_speed", "model": "synthetic",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 2, "speed": "fast"}
    });
    let native: <Anthropic as FromProviderResponse>::Native =
        serde_json::from_value(wire.clone()).expect("speed must not break decode");
    assert_eq!(native.usage.as_ref().unwrap().extra["speed"], "fast");
    assert_eq!(serde_json::to_value(&native).unwrap(), wire);

    // Canonical TokenUsage keeps counts only, as for `service_tier`; reading
    // `speed` requires the native response. Changing this is a reviewed decision.
    let canonical = Anthropic::from_provider_response(native).unwrap();
    let usage = canonical.usage.expect("usage");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (3, 2));
    assert!(!usage.extra.contains_key("speed"));

    let start: AnthropicStreamEvent =
        serde_json::from_value(json!({"type": "message_start", "message": wire})).unwrap();
    match &start {
        AnthropicStreamEvent::MessageStart { message } => {
            assert_eq!(message.usage.as_ref().unwrap().extra["speed"], "fast")
        }
        other => panic!("unexpected event {other:?}"),
    }
    let chunk = Anthropic::from_stream_event(start).unwrap().unwrap();
    assert!(!chunk.usage.unwrap().extra.contains_key("speed"));

    // The request-side `speed` parameter is forwarded verbatim through extras;
    // this crate does not validate its values or model availability.
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "synthetic", "max_tokens": 8, "speed": "fast",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let native_request = Anthropic::into_provider_request(&request).unwrap();
    assert_eq!(
        serde_json::to_value(native_request).unwrap()["speed"],
        "fast"
    );
}

#[test]
fn assistant_message_preserves_refusal_and_annotations() {
    // OpenAI's `refusal` says the model declined; `annotations` carries web
    // citations. Both live on the message, which had no `extra` map.
    let wire = json!({
        "id": "chatcmpl-2",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "refusal": "I can't help with that.",
                "annotations": []
            },
            "finish_reason": "stop"
        }],
        "usage": null
    });

    let response: ChatResponse = serde_json::from_value(wire.clone()).expect("deserialize");

    assert_eq!(
        response.choices[0].message.extra.get("refusal"),
        Some(&json!("I can't help with that.")),
        "`refusal` was dropped"
    );
    assert_eq!(
        serde_json::to_value(&response).expect("serialize"),
        wire,
        "assistant message round-trip is not lossless"
    );
}

#[test]
fn stream_chunks_preserve_unmodelled_fields() {
    use llmserde_providers::types::ChatStreamChunk;

    let wire = json!({
        "id": "chatcmpl-3",
        "model": "gpt-4o",
        "system_fingerprint": "fp_x",
        "choices": [{
            "index": 0,
            "delta": {"content": "hi", "refusal": null},
            "finish_reason": null,
            "logprobs": null
        }],
        "usage": null
    });

    let chunk: ChatStreamChunk = serde_json::from_value(wire.clone()).expect("deserialize");

    assert_eq!(chunk.extra.get("system_fingerprint"), Some(&json!("fp_x")));
    assert_eq!(chunk.choices[0].extra.get("logprobs"), Some(&json!(null)));
    assert_eq!(
        chunk.choices[0].delta.extra.get("refusal"),
        Some(&json!(null))
    );
    assert_eq!(
        serde_json::to_value(&chunk).expect("serialize"),
        wire,
        "streaming chunk round-trip is not lossless"
    );
}

// ---------------------------------------------------------------------------
// Unknown sum-type variants
// ---------------------------------------------------------------------------
//
// `extra` maps cover an unknown *field*. A vendor adding a whole new
// discriminator -- a content block type, a stream event type, a role -- lands
// on a catch-all variant instead, and `#[serde(other)]` catch-alls matched on
// the tag and then threw the object away. Re-encoding a block Anthropic had
// just sent produced `{"type":"unknown"}`.

/// Every received sum type must survive an unrecognised discriminator carrying
/// arbitrary nested data.
#[test]
fn unknown_discriminators_round_trip_verbatim() {
    use llmserde_providers::providers::anthropic::{
        AnthropicContentBlock, AnthropicDelta, AnthropicStreamEvent,
    };
    use llmserde_providers::types::ResponseFormat;

    fn round_trips<T>(label: &str, wire: serde_json::Value)
    where
        T: serde::de::DeserializeOwned + serde::Serialize,
    {
        let decoded: T = serde_json::from_value(wire.clone())
            .unwrap_or_else(|error| panic!("{label} failed to decode an unknown variant: {error}"));
        assert_eq!(
            serde_json::to_value(&decoded).expect("serialize"),
            wire,
            "{label} did not preserve an unknown variant"
        );
    }

    round_trips::<AnthropicContentBlock>(
        "content block",
        json!({
            "type": "quantum_thought",
            "payload": {"depth": [1, 2, 3], "nested": {"a": null}},
            "signature": "sig"
        }),
    );
    round_trips::<AnthropicStreamEvent>(
        "stream event",
        json!({"type": "message_annotation", "annotation": {"kind": "citation"}}),
    );
    round_trips::<AnthropicDelta>(
        "delta",
        json!({"type": "citation_delta", "citation": {"url": "https://example.invalid"}}),
    );
    round_trips::<ResponseFormat>(
        "response format",
        json!({"type": "grammar", "grammar": "root ::= \"a\""}),
    );
}

/// A role the crate has never seen must not fail the whole decode.
///
/// OpenAI added `developer` after `system`; the vocabulary grows. One
/// unrecognised string used to make a complete, otherwise-valid message
/// unreadable.
#[test]
fn an_unknown_role_decodes_and_round_trips() {
    use llmserde_providers::types::{Message, Role};

    let wire = json!({"role": "critic", "content": "not quite"});
    let message: Message = serde_json::from_value(wire.clone()).expect("unknown role decodes");

    assert_eq!(message.role, Role::Other("critic".to_owned()));
    assert_eq!(message.role.to_string(), "critic");
    assert_eq!(
        serde_json::to_value(&message).expect("serialize"),
        wire,
        "an unknown role must survive the round-trip"
    );
}
