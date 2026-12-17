//! Contract-derived synthetic metadata, not a live Mistral capture.
//! Field locations and nullable content-list shape: official client-python
//! 6229ed96cb5bfcfc9068a11dee5ff357697a8ad9, docs/models/
//! chatcompletionchoice.md and chatcompletionresponsechoicelogprobs.md.
#![cfg(feature = "mistral")]

use llmserde_providers::{providers::mistral::Mistral, FromProviderResponse};
use serde_json::{json, Value};

#[test]
fn prompt_usage_details_survive_as_opaque_metadata() {
    use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};
    // client-python 6e9e31a, UsageInfo and PromptTokensDetails.
    for details in [
        None,
        Some(Value::Null),
        Some(json!({"cached_tokens":1,"audio_tokens":2})),
    ] {
        let mut usage = json!({"prompt_tokens":3,"completion_tokens":1,"total_tokens":4});
        if let Some(value) = &details {
            usage["prompt_tokens_details"] = value.clone();
        }
        let wire = json!({"id":"synthetic","model":"synthetic","choices":[{
            "index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"
        }],"usage":usage});
        let native: <Mistral as FromProviderResponse>::Native =
            serde_json::from_value(wire).unwrap();
        assert_eq!(
            serde_json::to_value(&native).unwrap()["usage"].get("prompt_tokens_details"),
            details.as_ref()
        );
        let canonical = Mistral::from_provider_response(native).unwrap();
        assert_eq!(
            canonical.usage.unwrap().extra.get("prompt_tokens_details"),
            details.as_ref()
        );
        let event = json!({"id":"synthetic","model":"synthetic","choices":[],"usage":usage});
        let mut decoder = GenericStreamDecoder::<Mistral>::new();
        let mut accumulator = StreamAccumulator::new();
        accumulator.push(
            &decoder
                .decode_data(&event.to_string(), None)
                .unwrap()
                .unwrap(),
        );
        assert_eq!(
            accumulator
                .finish()
                .usage
                .unwrap()
                .extra
                .get("prompt_tokens_details"),
            details.as_ref()
        );
    }
}

#[test]
fn choice_probability_metadata_survives_native_and_canonical_conversion() {
    for metadata in [Value::Null, json!({"content": []})] {
        let wire = json!({
            "id":"synthetic-mistral-metadata", "model":"synthetic", "choices":[{
                "index":0, "message":{"role":"assistant","content":"ok"},
                "finish_reason":"stop", "logprobs":metadata,
                "prompt_logprobs":metadata
            }], "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
        });
        let native: <Mistral as FromProviderResponse>::Native =
            serde_json::from_value(wire).unwrap();
        let roundtrip = serde_json::to_value(&native).unwrap();
        let response = Mistral::from_provider_response(native).unwrap();
        let canonical = serde_json::to_value(&response).unwrap();
        for key in ["logprobs", "prompt_logprobs"] {
            assert_eq!(roundtrip["choices"][0].get(key), Some(&metadata));
            assert_eq!(response.choices[0].extra.get(key), Some(&metadata));
            assert_eq!(canonical["choices"][0].get(key), Some(&metadata));
        }
    }
}
