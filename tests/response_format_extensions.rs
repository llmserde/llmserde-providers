//! A schema on Cohere's compatible Chat endpoint lives beside `type: json_object`.
//! Dropping that sibling would silently turn constrained output into plain JSON mode.
use llmserde_providers::types::{ChatRequest, ResponseFormat};
use serde_json::{from_value, json, to_value, Value};

fn cohere_request() -> Value {
    json!({
        "model": "fixture",
        "messages": [{"role": "user", "content": "Return the answer as JSON."}],
        "response_format": {
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"]
            }
        }
    })
}

#[test]
fn extended_json_object_retains_the_whole_format() {
    let wire = cohere_request();
    let request: ChatRequest = serde_json::from_str(&wire.to_string()).unwrap();
    assert_eq!(
        request.response_format.as_ref(),
        Some(&ResponseFormat::Other(wire["response_format"].clone()))
    );
    assert_eq!(to_value(request).unwrap(), wire);

    for raw in [
        json!({"type": "json_object", "schema": null}),
        json!({"type": "json_object", "strict": false, "vendor": [1, 2]}),
        json!({"type": "future", "value": {"nested": true}}),
    ] {
        let format: ResponseFormat = from_value(raw.clone()).unwrap();
        assert_eq!(format, ResponseFormat::Other(raw.clone()));
        assert_eq!(to_value(format).unwrap(), raw);
    }
}

#[test]
fn plain_and_openai_formats_keep_their_typed_variants() {
    let plain = json!({"type": "json_object"});
    let format: ResponseFormat = from_value(plain.clone()).unwrap();
    assert_eq!(format, ResponseFormat::JsonObject);
    assert_eq!(to_value(format).unwrap(), plain);

    let schema = json!({"type": "json_schema", "json_schema": {
        "name": "answer", "schema": {"type": "object"}, "strict": true
    }});
    let format: ResponseFormat = from_value(schema.clone()).unwrap();
    assert!(matches!(format, ResponseFormat::JsonSchema { .. }));
    assert_eq!(to_value(format).unwrap(), schema);
}

#[cfg(feature = "openai")]
#[test]
fn openai_chat_preserves_the_schema_in_both_directions() {
    use llmserde_providers::{
        convert::IntoProviderRequest,
        providers::openai::{OpenAi, OpenAiChatRequest},
    };

    let wire = cohere_request();
    let native: OpenAiChatRequest = from_value(wire.clone()).unwrap();
    let canonical: ChatRequest = native.into();
    assert_eq!(to_value(&canonical).unwrap(), wire);
    for converted in [
        OpenAi::into_provider_request(&canonical).unwrap(),
        OpenAi::into_provider_request_owned(canonical).unwrap(),
    ] {
        assert_eq!(to_value(converted).unwrap(), wire);
    }
}

#[cfg(feature = "openai")]
#[test]
fn llama_cpp_emits_extended_formats_once_without_reducing_them() {
    use llmserde_providers::{convert::IntoProviderRequest, providers::llama_cpp::LlamaCpp};

    let mut wire = cohere_request();
    for format in [
        wire["response_format"].clone(),
        json!({"type": "json_object", "schema": {"type": "object"}, "vendor": true}),
        json!({"type": "future", "config": [1, 2]}),
    ] {
        wire["response_format"] = format;
        let request: ChatRequest = from_value(wire.clone()).unwrap();
        for native in [
            LlamaCpp::into_provider_request(&request).unwrap(),
            LlamaCpp::into_provider_request_owned(request).unwrap(),
        ] {
            let body = serde_json::to_string(&native).unwrap();
            assert_eq!(body.matches(r#""response_format":"#).count(), 1);
            assert_eq!(serde_json::from_str::<Value>(&body).unwrap(), wire);
        }
    }
}

#[cfg(feature = "google")]
#[test]
fn google_rejects_an_extended_format_instead_of_omitting_it() {
    use llmserde_providers::{
        convert::{ConvertError, IntoProviderRequest},
        providers::google::Google,
    };

    let request: ChatRequest = from_value(cohere_request()).unwrap();
    for result in [
        Google::into_provider_request(&request),
        Google::into_provider_request_owned(request),
    ] {
        assert!(matches!(
            result,
            Err(ConvertError::UnsupportedFeature { .. })
        ));
    }
}

#[cfg(feature = "ollama")]
#[test]
fn ollama_compatible_preserves_extensions_and_native_rejects_them() {
    use llmserde_providers::{
        convert::{ConvertError, IntoProviderRequest},
        providers::ollama::{OllamaChat, OllamaOpenAi},
    };

    let wire = cohere_request();
    let request: ChatRequest = from_value(wire.clone()).unwrap();
    let compatible = OllamaOpenAi::into_provider_request(&request).unwrap();
    assert_eq!(to_value(compatible).unwrap(), wire);
    assert!(matches!(
        OllamaChat::into_provider_request_owned(request),
        Err(ConvertError::UnsupportedFeature { .. })
    ));
}
