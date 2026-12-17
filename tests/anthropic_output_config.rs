#![cfg(feature = "anthropic")]

use llmserde_providers::{
    convert::{ConvertError, IntoProviderRequest},
    providers::anthropic::{Anthropic, AnthropicRequest},
    types::ChatRequest,
};
use serde_json::{from_str, from_value, json, to_string, to_value, Value};

fn schema_request() -> ChatRequest {
    from_value(json!({
        "model":"fixture","max_tokens":64,
        "messages":[{"role":"user","content":"hello"}],
        "response_format":{"type":"json_schema","json_schema":{
            "name":"result","schema":{"type":"object","properties":{},"additionalProperties":false}
        }}
    }))
    .unwrap()
}

fn conversions(req: &ChatRequest) -> [Result<AnthropicRequest, ConvertError>; 2] {
    [
        Anthropic::into_provider_request(req),
        Anthropic::into_provider_request_owned(req.clone()),
    ]
}

fn check_config(req: &ChatRequest, expected: Value) {
    for native in conversions(req) {
        let native = native.unwrap();
        // Inspect the encoded bytes before parsing, since a JSON tree can hide duplicate keys.
        let wire = to_string(&native).unwrap();
        assert_eq!(wire.matches(r#""output_config":"#).count(), 1);
        let tree = to_value(native).unwrap();
        assert_eq!(from_str::<Value>(&wire).unwrap(), tree);
        assert_eq!(tree["output_config"], expected);
        assert_eq!(tree["metadata"], req.extra["metadata"]);
    }
}

#[test]
fn schema_and_effort_share_one_output_config() {
    let mut req = schema_request();
    req.extra
        .insert("metadata".into(), json!({"user_id":"test"}));
    req.extra.insert(
        "output_config".into(),
        json!({"effort":"medium","future":{"enabled":false}}),
    );
    check_config(
        &req,
        json!({"effort":"medium","future":{"enabled":false},"format":{
            "type":"json_schema","schema":{"type":"object","properties":{},"additionalProperties":false}
        }}),
    );
}

#[test]
fn native_only_and_opaque_formats_keep_extensions() {
    let mut req = schema_request();
    req.extra
        .insert("metadata".into(), json!({"user_id":"test"}));
    req.response_format = None;
    let config = json!({"effort":"low","format":{"type":"future","variant":42}});
    req.extra.insert("output_config".into(), config.clone());
    check_config(&req, config.clone());
    req.extra
        .insert("output_config".into(), json!({"effort":"low"}));
    req.response_format = Some(from_value(config["format"].clone()).unwrap());
    check_config(&req, config);
}

#[test]
fn invalid_or_ambiguous_config_is_rejected_before_serialization() {
    for config in [
        json!(false),
        json!(null),
        json!([]),
        json!("invalid"),
        json!({"format":null}),
        json!({"format":{"type":"other"}}),
    ] {
        let mut req = schema_request();
        req.extra.insert("output_config".into(), config);
        for result in conversions(&req) {
            assert!(matches!(result, Err(ConvertError::InvalidField { .. })));
        }
    }
}
