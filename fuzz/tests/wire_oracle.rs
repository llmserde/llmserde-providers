#[path = "../fuzz_targets/wire_controls_check/oracle.rs"]
mod oracle;

use llmserde_providers::wire_controls::WireSurface::{self, OpenAiChat, OpenAiResponses};

fn accepts(body: &[u8], surface: WireSurface) -> bool {
    std::panic::catch_unwind(|| oracle::oracle(body, surface, None, None, None)).is_ok()
}

#[test]
fn resource_boundaries() {
    let mut padded = br#"{"messages":[],"model":"m"}"#.to_vec();
    padded.resize(1024 * 1024, b' ');
    assert!(accepts(&padded, OpenAiChat));
    padded.push(b' ');
    assert!(!accepts(&padded, OpenAiChat));

    let schema_body = |value: String| {
        format!(
            r#"{{"model":"m","messages":[],"response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{{"const":{value}}}}}}}}}"#
        )
    };
    for (n, ok) in [(60, true), (61, false)] {
        for (open, close) in [("[", "]"), (r#"{"a":"#, "}")] {
            let body = schema_body(format!("{}0{}", open.repeat(n), close.repeat(n)));
            assert_eq!(accepts(body.as_bytes(), OpenAiChat), ok);
        }
    }
    for (n, ok) in [(65_536 - 9, true), (65_536 - 8, false)] {
        let body = schema_body(format!("[{}]", vec!["0"; n].join(",")));
        assert_eq!(accepts(body.as_bytes(), OpenAiChat), ok);
    }
}

#[test]
fn scalar_types_and_required_members() {
    for field in [
        r#""temperature":"1""#,
        r#""top_p":null"#,
        r#""stream":0"#,
        r#""max_tokens":1.5"#,
        r#""stop":"x""#,
        r#""stop":[null]"#,
        r#""tools":[{"type":"function","function":{"name":"f"}}]"#,
        r#""tools":[{"type":"function","function":{"parameters":{}}}]"#,
        r#""tools":[{"type":"function","function":{"name":"f","parameters":1}}]"#,
    ] {
        let body = format!(r#"{{"model":"m","messages":[],{field}}}"#);
        assert!(!accepts(body.as_bytes(), OpenAiChat), "{field}");
    }
    for message in [
        r#"{"content":"x"}"#,
        r#"{"role":"other","content":"x"}"#,
        r#"{"role":"assistant","content":null,"tool_calls":[]}"#,
        r#"{"role":"assistant","content":null}"#,
        r#"{"role":"assistant","content":"x","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]}"#,
        r#"{"role":"assistant","content":"x","tool_calls":[{"type":"function","id":"i","function":{"name":"f"}}]}"#,
    ] {
        let body = format!(r#"{{"model":"m","messages":[{message}]}}"#);
        assert!(!accepts(body.as_bytes(), OpenAiChat), "{message}");
    }
    for field in [r#""instructions":0"#, r#""max_output_tokens":-1"#] {
        let body = format!(r#"{{"model":"m","input":"x",{field}}}"#);
        assert!(!accepts(body.as_bytes(), OpenAiResponses), "{field}");
    }

    for (value, ok) in [
        ("null", true),
        ("false", true),
        ("true", true),
        ("1.5", true),
        ("01", false),
        ("bogus", false),
        (r#""\q""#, false),
    ] {
        let body = format!(
            r#"{{"model":"m","messages":[],"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"const":{value}}}}}}}]}}"#
        );
        assert_eq!(accepts(body.as_bytes(), OpenAiChat), ok, "{value}");
    }
}
