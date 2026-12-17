use llmserde_providers::convert::{
    FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest,
};
use llmserde_providers::providers::mistral::Mistral;
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Choice, Content, Message, Role, StreamChoice,
    StreamDelta, TokenUsage,
};

#[test]
fn openai_native_request_json_roundtrip() {
    let canonical = ChatRequest {
        model: "gpt-4o-mini".to_owned(),
        messages: vec![
            Message {
                role: Role::System,
                content: Content::Text("You are helpful".to_owned()),
                ..Message::default()
            },
            Message {
                role: Role::User,
                content: Content::Text("Hello".to_owned()),
                ..Message::default()
            },
        ],
        max_tokens: Some(128),
        stream: Some(false),
        ..ChatRequest::default()
    };

    let native = OpenAi::into_provider_request(&canonical).unwrap();
    let body = serde_json::to_string(&native).expect("serialize");
    let back: <OpenAi as IntoProviderRequest>::Native =
        serde_json::from_str(&body).expect("deserialize");

    assert_eq!(back.into_inner(), canonical);
}

#[test]
fn openai_native_response_json_roundtrip() {
    let mut native = ChatResponse::new(
        "gpt-4o-mini",
        vec![Choice::new(
            0,
            Message {
                role: Role::Assistant,
                content: Content::Text("Hello!".to_owned()),
                ..Message::default()
            },
        )],
    );
    native.id = Some("cmpl_123".to_owned());
    native.usage = Some(TokenUsage::new(2, 3, 5));

    let body = serde_json::to_string(&native).expect("serialize");
    let decoded: <OpenAi as FromProviderResponse>::Native =
        serde_json::from_str(&body).expect("deserialize");
    let canonical = OpenAi::from_provider_response(decoded).expect("convert");

    assert_eq!(canonical.id.as_deref(), Some("cmpl_123"));
    assert_eq!(canonical.choices.len(), 1);
    assert_eq!(canonical.model, "gpt-4o-mini");
}

#[test]
fn openai_stream_event_passthrough() {
    let mut delta = StreamDelta::text("hel");
    delta.role = Some(Role::Assistant);
    let mut native = ChatStreamChunk::new("gpt-4o-mini", vec![StreamChoice::new(0, delta)]);
    native.id = Some("chatcmpl_stream_1".to_owned());

    let canonical = OpenAi::from_stream_event(native.clone().into())
        .expect("convert")
        .expect("chunk");
    assert_eq!(canonical, native);
}

#[test]
fn mistral_stream_event_passthrough() {
    let mut delta = StreamDelta::text("bonjour");
    delta.role = Some(Role::Assistant);
    let mut native =
        ChatStreamChunk::new("mistral-large-latest", vec![StreamChoice::new(0, delta)]);
    native.id = Some("mistral_stream_1".to_owned());

    let canonical = Mistral::from_stream_event(native.clone().into())
        .expect("convert")
        .expect("chunk");
    assert_eq!(canonical, native);
}

#[test]
fn native_request_fields_are_adjustable_in_place() {
    let canonical = ChatRequest {
        model: "gpt-4o-mini".to_owned(),
        ..ChatRequest::default()
    };

    // Setting `stream` after conversion is the common reason a caller needs at
    // the native body; it must not require unwrapping and rewrapping.
    let mut native = OpenAi::into_provider_request(&canonical).unwrap();
    native.as_mut().stream = Some(true);

    assert_eq!(native.as_ref().stream, Some(true));
    assert_eq!(canonical.stream, None);

    let body: serde_json::Value = serde_json::to_value(&native).expect("serialize");
    assert_eq!(body["stream"], serde_json::Value::Bool(true));
}
