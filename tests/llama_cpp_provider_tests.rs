use llmserde_providers::convert::{
    FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use llmserde_providers::providers::llama_cpp::{
    LlamaCpp, LlamaCppChatResponse, LlamaCppReasoningFormat, LlamaCppRequest,
    LlamaCppResponseFormat, LlamaCppStreamChunk, LlamaCppTimings,
};
use llmserde_providers::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Choice, Content, JsonSchemaSpec, Message, Role,
    StreamChoice, StreamDelta,
};
use serde_json::json;

fn sample_request() -> ChatRequest {
    let mut request = ChatRequest {
        model: "Qwen3-Coder-30B".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("Return JSON only".to_owned()),
            ..Message::default()
        }],
        response_format: Some(llmserde_providers::types::ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: "summary".to_owned(),
                description: Some("Summarize the answer".to_owned()),
                schema: json!({
                    "type": "object",
                    "properties": {
                        "summary": { "type": "string" }
                    },
                    "required": ["summary"]
                }),
                strict: true,
            },
        }),
        ..ChatRequest::default()
    };

    request.extra.insert(
        "chat_template_kwargs".to_owned(),
        json!({"enable_thinking": false}),
    );
    request
        .extra
        .insert("reasoning_format".to_owned(), json!("deepseek"));
    request
        .extra
        .insert("thinking_forced_open".to_owned(), json!(true));
    request
        .extra
        .insert("parse_tool_calls".to_owned(), json!(true));
    request
        .extra
        .insert("parallel_tool_calls".to_owned(), json!(false));
    request
        .extra
        .insert("timings_per_token".to_owned(), json!(true));
    request.extra.insert("top_k".to_owned(), json!(40));

    request
}

fn sample_response() -> ChatResponse {
    let mut choice = Choice::new(
        0,
        Message {
            role: Role::Assistant,
            content: Content::Text("{\"summary\":\"ok\"}".to_owned()),
            ..Message::default()
        },
    );
    choice.reasoning_content = Some("brief reasoning".to_owned());

    let mut response = ChatResponse::new("Qwen3-Coder-30B", vec![choice]);
    response.id = Some("chatcmpl_llama_1".to_owned());
    response
}

#[test]
fn provider_meta_matches_default_server() {
    assert_eq!(LlamaCpp::default_base_url(), "http://localhost:8080/v1");
    assert_eq!(LlamaCpp::chat_completions_path(), "/chat/completions");
}

#[test]
fn into_provider_request_converts_response_format() {
    let native: LlamaCppRequest = LlamaCpp::into_provider_request(&sample_request()).unwrap();

    assert_eq!(native.base.response_format, None);
    assert_eq!(
        native.response_format,
        Some(LlamaCppResponseFormat::JsonSchema {
            schema: json!({
                "type": "object",
                "properties": {
                    "summary": { "type": "string" }
                },
                "required": ["summary"]
            }),
        })
    );
}

#[test]
fn into_provider_request_promotes_known_extra_fields() {
    let native: LlamaCppRequest = LlamaCpp::into_provider_request(&sample_request()).unwrap();

    assert_eq!(
        native.reasoning_format,
        Some(LlamaCppReasoningFormat::Deepseek)
    );
    assert_eq!(native.thinking_forced_open, Some(true));
    assert_eq!(native.parse_tool_calls, Some(true));
    assert_eq!(native.parallel_tool_calls, Some(false));
    assert_eq!(native.timings_per_token, Some(true));
    assert_eq!(
        native
            .chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("enable_thinking")),
        Some(&json!(false))
    );

    assert_eq!(native.base.extra.get("top_k"), Some(&json!(40)));
    assert!(!native.base.extra.contains_key("reasoning_format"));
    assert!(!native.base.extra.contains_key("chat_template_kwargs"));
}

#[test]
fn typed_response_preserves_timings_before_canonical_conversion() {
    let mut timings = LlamaCppTimings::default();
    timings.prompt_n = Some(24);
    timings.prompt_ms = Some(12.5);
    timings.predicted_n = Some(8);
    timings.predicted_ms = Some(18.0);

    let mut native = LlamaCppChatResponse::new(sample_response());
    native.timings = Some(timings);

    assert_eq!(
        native
            .timings
            .as_ref()
            .and_then(|timings| timings.predicted_n),
        Some(8)
    );

    let canonical = LlamaCpp::from_provider_response(native).expect("must convert");
    assert_eq!(canonical.id.as_deref(), Some("chatcmpl_llama_1"));
    assert_eq!(canonical.choices[0].message.role, Role::Assistant);
}

#[test]
fn typed_stream_event_passes_through_canonical_chunk() {
    let mut delta = StreamDelta::text("hel");
    delta.role = Some(Role::Assistant);
    delta.reasoning_content = Some("thinking".to_owned());

    let mut base = ChatStreamChunk::new("Qwen3-Coder-30B", vec![StreamChoice::new(0, delta)]);
    base.id = Some("chatcmpl_llama_stream".to_owned());

    let mut timings = LlamaCppTimings::default();
    timings.predicted_n = Some(1);

    let mut event = LlamaCppStreamChunk::new(base);
    event.timings = Some(timings);

    let chunk = LlamaCpp::from_stream_event(event)
        .expect("must convert")
        .expect("must produce a chunk");
    assert_eq!(chunk.choices[0].delta.content, Some("hel".to_owned()));
}
