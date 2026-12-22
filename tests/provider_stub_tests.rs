use llmserde_providers::convert::{FromProviderResponse, IntoProviderRequest};
use llmserde_providers::types::{ChatRequest, Content, Message, Role};

// ---------------------------------------------------------------------------
// Anthropic
// ---------------------------------------------------------------------------

#[test]
fn anthropic_converts_request_and_response() {
    use llmserde_providers::providers::anthropic::{Anthropic, AnthropicResponse};

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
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
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    assert_eq!(native.max_tokens, 4096);
    assert_eq!(native.messages.len(), 1);

    let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
        "id": "msg_1",
        "model": "claude-sonnet",
        "content": [{"type": "text", "text": "Hi there"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 4}
    }))
    .expect("valid anthropic response");

    let canonical = Anthropic::from_provider_response(response).expect("must convert");
    assert_eq!(canonical.id.as_deref(), Some("msg_1"));
    assert_eq!(canonical.choices[0].message.role, Role::Assistant);
}

#[test]
fn anthropic_tool_roundtrip() {
    use llmserde_providers::providers::anthropic::{Anthropic, AnthropicResponse};
    use llmserde_providers::types::{
        FunctionDef, ToolChoice, ToolChoiceMode, ToolDefinition, ToolType,
    };

    // Build a request with tools
    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("What's the weather?".to_owned()),
            ..Message::default()
        }],
        tools: vec![ToolDefinition {
            r#type: ToolType::Function,
            function: FunctionDef {
                name: "get_weather".to_owned(),
                description: Some("Get current weather".to_owned()),
                parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                strict: false,
            },
        }],
        tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Auto)),
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    assert_eq!(native.tools.len(), 1);
    assert_eq!(native.tools[0]["name"], "get_weather");

    // Simulate response with tool_use
    let response: AnthropicResponse = serde_json::from_value(serde_json::json!({
        "id": "msg_tool",
        "model": "claude-sonnet",
        "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 20, "output_tokens": 15}
    }))
    .expect("valid anthropic tool response");

    let canonical = Anthropic::from_provider_response(response).expect("must convert");
    assert_eq!(canonical.choices[0].message.tool_calls.len(), 1);
    let tc = &canonical.choices[0].message.tool_calls[0];
    assert_eq!(tc.function.name, "get_weather");
    assert!(tc.function.arguments.contains("Paris"));
}

#[test]
fn anthropic_image_content() {
    use llmserde_providers::providers::anthropic::Anthropic;
    use llmserde_providers::types::{ContentPart, ImageUrl};

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Parts(vec![
                ContentPart::Text {
                    text: "What is this?".to_owned(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/cat.jpg".to_owned(),
                        detail: None,
                    },
                },
            ]),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    assert_eq!(native.messages.len(), 1);
    // Should produce at least 2 content blocks (text + image)
    assert!(native.messages[0].content.len() >= 2);
}

#[test]
fn anthropic_tool_result_as_user_message() {
    use llmserde_providers::providers::anthropic::Anthropic;

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![
            Message {
                role: Role::User,
                content: Content::Text("Weather?".to_owned()),
                ..Message::default()
            },
            Message {
                role: Role::Tool,
                content: Content::Text("{\"temp\": 22}".to_owned()),
                tool_call_id: Some("toolu_1".to_owned()),
                ..Message::default()
            },
        ],
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    // Tool result should produce a 'user' message with tool_result block
    assert_eq!(native.messages.len(), 2);
    assert_eq!(native.messages[1].role, "user");
}

#[test]
fn anthropic_stream_event_deserialization() {
    use llmserde_providers::providers::anthropic::AnthropicStreamEvent;

    let json =
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#;
    let event: AnthropicStreamEvent = serde_json::from_str(json).expect("valid stream event");
    assert!(matches!(
        event,
        AnthropicStreamEvent::ContentBlockDelta { .. }
    ));
}

#[test]
fn anthropic_stream_event_to_canonical_chunk() {
    use llmserde_providers::convert::FromProviderStreamEvent;
    use llmserde_providers::providers::anthropic::{Anthropic, AnthropicStreamEvent};

    let event: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello world"}
    }))
    .unwrap();

    let chunk = Anthropic::from_stream_event(event)
        .expect("must convert")
        .expect("should produce a chunk");
    assert_eq!(
        chunk.choices[0].delta.content,
        Some("Hello world".to_owned())
    );
}

#[test]
fn anthropic_stream_ping_preserves_native_event() {
    use llmserde_providers::convert::FromProviderStreamEvent;
    use llmserde_providers::providers::anthropic::{Anthropic, AnthropicStreamEvent};

    let result = Anthropic::from_stream_event(AnthropicStreamEvent::Ping)
        .unwrap()
        .unwrap();
    assert_eq!(
        result.choices[0].delta.extra["anthropic_event"]["type"],
        "ping"
    );
}

#[test]
fn anthropic_stream_tool_call_delta() {
    use llmserde_providers::providers::anthropic::{
        Anthropic, AnthropicDelta, AnthropicStreamEvent,
    };

    let event = AnthropicStreamEvent::ContentBlockDelta {
        index: 0,
        delta: AnthropicDelta::InputJsonDelta {
            partial_json: r#"{"city":"#.to_owned(),
        },
    };

    use llmserde_providers::stream::{GenericStreamDecoder, StreamDecoder};
    let mut decoder = GenericStreamDecoder::<Anthropic>::new();
    decoder.decode_data(r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"weather","input":{}}}"#,None).unwrap();
    let chunk = decoder
        .decode_data(&serde_json::to_string(&event).unwrap(), None)
        .unwrap()
        .unwrap();
    assert_eq!(chunk.choices[0].delta.tool_calls.len(), 1);
    assert_eq!(
        chunk.choices[0].delta.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments,
        Some(r#"{"city":"#.to_owned())
    );
}

#[test]
fn anthropic_data_uri_image_converts_to_base64() {
    use llmserde_providers::providers::anthropic::{
        Anthropic, AnthropicContentBlock, AnthropicImageSource,
    };
    use llmserde_providers::types::{ContentPart, ImageUrl};

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Parts(vec![
                ContentPart::Text {
                    text: "Describe".to_owned(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,iVBORw0KGgo=".to_owned(),
                        detail: None,
                    },
                },
            ]),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    assert!(matches!(
        &native.messages[0].content[1],
        AnthropicContentBlock::Image {
            source: AnthropicImageSource::Base64 { media_type, data }
        } if media_type == "image/png" && data == "iVBORw0KGgo="
    ));
}

#[test]
fn anthropic_developer_role_maps_to_system() {
    use llmserde_providers::providers::anthropic::Anthropic;

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![
            Message {
                role: Role::Developer,
                content: Content::Text("You are a developer assistant".to_owned()),
                ..Message::default()
            },
            Message {
                role: Role::User,
                content: Content::Text("Hello".to_owned()),
                ..Message::default()
            },
        ],
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    assert_eq!(
        native.system,
        Some("You are a developer assistant".to_owned())
    );
    assert_eq!(native.messages.len(), 1);
}

// ---------------------------------------------------------------------------
// Google
// ---------------------------------------------------------------------------

#[test]
fn google_converts_request_and_response() {
    use llmserde_providers::providers::google::{Google, GoogleResponse};

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("Hello".to_owned()),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    assert_eq!(native.contents.len(), 1);

    let response: GoogleResponse = serde_json::from_value(serde_json::json!({
        "modelVersion": "gemini-1.5-pro",
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": "Hi"}]},
            "finishReason": "STOP"
        }],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}
    }))
    .expect("valid google response");

    let canonical = Google::from_provider_response(response).expect("must convert");
    assert_eq!(canonical.model, "gemini-1.5-pro");
    assert_eq!(canonical.choices[0].message.role, Role::Assistant);
}

#[test]
fn google_tool_roundtrip() {
    use llmserde_providers::providers::google::{Google, GoogleResponse};
    use llmserde_providers::types::{
        FunctionDef, ToolChoice, ToolChoiceMode, ToolDefinition, ToolType,
    };

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("Weather?".to_owned()),
            ..Message::default()
        }],
        tools: vec![ToolDefinition {
            r#type: ToolType::Function,
            function: FunctionDef {
                name: "get_weather".to_owned(),
                description: Some("Get weather".to_owned()),
                parameters: serde_json::json!({"type": "object"}),
                strict: false,
            },
        }],
        tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Auto)),
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    assert!(!native.tools.is_empty());
    assert_eq!(native.tools[0].function_declarations[0].name, "get_weather");

    // Simulate function call response
    let response: GoogleResponse = serde_json::from_value(serde_json::json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]
            },
            "finishReason": "STOP"
        }],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8}
    }))
    .expect("valid google response");

    let canonical = Google::from_provider_response(response).expect("must convert");
    assert_eq!(canonical.choices[0].message.tool_calls.len(), 1);
    assert_eq!(
        canonical.choices[0].message.tool_calls[0].function.name,
        "get_weather"
    );
}

#[test]
fn google_function_response_mapping() {
    use llmserde_providers::providers::google::{Google, GooglePart};

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![
            Message {
                role: Role::User,
                content: Content::Text("Call tool".to_owned()),
                ..Message::default()
            },
            Message {
                role: Role::Tool,
                content: Content::Text("{\"result\": 42}".to_owned()),
                name: Some("calculator".to_owned()),
                ..Message::default()
            },
        ],
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    assert_eq!(native.contents.len(), 2);
    assert!(
        matches!(&native.contents[1].parts[0], GooglePart::FunctionResponse(fr) if fr.name == "calculator")
    );
}

#[test]
fn google_json_mode_sets_response_mime_type() {
    use llmserde_providers::providers::google::Google;
    use llmserde_providers::types::ResponseFormat;

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("Give me JSON".to_owned()),
            ..Message::default()
        }],
        response_format: Some(ResponseFormat::JsonObject),
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    let config = native
        .generation_config
        .expect("must have generation_config");
    assert_eq!(
        config.response_mime_type.as_deref(),
        Some("application/json")
    );
}

#[test]
fn google_json_schema_passes_through_response_schema() {
    use llmserde_providers::providers::google::Google;
    use llmserde_providers::types::{JsonSchemaSpec, ResponseFormat};

    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("Give me structured output".to_owned()),
            ..Message::default()
        }],
        response_format: Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: "person".to_owned(),
                description: Some("A person".to_owned()),
                schema: schema.clone(),
                strict: true,
            },
        }),
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    let config = native
        .generation_config
        .expect("must have generation_config");
    assert_eq!(
        config.response_mime_type.as_deref(),
        Some("application/json")
    );
    assert_eq!(config.response_schema, Some(schema));
}

#[test]
fn google_stream_event_to_canonical_chunk() {
    use llmserde_providers::convert::FromProviderStreamEvent;
    use llmserde_providers::providers::google::{Google, GoogleStreamChunk};

    let event: GoogleStreamChunk = serde_json::from_value(serde_json::json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": "Hello "}]},
            "finishReason": null
        }],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6}
    }))
    .unwrap();

    let chunk = Google::from_stream_event(event)
        .expect("must convert")
        .expect("should produce a chunk");
    assert_eq!(chunk.choices[0].delta.content, Some("Hello ".to_owned()));
    assert!(chunk.usage.is_some());
}

#[test]
fn google_stream_empty_candidates_returns_none() {
    use llmserde_providers::convert::FromProviderStreamEvent;
    use llmserde_providers::providers::google::{Google, GoogleStreamChunk};

    let event: GoogleStreamChunk = serde_json::from_value(serde_json::json!({
        "candidates": []
    }))
    .unwrap();

    let result = Google::from_stream_event(event).unwrap();
    assert!(result.is_none());
}

#[test]
fn google_data_uri_image_converts_to_inline_data() {
    use llmserde_providers::providers::google::{Google, GooglePart};
    use llmserde_providers::types::{ContentPart, ImageUrl};

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Parts(vec![
                ContentPart::Text {
                    text: "Describe".to_owned(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/jpeg;base64,/9j/4AAQ=".to_owned(),
                        detail: None,
                    },
                },
            ]),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    assert!(matches!(
        &native.contents[0].parts[1],
        GooglePart::InlineData(blob) if blob.mime_type == "image/jpeg" && blob.data == "/9j/4AAQ="
    ));
}

#[test]
fn google_developer_role_maps_to_system_instruction() {
    use llmserde_providers::providers::google::Google;

    let request = ChatRequest {
        model: "gemini-1.5".to_owned(),
        messages: vec![
            Message {
                role: Role::Developer,
                content: Content::Text("You are a developer assistant".to_owned()),
                ..Message::default()
            },
            Message {
                role: Role::User,
                content: Content::Text("Hello".to_owned()),
                ..Message::default()
            },
        ],
        ..ChatRequest::default()
    };

    let native = Google::into_provider_request(&request).unwrap();
    assert!(native.system_instruction.is_some());
    assert_eq!(native.contents.len(), 1); // Only the user message
}

// ---------------------------------------------------------------------------
// Mistral
// ---------------------------------------------------------------------------

#[test]
fn mistral_conversion_is_openai_compatible() {
    use llmserde_providers::providers::mistral::Mistral;

    let request = ChatRequest {
        model: "mistral-large".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("Hello".to_owned()),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = Mistral::into_provider_request(&request).unwrap();
    let canonical = Mistral::from_provider_response(serde_json::from_value(serde_json::json!({
        "id": "resp_1",
        "model": "mistral-large",
        "choices": [{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],
        "usage": null
    })).expect("valid mistral response"))
    .expect("must convert");

    assert_eq!(native.into_inner().model, "mistral-large");
    assert_eq!(canonical.choices.len(), 1);
}

// ---------------------------------------------------------------------------
// Malformed tool arguments and provider conversion errors
// ---------------------------------------------------------------------------

#[test]
fn anthropic_malformed_tool_arguments_are_rejected() {
    use llmserde_providers::providers::anthropic::Anthropic;
    use llmserde_providers::types::{FunctionCall, ToolCall, ToolType};

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![Message {
            role: Role::Assistant,
            content: Content::Text(String::new()),
            tool_calls: vec![ToolCall {
                id: "call_1".to_owned(),
                r#type: ToolType::Function,
                function: FunctionCall {
                    name: "my_tool".to_owned(),
                    arguments: "{bad json".to_owned(),
                },
            }],
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    assert!(matches!(
        Anthropic::into_provider_request(&request),
        Err(llmserde_providers::convert::ConvertError::DeserializeError(
            _
        ))
    ));
}

#[test]
fn developer_role_maps_to_system_in_anthropic() {
    use llmserde_providers::providers::anthropic::Anthropic;

    let request = ChatRequest {
        model: "claude-sonnet".to_owned(),
        messages: vec![Message {
            role: Role::Developer,
            content: Content::Text("You are a developer assistant.".to_owned()),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = Anthropic::into_provider_request(&request).unwrap();
    // Developer role consolidates into the system field, not messages
    assert_eq!(
        native.system,
        Some("You are a developer assistant.".to_owned())
    );
    assert!(
        native.messages.is_empty(),
        "no chat messages expected for developer-only input"
    );
}

#[test]
fn google_malformed_tool_arguments_are_rejected_without_fabrication() {
    use llmserde_providers::providers::google::Google;
    use llmserde_providers::types::{FunctionCall, ToolCall, ToolType};

    let request = ChatRequest {
        model: "gemini-pro".to_owned(),
        messages: vec![Message {
            role: Role::Assistant,
            content: Content::Text(String::new()),
            tool_calls: vec![ToolCall {
                id: "call_1".to_owned(),
                r#type: ToolType::Function,
                function: FunctionCall {
                    name: "my_tool".to_owned(),
                    arguments: "{bad json".to_owned(),
                },
            }],
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    // Invalid JSON is not an instruction to invent null or an empty object.
    assert!(matches!(
        Google::into_provider_request(&request),
        Err(llmserde_providers::convert::ConvertError::InvalidField { .. })
    ));
}
