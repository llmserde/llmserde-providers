//! Live integration tests for local OpenAI-compatible backends.
//!
//! All tests in this file are `#[ignore]` and make real HTTP requests.
//!
//! Expected local endpoints:
//!
//! - vLLM at `VLLM_BASE_URL` or `http://localhost:8000/v1`
//! - llama.cpp at `LLAMA_CPP_BASE_URL` or `http://localhost:8080/v1`
//!
//! Run with:
//!
//! ```sh
//! cargo test --features openai --test openai_compatible_live_tests -- --include-ignored
//! ```

use std::io::{BufRead, BufReader};

use llmserde::parse_llm_json;
use llmserde::{parse_sse_line, SseEvent};
use llmserde_providers::convert::{
    FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};
use llmserde_providers::providers::llama_cpp::{
    LlamaCpp, LlamaCppChatResponse, LlamaCppRequest, LlamaCppStreamChunk,
};
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Content, FinishReason, FunctionDef, JsonSchemaSpec,
    Message, ResponseFormat, Role, ToolChoice, ToolChoiceMode, ToolDefinition, ToolType,
};
use serde_json::{json, Value};

const DEFAULT_VLLM_BASE_URL: &str = "http://localhost:8000/v1";
const DEFAULT_VLLM_MODEL: &str = "Qwen/Qwen3-Coder-30B-A3B-Instruct";
const DEFAULT_LLAMA_CPP_BASE_URL: &str = "http://localhost:8080/v1";
const DEFAULT_LLAMA_CPP_MODEL: &str = "Qwen3-Coder-30B";

fn openai_chat_url(base_url: &str) -> String {
    format!("{base_url}{}", OpenAi::chat_completions_path())
}

fn llama_chat_url(base_url: &str) -> String {
    format!("{base_url}{}", LlamaCpp::chat_completions_path())
}

fn vllm_model() -> String {
    std::env::var("VLLM_MODEL").unwrap_or_else(|_| DEFAULT_VLLM_MODEL.to_owned())
}

fn vllm_base_url() -> String {
    std::env::var("VLLM_BASE_URL").unwrap_or_else(|_| DEFAULT_VLLM_BASE_URL.to_owned())
}

fn llama_cpp_model() -> String {
    std::env::var("LLAMA_CPP_MODEL").unwrap_or_else(|_| DEFAULT_LLAMA_CPP_MODEL.to_owned())
}

fn llama_cpp_base_url() -> String {
    std::env::var("LLAMA_CPP_BASE_URL").unwrap_or_else(|_| DEFAULT_LLAMA_CPP_BASE_URL.to_owned())
}

fn openai_structured_request(model: &str) -> ChatRequest {
    let mut request = ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(
                "Return a JSON object with exactly two fields: backend and status.".to_owned(),
            ),
            ..Message::default()
        }],
        temperature: Some(0.0),
        max_tokens: Some(256),
        response_format: Some(ResponseFormat::JsonObject),
        ..ChatRequest::default()
    };
    request.extra.insert("top_k".to_owned(), json!(40));
    request
}

fn openai_tool_request(model: &str) -> ChatRequest {
    let mut request = ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(
                "Use the search_code tool to find TODO comments under src/. Return only the tool call.".to_owned(),
            ),
            ..Message::default()
        }],
        max_tokens: Some(256),
        tools: vec![search_code_tool()],
        tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Required)),
        ..ChatRequest::default()
    };
    request.extra.insert("top_k".to_owned(), json!(20));
    request
}

fn llama_cpp_structured_request(model: &str) -> LlamaCppRequest {
    let mut canonical = ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(
                "Return a JSON object with exactly two fields: backend and status.".to_owned(),
            ),
            ..Message::default()
        }],
        temperature: Some(0.0),
        max_tokens: Some(256),
        response_format: Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: "llama_cpp_status".to_owned(),
                description: Some("Structured status payload".to_owned()),
                schema: json!({
                    "type": "object",
                    "properties": {
                        "backend": { "type": "string" },
                        "status": { "type": "string" }
                    },
                    "required": ["backend", "status"]
                }),
                strict: true,
            },
        }),
        ..ChatRequest::default()
    };

    canonical.extra.insert(
        "chat_template_kwargs".to_owned(),
        json!({"enable_thinking": false}),
    );
    canonical
        .extra
        .insert("reasoning_format".to_owned(), json!("deepseek"));
    canonical
        .extra
        .insert("timings_per_token".to_owned(), json!(true));

    LlamaCpp::into_provider_request(&canonical).unwrap()
}

fn llama_cpp_tool_request(model: &str) -> LlamaCppRequest {
    let mut canonical = ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(
                "Use the search_code tool to find TODO comments under src/. Return only the tool call.".to_owned(),
            ),
            ..Message::default()
        }],
        max_tokens: Some(256),
        tools: vec![search_code_tool()],
        tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Required)),
        ..ChatRequest::default()
    };

    canonical.extra.insert(
        "chat_template_kwargs".to_owned(),
        json!({"enable_thinking": false}),
    );
    canonical
        .extra
        .insert("parse_tool_calls".to_owned(), json!(true));
    canonical
        .extra
        .insert("parallel_tool_calls".to_owned(), json!(false));

    LlamaCpp::into_provider_request(&canonical).unwrap()
}

fn stream_request(model: &str, prompt: &str) -> ChatRequest {
    ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(prompt.to_owned()),
            ..Message::default()
        }],
        max_tokens: Some(96),
        stream: Some(true),
        ..ChatRequest::default()
    }
}

fn search_code_tool() -> ToolDefinition {
    ToolDefinition {
        r#type: ToolType::Function,
        function: FunctionDef {
            name: "search_code".to_owned(),
            description: Some("Search a source tree for a pattern".to_owned()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string" }
                },
                "required": ["pattern", "path"]
            }),
            strict: false,
        },
    }
}

fn send_openai(request: &ChatRequest, base_url: &str) -> ChatResponse {
    let native = OpenAi::into_provider_request(request).unwrap();
    let raw: Value = ureq::post(&openai_chat_url(base_url))
        .set("Content-Type", OpenAi::content_type())
        .send_json(&native)
        .expect("OpenAI-compatible endpoint is not reachable")
        .into_json()
        .expect("failed to deserialize JSON body");

    let typed: <OpenAi as FromProviderResponse>::Native =
        serde_json::from_value(raw).expect("valid OpenAI-compatible response");
    OpenAi::from_provider_response(typed).expect("from_provider_response failed")
}

fn send_llama_cpp(
    request: &LlamaCppRequest,
    base_url: &str,
) -> (LlamaCppChatResponse, ChatResponse) {
    let raw: Value = ureq::post(&llama_chat_url(base_url))
        .set("Content-Type", LlamaCpp::content_type())
        .send_json(request)
        .expect("llama.cpp endpoint is not reachable")
        .into_json()
        .expect("failed to deserialize JSON body");

    let typed: LlamaCppChatResponse =
        serde_json::from_value(raw).expect("valid llama.cpp response");
    let canonical = LlamaCpp::from_provider_response(typed.clone()).expect("convert");
    (typed, canonical)
}

fn stream_openai(request: &ChatRequest, base_url: &str) -> Vec<ChatStreamChunk> {
    let native = OpenAi::into_provider_request(request).unwrap();
    let response = ureq::post(&openai_chat_url(base_url))
        .set("Content-Type", OpenAi::content_type())
        .send_json(&native)
        .expect("OpenAI-compatible stream endpoint is not reachable");

    let reader = BufReader::new(response.into_reader());
    let mut chunks = Vec::new();
    let mut done = false;

    for line_result in reader.lines() {
        let line = line_result.expect("failed to read SSE line");
        match parse_sse_line(&line) {
            Some(SseEvent::Data(payload)) => {
                let event: <OpenAi as FromProviderStreamEvent>::Event =
                    serde_json::from_str(&payload).unwrap_or_else(|error| {
                        panic!("failed to parse OpenAI-compatible chunk: {error}\nraw: {payload}")
                    });
                let chunk = OpenAi::from_stream_event(event)
                    .expect("convert")
                    .expect("chunk");
                chunks.push(chunk);
            }
            Some(SseEvent::Done) => {
                done = true;
                break;
            }
            _ => {}
        }
    }

    assert!(done, "SSE stream did not terminate with [DONE]");
    chunks
}

fn stream_llama_cpp(request: &LlamaCppRequest, base_url: &str) -> Vec<ChatStreamChunk> {
    let response = ureq::post(&llama_chat_url(base_url))
        .set("Content-Type", LlamaCpp::content_type())
        .send_json(request)
        .expect("llama.cpp stream endpoint is not reachable");

    let reader = BufReader::new(response.into_reader());
    let mut chunks = Vec::new();
    let mut done = false;

    for line_result in reader.lines() {
        let line = line_result.expect("failed to read SSE line");
        match parse_sse_line(&line) {
            Some(SseEvent::Data(payload)) => {
                let event: LlamaCppStreamChunk =
                    serde_json::from_str(&payload).unwrap_or_else(|error| {
                        panic!("failed to parse llama.cpp chunk: {error}\nraw: {payload}")
                    });
                let chunk = LlamaCpp::from_stream_event(event)
                    .expect("convert")
                    .expect("chunk");
                chunks.push(chunk);
            }
            Some(SseEvent::Done) => {
                done = true;
                break;
            }
            _ => {}
        }
    }

    assert!(done, "SSE stream did not terminate with [DONE]");
    chunks
}

fn first_text(response: &ChatResponse) -> &str {
    match &response.choices[0].message.content {
        Content::Text(text) => text,
        Content::None => panic!("expected text content, got null"),
        Content::Parts(parts) => panic!("expected text content, got: {parts:?}"),
        other => panic!("expected text content, got: {other:?}"),
    }
}

#[test]
#[ignore = "requires a running vLLM server with a tool-capable model"]
fn vllm_structured_output_roundtrip() {
    let response = send_openai(&openai_structured_request(&vllm_model()), &vllm_base_url());
    let parsed: Value = parse_llm_json(first_text(&response)).expect("valid JSON response");
    assert!(
        parsed.get("backend").is_some(),
        "missing backend field: {parsed:?}"
    );
    assert!(
        parsed.get("status").is_some(),
        "missing status field: {parsed:?}"
    );
}

#[test]
#[ignore = "requires a running vLLM server with auto tool choice enabled"]
fn vllm_tool_call_roundtrip() {
    let response = send_openai(&openai_tool_request(&vllm_model()), &vllm_base_url());
    let choice = &response.choices[0];

    assert_eq!(choice.finish_reason, Some(FinishReason::ToolCalls));
    assert!(
        !choice.message.tool_calls.is_empty(),
        "expected tool call response"
    );
    assert_eq!(choice.message.tool_calls[0].function.name, "search_code");
}

#[test]
#[ignore = "requires a running vLLM server with streaming enabled"]
fn vllm_stream_basic() {
    let chunks = stream_openai(
        &stream_request(
            &vllm_model(),
            "Count from 1 to 3, each number on its own line.",
        ),
        &vllm_base_url(),
    );
    assert!(!chunks.is_empty(), "received no stream chunks");

    let content: String = chunks
        .iter()
        .flat_map(|chunk| &chunk.choices)
        .filter_map(|choice| choice.delta.content.as_deref())
        .collect();

    assert!(!content.is_empty(), "streamed content is empty");
}

#[test]
#[ignore = "requires a running llama.cpp server with a compatible model"]
fn llama_cpp_structured_output_roundtrip() {
    let (typed, response) = send_llama_cpp(
        &llama_cpp_structured_request(&llama_cpp_model()),
        &llama_cpp_base_url(),
    );

    if let Some(timings) = typed.timings {
        assert!(timings.prompt_ms.is_some() || timings.predicted_ms.is_some());
    }

    let parsed: Value = parse_llm_json(first_text(&response)).expect("valid JSON response");
    assert!(
        parsed.get("backend").is_some(),
        "missing backend field: {parsed:?}"
    );
    assert!(
        parsed.get("status").is_some(),
        "missing status field: {parsed:?}"
    );
}

#[test]
#[ignore = "requires a running llama.cpp server with tool calling enabled"]
fn llama_cpp_tool_call_roundtrip() {
    let (_, response) = send_llama_cpp(
        &llama_cpp_tool_request(&llama_cpp_model()),
        &llama_cpp_base_url(),
    );
    let choice = &response.choices[0];

    assert_eq!(choice.finish_reason, Some(FinishReason::ToolCalls));
    assert!(
        !choice.message.tool_calls.is_empty(),
        "expected tool call response"
    );
    assert_eq!(choice.message.tool_calls[0].function.name, "search_code");
}

#[test]
#[ignore = "requires a running llama.cpp server with streaming enabled"]
fn llama_cpp_stream_basic() {
    let mut canonical = stream_request(
        &llama_cpp_model(),
        "Count from 1 to 3, each number on its own line.",
    );
    canonical.extra.insert(
        "chat_template_kwargs".to_owned(),
        json!({"enable_thinking": false}),
    );
    canonical
        .extra
        .insert("timings_per_token".to_owned(), json!(true));
    let request = LlamaCpp::into_provider_request(&canonical).unwrap();

    let chunks = stream_llama_cpp(&request, &llama_cpp_base_url());
    assert!(!chunks.is_empty(), "received no stream chunks");

    let content: String = chunks
        .iter()
        .flat_map(|chunk| &chunk.choices)
        .filter_map(|choice| choice.delta.content.as_deref())
        .collect();

    assert!(!content.is_empty(), "streamed content is empty");
}
