//! Live integration tests for the Ollama provider with `qwen3-coder:latest`.
//!
//! All tests in this file are `#[ignore]` — they make real HTTP requests to a
//! locally running Ollama instance and require the model to be available:
//!
//! ```sh
//! ollama pull qwen3-coder:latest
//! ollama serve  # if not already running as a daemon
//! ```
//!
//! Run the tests with:
//! ```sh
//! cargo test --features "all-providers" --test ollama_live_tests -- --include-ignored
//! ```
//!
//! The tests validate the full serde round-trip:
//!   `ChatRequest` → `OllamaChatRequest` → JSON → HTTP → JSON → `ChatResponse`

use std::io::{BufRead, BufReader};

use llmserde::{parse_sse_line, SseEvent};
use llmserde_providers::convert::{
    FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest,
};
use llmserde_providers::providers::ollama::{
    OllamaChat, OllamaChatRequest, OllamaOpenAi, OllamaOptions,
};
use llmserde_providers::types::{
    ChatRequest, ChatResponse, ChatStreamChunk, Content, FinishReason, FunctionDef, JsonSchemaSpec,
    Message, ResponseFormat, Role, ToolChoice, ToolChoiceMode, ToolDefinition, ToolType,
};
use serde_json::{json, Value};

// ── Helpers ───────────────────────────────────────────────────────────────────

const MODEL: &str = "qwen3-coder:latest";
const BASE_URL: &str = "http://localhost:11434";

fn chat_url() -> String {
    format!("{BASE_URL}/v1/chat/completions")
}

/// Send a canonical `ChatRequest` to Ollama (non-streaming), return `ChatResponse`.
fn send(req: &ChatRequest) -> ChatResponse {
    let native = OllamaChat::into_provider_request(req).unwrap();
    let raw: Value = ureq::post(&chat_url())
        .set("Content-Type", "application/json")
        .send_json(&native)
        .expect("Ollama is not reachable — is `ollama serve` running?")
        .into_json()
        .expect("failed to deserialize Ollama response as JSON");

    let typed: ChatResponse =
        serde_json::from_value(raw).expect("ChatResponse deserialization failed");
    OllamaOpenAi::from_provider_response(typed.into()).expect("from_provider_response failed")
}

/// Send an `OllamaChatRequest` directly (non-streaming), return `ChatResponse`.
fn send_native(req: &OllamaChatRequest) -> ChatResponse {
    let raw: Value = ureq::post(&chat_url())
        .set("Content-Type", "application/json")
        .send_json(req)
        .expect("Ollama is not reachable — is `ollama serve` running?")
        .into_json()
        .expect("failed to deserialize Ollama response as JSON");

    let typed: ChatResponse =
        serde_json::from_value(raw).expect("ChatResponse deserialization failed");
    OllamaOpenAi::from_provider_response(typed.into()).expect("from_provider_response failed")
}

/// Build a minimal user message request for qwen3-coder.
fn user_request(prompt: &str) -> ChatRequest {
    ChatRequest {
        model: MODEL.into(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(prompt.into()),
            name: None,
            tool_calls: vec![],
            tool_call_id: None,
            reasoning_content: None,
            cache_control: None,
            ..Default::default()
        }],
        max_tokens: Some(256),
        ..Default::default()
    }
}

/// Build a request with `think: false` via the typed `OllamaChatRequest`.
fn no_think_request(prompt: &str) -> OllamaChatRequest {
    OllamaChatRequest {
        base: user_request(prompt),
        think: Some(false),
        options: None,
        ..Default::default()
    }
}

/// Extract the first choice's text content, panicking if absent.
fn first_text(response: &ChatResponse) -> &str {
    match &response.choices[0].message.content {
        Content::Text(t) => t,
        other => panic!("expected text content, got: {other:?}"),
    }
}

// ── Basic completion ──────────────────────────────────────────────────────────

/// Smoke-test: send a trivial prompt, verify we get a non-empty assistant reply.
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_basic() {
    let req = user_request("Reply with exactly: PONG");
    let resp = send(&req);

    assert!(resp.id.is_some(), "response id must be present");
    assert_eq!(resp.model, MODEL);
    assert_eq!(resp.choices.len(), 1);
    assert_eq!(resp.choices[0].message.role, Role::Assistant);
    assert_eq!(resp.choices[0].finish_reason, Some(FinishReason::Stop));
    let text = first_text(&resp);
    assert!(
        text.contains("PONG"),
        "expected 'PONG' in reply, got: {text:?}"
    );
}

// ── think: false ─────────────────────────────────────────────────────────────

/// Verify that `think: false` flows through and the response is a clean reply
/// (no leading `<think>` block, which some models emit by default).
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_think_false_no_preamble() {
    let req = no_think_request("What is 2 + 2? Reply with just the number.");
    let resp = send_native(&req);

    // Confirm the request serialized `think: false` as expected.
    let native_json = serde_json::to_value(&req).unwrap();
    assert_eq!(native_json["think"], false);

    let text = first_text(&resp);
    assert!(
        !text.trim_start().starts_with("<think>"),
        "response should not start with <think>, got: {text:?}"
    );
    assert!(text.contains('4'), "expected '4' in reply, got: {text:?}");
}

// ── think: false + OllamaOptions (num_ctx, seed) ─────────────────────────────

/// Verify that `OllamaOptions` (num_ctx, seed) serialize correctly and the
/// model still responds when they are set.
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_with_ollama_options() {
    let req = OllamaChatRequest {
        base: user_request("Say HELLO"),
        think: Some(false),
        options: Some(OllamaOptions {
            num_ctx: Some(4096),
            seed: Some(1234),
            temperature: Some(0.0),
            ..Default::default()
        }),
        ..Default::default()
    };

    // num_ctx, seed, temperature must appear in the serialized body.
    let json = serde_json::to_value(&req).unwrap();
    assert_eq!(json["options"]["num_ctx"], 4096);
    assert_eq!(json["options"]["seed"], 1234);
    assert_eq!(json["options"]["temperature"], 0.0);

    let resp = send_native(&req);
    let text = first_text(&resp);
    assert!(
        text.to_uppercase().contains("HELLO"),
        "expected 'HELLO' in reply, got: {text:?}"
    );
}

// ── JSON object structured output ─────────────────────────────────────────────

/// Verify that `ResponseFormat::JsonObject` forces the model to emit valid JSON
/// which round-trips through serde_json.
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_json_object_format() {
    let mut req = no_think_request(
        r#"Return a JSON object with exactly two fields:
           "language": "Rust"
           "paradigm": "systems programming""#,
    );
    req.base.response_format = Some(ResponseFormat::JsonObject);

    let resp = send_native(&req);
    let text = first_text(&resp);

    // Must be valid JSON.
    let parsed: Value = serde_json::from_str(text)
        .unwrap_or_else(|_| panic!("content is not valid JSON: {text:?}"));
    assert_eq!(parsed["language"], "Rust");
}

// ── JSON schema structured output ─────────────────────────────────────────────

/// Verify that `ResponseFormat::JsonSchema` with an explicit schema causes
/// qwen3-coder to produce a response conforming to that schema.
///
/// We use a hand-crafted schema (no `schema` feature required) to keep the
/// test self-contained.
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_json_schema_format() {
    let schema = json!({
        "type": "object",
        "properties": {
            "function_name": { "type": "string" },
            "parameters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "type": { "type": "string" }
                    },
                    "required": ["name", "type"]
                }
            },
            "return_type": { "type": "string" },
            "description": { "type": "string" }
        },
        "required": ["function_name", "parameters", "return_type", "description"]
    });

    let mut req = no_think_request(
        r#"Extract the function signature from this Rust code as JSON:
           pub fn add(a: i32, b: i32) -> i32 { a + b }"#,
    );
    req.base.response_format = Some(ResponseFormat::JsonSchema {
        json_schema: JsonSchemaSpec {
            name: "function_signature".into(),
            description: Some("A function signature extraction".into()),
            schema,
            strict: false,
        },
    });
    req.base.max_tokens = Some(512);

    let resp = send_native(&req);
    let text = first_text(&resp);

    let parsed: Value = serde_json::from_str(text)
        .unwrap_or_else(|_| panic!("content is not valid JSON: {text:?}"));

    assert!(
        parsed.get("function_name").is_some(),
        "expected 'function_name' field in schema response: {parsed:?}"
    );
    assert!(
        parsed.get("parameters").is_some(),
        "expected 'parameters' field in schema response: {parsed:?}"
    );
    assert!(
        parsed.get("return_type").is_some(),
        "expected 'return_type' field in schema response: {parsed:?}"
    );
}

// ── Tool use ──────────────────────────────────────────────────────────────────

/// Verify that qwen3-coder emits a `tool_calls` response when given a relevant
/// prompt and a matching function definition, and that it deserializes
/// correctly into the canonical `ToolCall` type.
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_tool_call() {
    use serde_json::from_str;

    let tool = ToolDefinition {
        r#type: ToolType::Function,
        function: FunctionDef {
            name: "search_files".into(),
            description: Some("Search source files for a pattern".into()),
            strict: false,
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Search pattern or keyword" },
                    "path": { "type": "string", "description": "Directory to search in" }
                },
                "required": ["pattern"]
            }),
        },
    };

    let req = OllamaChatRequest {
        base: {
            let mut r = no_think_request("Find all TODO comments in the src/ directory").base;
            r.tools = vec![tool];
            r.tool_choice = Some(ToolChoice::Mode(ToolChoiceMode::Required));
            r.max_tokens = Some(256);
            r
        },
        think: Some(false),
        options: Some(OllamaOptions {
            temperature: Some(0.0),
            ..Default::default()
        }),
        ..Default::default()
    };

    let resp = send_native(&req);
    let choice = &resp.choices[0];

    assert_eq!(
        choice.finish_reason,
        Some(FinishReason::ToolCalls),
        "expected finish_reason=tool_calls, got: {:?}",
        choice.finish_reason
    );

    let tool_calls = &choice.message.tool_calls;
    assert!(!tool_calls.is_empty(), "expected at least one tool call");

    let tc = &tool_calls[0];
    assert_eq!(tc.function.name, "search_files");

    // Arguments must be valid JSON containing "pattern".
    let args: Value = from_str(&tc.function.arguments).unwrap_or_else(|_| {
        panic!(
            "tool call arguments are not valid JSON: {:?}",
            tc.function.arguments
        )
    });
    assert!(
        args.get("pattern").is_some(),
        "expected 'pattern' in tool call arguments: {args:?}"
    );
}

// ── Streaming ─────────────────────────────────────────────────────────────────

/// Verify that SSE streaming works end-to-end:
///   1. The server emits valid `data: {...}` lines
///   2. Each chunk deserializes to `ChatStreamChunk`
///   3. `FromProviderStreamEvent for Ollama` passes them through unchanged
///   4. The concatenated content is non-empty
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn stream_basic() {
    let mut req = no_think_request("Count from 1 to 5, each number on its own line.");
    req.base.stream = Some(true);
    req.base.max_tokens = Some(64);

    let response = ureq::post(&chat_url())
        .set("Content-Type", "application/json")
        .send_json(&req)
        .expect("Ollama is not reachable — is `ollama serve` running?");

    let reader = BufReader::new(response.into_reader());
    let mut chunks: Vec<ChatStreamChunk> = Vec::new();
    let mut done = false;

    for line_result in reader.lines() {
        let line = line_result.expect("failed to read SSE line");
        match parse_sse_line(&line) {
            Some(SseEvent::Data(payload)) => {
                let chunk: ChatStreamChunk = serde_json::from_str(&payload).unwrap_or_else(|e| {
                    panic!("failed to parse chunk JSON: {e}\n  raw: {payload}")
                });
                // Validate FromProviderStreamEvent pass-through.
                let canonical = OllamaOpenAi::from_stream_event(chunk.clone().into())
                    .expect("from_stream_event failed");
                assert_eq!(canonical, Some(chunk.clone()));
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
    assert!(!chunks.is_empty(), "received no SSE chunks");

    // Concatenate content tokens.
    let content: String = chunks
        .iter()
        .flat_map(|c| &c.choices)
        .filter_map(|ch| ch.delta.content.as_deref())
        .collect();

    assert!(!content.is_empty(), "streamed content is empty");
    assert!(
        content.contains('1'),
        "expected at least '1' in streamed output, got: {content:?}"
    );
}

// ── Usage tokens ──────────────────────────────────────────────────────────────

/// Verify that Ollama includes token usage in the response and that it
/// deserializes correctly into `TokenUsage`.
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_token_usage() {
    let req = no_think_request("What is Rust?");
    let resp = send_native(&req);

    let usage = resp
        .usage
        .as_ref()
        .expect("expected usage field in response");
    assert!(
        usage.prompt_tokens > 0,
        "prompt_tokens should be > 0, got: {}",
        usage.prompt_tokens
    );
    assert!(
        usage.completion_tokens > 0,
        "completion_tokens should be > 0, got: {}",
        usage.completion_tokens
    );
    assert_eq!(
        usage.total_tokens,
        usage.prompt_tokens + usage.completion_tokens,
        "total_tokens should equal prompt + completion"
    );
}

// ── Extra field passthrough ───────────────────────────────────────────────────

/// Verify that unknown keys placed in `ChatRequest.extra` are forwarded to
/// Ollama without losing data (e.g. custom Ollama parameters not yet modeled
/// in `OllamaOptions`).
#[test]
#[ignore = "requires running Ollama with qwen3-coder:latest"]
fn completion_extra_field_passthrough() {
    let mut req = user_request("Say YES");
    // `think` lives in `extra` here; IntoProviderRequest should promote it.
    req.extra.insert("think".into(), json!(false));
    // An unknown key that Ollama silently ignores — should not cause an error.
    req.extra.insert("x_custom_tag".into(), json!("test"));

    let native = OllamaChat::into_provider_request(&req).unwrap();
    assert_eq!(
        native.think,
        Some(false),
        "think should be promoted from extra"
    );
    assert!(
        native.base.extra.contains_key("x_custom_tag"),
        "unknown extra key should be preserved in base.extra"
    );

    let resp = send_native(&native);
    let text = first_text(&resp);
    assert!(
        text.to_uppercase().contains("YES"),
        "expected 'YES' in reply, got: {text:?}"
    );
}

// Long-running stress workloads live in `benches/live_stress.rs` so the test
// suite keeps functional coverage separate from service-backed performance work.
