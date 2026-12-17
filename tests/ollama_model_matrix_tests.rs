//! Additional ignored Ollama schema/live tests for non-qwen model families.
//!
//! These tests expand structured-output coverage beyond the qwen3 baseline in
//! `ollama_live_tests.rs`. Long-running stress workloads for each local
//! provider and provider/model pairing live in `benches/live_stress.rs`.
//! These tests only run when the corresponding models are installed locally.
//!
//! Optional environment overrides:
//!
//! - `OLLAMA_MISTRAL_MODEL` (default `mistral:latest`)
//! - `OLLAMA_DEVSTRAL_MODEL` (default `devstral:latest`)
//! - `OLLAMA_DEEPSEEK_CODER_MODEL` (default `deepseek-coder-v2:latest`)
//! - `OLLAMA_GEMMA_MODEL` (default `gemma3:latest`, override to `gemma4:*` if that is your local tag)
//!
//! Run with:
//!
//! ```sh
//! cargo test --features "all-providers" --test ollama_model_matrix_tests -- --include-ignored --nocapture
//! ```

use llmserde::parse_llm_json;
use llmserde_providers::convert::{FromProviderResponse, IntoProviderRequest};
use llmserde_providers::providers::ollama::{
    OllamaChat, OllamaChatRequest, OllamaOpenAi, OllamaOptions,
};
use llmserde_providers::types::{
    ChatRequest, ChatResponse, Content, JsonSchemaSpec, Message, ResponseFormat, Role,
};
use serde_json::{json, Value};

const BASE_URL: &str = "http://localhost:11434";
const DEFAULT_MISTRAL_MODEL: &str = "mistral:latest";
const DEFAULT_DEVSTRAL_MODEL: &str = "devstral:latest";
const DEFAULT_DEEPSEEK_CODER_MODEL: &str = "deepseek-coder-v2:latest";
const DEFAULT_GEMMA_MODEL: &str = "gemma3:latest";

fn chat_url() -> String {
    format!("{BASE_URL}/v1/chat/completions")
}

fn tags_url() -> String {
    format!("{BASE_URL}/api/tags")
}

fn mistral_model() -> String {
    std::env::var("OLLAMA_MISTRAL_MODEL").unwrap_or_else(|_| DEFAULT_MISTRAL_MODEL.to_owned())
}

fn devstral_model() -> String {
    std::env::var("OLLAMA_DEVSTRAL_MODEL").unwrap_or_else(|_| DEFAULT_DEVSTRAL_MODEL.to_owned())
}

fn deepseek_coder_model() -> String {
    std::env::var("OLLAMA_DEEPSEEK_CODER_MODEL")
        .unwrap_or_else(|_| DEFAULT_DEEPSEEK_CODER_MODEL.to_owned())
}

fn gemma_model() -> String {
    std::env::var("OLLAMA_GEMMA_MODEL").unwrap_or_else(|_| DEFAULT_GEMMA_MODEL.to_owned())
}

fn model_available(model: &str) -> bool {
    let Ok(response) = ureq::get(&tags_url()).call() else {
        return false;
    };
    let Ok(body) = response.into_json::<Value>() else {
        return false;
    };
    body["models"]
        .as_array()
        .map(|models| {
            models
                .iter()
                .filter_map(|entry| entry["name"].as_str())
                .any(|name| name == model)
        })
        .unwrap_or(false)
}

fn skip_if_model_missing(label: &str, model: &str) -> bool {
    if model_available(model) {
        return false;
    }
    eprintln!("skipping {label}: Ollama model `{model}` is not installed");
    true
}

fn json_schema_request_for_model(
    model: &str,
    prompt: &str,
    schema_name: &str,
    schema: Value,
    max_tokens: u32,
) -> OllamaChatRequest {
    let base = ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(prompt.to_owned()),
            ..Message::default()
        }],
        max_tokens: Some(max_tokens),
        response_format: Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: schema_name.to_owned(),
                description: None,
                schema,
                strict: false,
            },
        }),
        ..ChatRequest::default()
    };

    let mut native = OllamaChat::into_provider_request(&base).unwrap();
    native.options = Some(OllamaOptions {
        temperature: Some(0.1),
        num_ctx: Some(4096),
        ..OllamaOptions::default()
    });
    native
}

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

fn first_text(response: &ChatResponse) -> &str {
    match &response.choices[0].message.content {
        Content::Text(text) => text,
        other => panic!("expected text content, got: {other:?}"),
    }
}

fn code_review_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "overall": { "type": "string" },
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "severity": { "type": "string" },
                        "description": { "type": "string" }
                    },
                    "required": ["severity", "description"]
                }
            },
            "strengths": {
                "type": "array",
                "items": { "type": "string" }
            }
        },
        "required": ["overall", "issues", "strengths"]
    })
}

fn migration_plan_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source": { "type": "string" },
            "target": { "type": "string" },
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "description": { "type": "string" }
                    },
                    "required": ["title", "description"]
                }
            },
            "risks": {
                "type": "array",
                "items": { "type": "string" }
            }
        },
        "required": ["source", "target", "steps", "risks"]
    })
}

fn bug_analysis_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "root_cause": { "type": "string" },
            "affected_area": { "type": "string" },
            "repro_steps": {
                "type": "array",
                "items": { "type": "string" }
            },
            "fix_suggestion": { "type": "string" }
        },
        "required": ["root_cause", "affected_area", "repro_steps", "fix_suggestion"]
    })
}

fn architecture_summary_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "system_summary": { "type": "string" },
            "components": {
                "type": "array",
                "items": { "type": "string" }
            },
            "data_flow": {
                "type": "array",
                "items": { "type": "string" }
            },
            "risks": {
                "type": "array",
                "items": { "type": "string" }
            }
        },
        "required": ["system_summary", "components", "data_flow", "risks"]
    })
}

#[test]
#[ignore = "requires running Ollama with mistral:latest or OLLAMA_MISTRAL_MODEL"]
fn schema_mistral_code_review() {
    let model = mistral_model();
    if skip_if_model_missing("schema_mistral_code_review", &model) {
        return;
    }

    let req = json_schema_request_for_model(
        &model,
        "Review this Rust function and return a structured code review:\n\
         ```rust\n\
         fn average(values: &[i32]) -> i32 {\n\
             let total: i32 = values.iter().sum();\n\
             total / values.len() as i32\n\
         }\n\
         ```",
        "code_review",
        code_review_schema(),
        512,
    );

    let response = send_native(&req);
    let parsed: Value = parse_llm_json(first_text(&response)).expect("valid JSON response");
    assert!(
        parsed.get("overall").is_some(),
        "missing overall field: {parsed:?}"
    );
    assert!(
        parsed.get("issues").is_some(),
        "missing issues field: {parsed:?}"
    );
    assert!(
        parsed.get("strengths").is_some(),
        "missing strengths field: {parsed:?}"
    );
}

#[test]
#[ignore = "requires running Ollama with devstral:latest or OLLAMA_DEVSTRAL_MODEL"]
fn schema_devstral_migration_plan() {
    let model = devstral_model();
    if skip_if_model_missing("schema_devstral_migration_plan", &model) {
        return;
    }

    let req = json_schema_request_for_model(
        &model,
        "Create a migration plan for moving a Flask API with SQLAlchemy and Redis to Axum.",
        "migration_plan",
        migration_plan_schema(),
        768,
    );

    let response = send_native(&req);
    let parsed: Value = parse_llm_json(first_text(&response)).expect("valid JSON response");
    assert!(
        parsed.get("source").is_some(),
        "missing source field: {parsed:?}"
    );
    assert!(
        parsed.get("target").is_some(),
        "missing target field: {parsed:?}"
    );
    assert!(
        parsed.get("steps").is_some(),
        "missing steps field: {parsed:?}"
    );
    assert!(
        parsed.get("risks").is_some(),
        "missing risks field: {parsed:?}"
    );
}

#[test]
#[ignore = "requires running Ollama with deepseek-coder-v2:latest or OLLAMA_DEEPSEEK_CODER_MODEL"]
fn schema_deepseek_coder_bug_analysis() {
    let model = deepseek_coder_model();
    if skip_if_model_missing("schema_deepseek_coder_bug_analysis", &model) {
        return;
    }

    let req = json_schema_request_for_model(
        &model,
        "Analyze this Rust bug and return a structured bug report: subtracting 1 from a user-provided u32 panics in debug builds when the value is 0.",
        "bug_analysis",
        bug_analysis_schema(),
        640,
    );

    let response = send_native(&req);
    let parsed: Value = parse_llm_json(first_text(&response)).expect("valid JSON response");
    assert!(
        parsed.get("root_cause").is_some(),
        "missing root_cause field: {parsed:?}"
    );
    assert!(
        parsed.get("affected_area").is_some(),
        "missing affected_area field: {parsed:?}"
    );
    assert!(
        parsed.get("repro_steps").is_some(),
        "missing repro_steps field: {parsed:?}"
    );
    assert!(
        parsed.get("fix_suggestion").is_some(),
        "missing fix_suggestion field: {parsed:?}"
    );
}

#[test]
#[ignore = "requires running Ollama with gemma3:latest, gemma4:* or OLLAMA_GEMMA_MODEL"]
fn schema_gemma_architecture_summary() {
    let model = gemma_model();
    if skip_if_model_missing("schema_gemma_architecture_summary", &model) {
        return;
    }

    let req = json_schema_request_for_model(
        &model,
        "Summarize the architecture of a Rust service that exposes an Axum HTTP API, writes jobs to Redis, consumes them in background workers, and persists metadata to Postgres.",
        "architecture_summary",
        architecture_summary_schema(),
        640,
    );

    let response = send_native(&req);
    let parsed: Value = parse_llm_json(first_text(&response)).expect("valid JSON response");
    assert!(
        parsed.get("system_summary").is_some(),
        "missing system_summary field: {parsed:?}"
    );
    assert!(
        parsed.get("components").is_some(),
        "missing components field: {parsed:?}"
    );
    assert!(
        parsed.get("data_flow").is_some(),
        "missing data_flow field: {parsed:?}"
    );
    assert!(
        parsed.get("risks").is_some(),
        "missing risks field: {parsed:?}"
    );
}
