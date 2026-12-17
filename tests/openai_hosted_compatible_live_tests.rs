//! Live smoke tests for hosted OpenAI-compatible gateways.
//!
//! Only the ignored deployment tests make HTTP requests.
//!
//! Expected configuration:
//!
//! - OpenRouter: `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`
//! - Groq: `GROQ_API_KEY`, `GROQ_MODEL`
//! - xAI: `XAI_API_KEY`, `XAI_MODEL`
//! - Together AI: `TOGETHER_API_KEY`, `TOGETHER_MODEL`
//! - Cohere compatibility API: `COHERE_API_KEY`, `COHERE_MODEL`
//!
//! Run with:
//!
//! ```sh
//! cargo test --features openai --test openai_hosted_compatible_live_tests -- --include-ignored
//! ```

#[path = "support/hosted.rs"]
mod hosted;
use hosted::{valid_structured_reply, valid_tool_reply};

use llmserde_providers::convert::{FromProviderResponse, IntoProviderRequest, ProviderMeta};
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::{
    ChatRequest, ChatResponse, Content, FunctionDef, Message, ResponseFormat, Role, ToolChoice,
    ToolChoiceMode, ToolDefinition, ToolType,
};
use serde_json::{json, Value};

const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
const GROQ_BASE_URL: &str = "https://api.groq.com/openai/v1";
const XAI_BASE_URL: &str = "https://api.x.ai/v1";
const TOGETHER_BASE_URL: &str = "https://api.together.ai/v1";
const COHERE_BASE_URL: &str = "https://api.cohere.ai/compatibility/v1";

struct HostedTarget {
    label: &'static str,
    api_key_env: &'static str,
    base_url_env: &'static str,
    default_base_url: &'static str,
    model_env: &'static str,
    headers: fn(&str) -> Vec<(String, String)>,
}

struct ConfiguredHostedTarget {
    label: &'static str,
    base_url: String,
    model: String,
    headers: Vec<(String, String)>,
}

const OPENROUTER_TARGET: HostedTarget = HostedTarget {
    label: "openrouter",
    api_key_env: "OPENROUTER_API_KEY",
    base_url_env: "OPENROUTER_BASE_URL",
    default_base_url: OPENROUTER_BASE_URL,
    model_env: "OPENROUTER_MODEL",
    headers: openrouter_headers,
};

const GROQ_TARGET: HostedTarget = HostedTarget {
    label: "groq",
    api_key_env: "GROQ_API_KEY",
    base_url_env: "GROQ_BASE_URL",
    default_base_url: GROQ_BASE_URL,
    model_env: "GROQ_MODEL",
    headers: bearer_headers,
};

const XAI_TARGET: HostedTarget = HostedTarget {
    label: "xai",
    api_key_env: "XAI_API_KEY",
    base_url_env: "XAI_BASE_URL",
    default_base_url: XAI_BASE_URL,
    model_env: "XAI_MODEL",
    headers: bearer_headers,
};

const TOGETHER_TARGET: HostedTarget = HostedTarget {
    label: "together",
    api_key_env: "TOGETHER_API_KEY",
    base_url_env: "TOGETHER_BASE_URL",
    default_base_url: TOGETHER_BASE_URL,
    model_env: "TOGETHER_MODEL",
    headers: bearer_headers,
};

const COHERE_TARGET: HostedTarget = HostedTarget {
    label: "cohere",
    api_key_env: "COHERE_API_KEY",
    base_url_env: "COHERE_BASE_URL",
    default_base_url: COHERE_BASE_URL,
    model_env: "COHERE_MODEL",
    headers: bearer_headers,
};

fn openai_chat_url(base_url: &str) -> String {
    format!("{base_url}{}", OpenAi::chat_completions_path())
}

fn set_headers(mut request: ureq::Request, headers: &[(String, String)]) -> ureq::Request {
    for (name, value) in headers {
        request = request.set(name, value);
    }
    request
}

fn maybe_skip_for_env(label: &str, key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(value) if !value.trim().is_empty() => Some(value),
        _ => {
            eprintln!("skipping {label}: required env var `{key}` is not set");
            None
        }
    }
}

fn configure_gateway(mut request: ChatRequest, backend: &str) -> ChatRequest {
    match backend {
        "openrouter" => {
            request
                .extra
                .insert("provider".into(), json!({"require_parameters":true}));
        }
        "groq" | "xai" => {
            if backend == "groq" {
                request.temperature = None;
            }
            if let Some(cap) = request.max_tokens.take() {
                request
                    .extra
                    .insert("max_completion_tokens".into(), json!(cap));
            }
        }
        "cohere" => request.tool_choice = None,
        _ => {}
    }
    request
}

fn structured_request(model: &str, backend: &str) -> ChatRequest {
    configure_gateway(ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(format!(
                "Return a JSON object with exactly two fields: backend=\"{backend}\" and status=\"ok\"."
            )),
            ..Message::default()
        }],
        temperature: Some(0.0),
        max_tokens: Some(256),
        response_format: Some(ResponseFormat::JsonObject),
        ..ChatRequest::default()
    }, backend)
}

fn tool_request(model: &str, backend: &str) -> ChatRequest {
    configure_gateway(ChatRequest {
        model: model.to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text(
                "Use the search_code tool to look for TODO comments under src/. Return only the tool call."
                    .to_owned(),
            ),
            ..Message::default()
        }],
        max_tokens: Some(256),
        tools: vec![search_code_tool()],
        tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Required)),
        ..ChatRequest::default()
    }, backend)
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

fn send_openai(
    base_url: &str,
    headers: &[(String, String)],
    request: &ChatRequest,
) -> ChatResponse {
    let native = OpenAi::into_provider_request(request).unwrap();
    let response =
        ureq::post(&openai_chat_url(base_url)).set("Content-Type", OpenAi::content_type());
    let raw: Value = set_headers(response, headers)
        .send_json(&native)
        .expect("OpenAI-compatible gateway is not reachable")
        .into_json()
        .expect("failed to deserialize JSON body");

    let typed: <OpenAi as FromProviderResponse>::Native =
        serde_json::from_value(raw).expect("valid OpenAI-compatible response");
    OpenAi::from_provider_response(typed).expect("from_provider_response failed")
}

fn configured_target(
    test_name: &str,
    target: &'static HostedTarget,
) -> Option<ConfiguredHostedTarget> {
    let api_key = maybe_skip_for_env(test_name, target.api_key_env)?;
    Some(ConfiguredHostedTarget {
        label: target.label,
        base_url: std::env::var(target.base_url_env)
            .unwrap_or_else(|_| target.default_base_url.to_owned()),
        model: std::env::var(target.model_env)
            .ok()
            .filter(|model| !model.trim().is_empty())
            .unwrap_or_else(|| panic!("Set {} to a currently available model", target.model_env)),
        headers: (target.headers)(&api_key),
    })
}

fn run_structured_output_smoke(test_name: &str, target: &'static HostedTarget) {
    let Some(target) = configured_target(test_name, target) else {
        return;
    };
    let response = send_openai(
        &target.base_url,
        &target.headers,
        &structured_request(&target.model, target.label),
    );
    assert!(
        valid_structured_reply(&response, target.label),
        "expected one complete, unrefused JSON object matching the request"
    );
}

fn run_tool_call_smoke(test_name: &str, target: &'static HostedTarget) {
    let Some(target) = configured_target(test_name, target) else {
        return;
    };
    let response = send_openai(
        &target.base_url,
        &target.headers,
        &tool_request(&target.model, target.label),
    );
    assert!(
        valid_tool_reply(&response),
        "expected one completed search_code call with valid arguments"
    );
}

fn openrouter_headers(api_key: &str) -> Vec<(String, String)> {
    let mut headers = vec![("Authorization".to_owned(), format!("Bearer {api_key}"))];
    if let Ok(value) = std::env::var("OPENROUTER_HTTP_REFERER") {
        if !value.trim().is_empty() {
            headers.push(("HTTP-Referer".to_owned(), value));
        }
    }
    if let Ok(value) = std::env::var("OPENROUTER_X_TITLE") {
        if !value.trim().is_empty() {
            headers.push(("X-OpenRouter-Title".to_owned(), value));
        }
    }
    headers
}

fn bearer_headers(api_key: &str) -> Vec<(String, String)> {
    vec![("Authorization".to_owned(), format!("Bearer {api_key}"))]
}

#[test]
#[ignore = "requires OPENROUTER_API_KEY and billable OpenRouter access"]
fn openrouter_structured_output_smoke() {
    run_structured_output_smoke("openrouter_structured_output_smoke", &OPENROUTER_TARGET);
}

#[test]
#[ignore = "requires OPENROUTER_API_KEY and a tool-capable OpenRouter model"]
fn openrouter_tool_call_smoke() {
    run_tool_call_smoke("openrouter_tool_call_smoke", &OPENROUTER_TARGET);
}

#[test]
#[ignore = "requires GROQ_API_KEY and billable Groq access"]
fn groq_structured_output_smoke() {
    run_structured_output_smoke("groq_structured_output_smoke", &GROQ_TARGET);
}

#[test]
#[ignore = "requires GROQ_API_KEY and a tool-capable Groq model"]
fn groq_tool_call_smoke() {
    run_tool_call_smoke("groq_tool_call_smoke", &GROQ_TARGET);
}

#[test]
#[ignore = "requires XAI_API_KEY and billable xAI access"]
fn xai_structured_output_smoke() {
    run_structured_output_smoke("xai_structured_output_smoke", &XAI_TARGET);
}

#[test]
#[ignore = "requires XAI_API_KEY and a tool-capable xAI model"]
fn xai_tool_call_smoke() {
    run_tool_call_smoke("xai_tool_call_smoke", &XAI_TARGET);
}

#[test]
#[ignore = "requires TOGETHER_API_KEY and billable Together access"]
fn together_structured_output_smoke() {
    run_structured_output_smoke("together_structured_output_smoke", &TOGETHER_TARGET);
}

#[test]
#[ignore = "requires TOGETHER_API_KEY and a tool-capable Together model"]
fn together_tool_call_smoke() {
    run_tool_call_smoke("together_tool_call_smoke", &TOGETHER_TARGET);
}

#[test]
#[ignore = "requires COHERE_API_KEY and billable Cohere compatibility access"]
fn cohere_structured_output_smoke() {
    run_structured_output_smoke("cohere_structured_output_smoke", &COHERE_TARGET);
}

#[test]
#[ignore = "requires COHERE_API_KEY and a tool-capable Cohere compatibility model"]
fn cohere_tool_call_smoke() {
    run_tool_call_smoke("cohere_tool_call_smoke", &COHERE_TARGET);
}

#[test]
fn hosted_request_fields_match_the_selected_gateway() {
    for target in [
        GROQ_TARGET,
        XAI_TARGET,
        COHERE_TARGET,
        OPENROUTER_TARGET,
        TOGETHER_TARGET,
    ] {
        let backend = target.label;
        for req in [
            structured_request("fixture", backend),
            tool_request("fixture", backend),
        ] {
            let body = serde_json::to_value(OpenAi::into_provider_request(&req).unwrap()).unwrap();
            let modern = matches!(backend, "groq" | "xai");
            assert_eq!(body.get("max_completion_tokens").is_some(), modern);
            assert_eq!(body.get("max_tokens").is_some(), !modern);
            assert_eq!(
                body.get("tool_choice").is_some(),
                !req.tools.is_empty() && backend != "cohere"
            );
            if backend == "openrouter" {
                assert_eq!(body["provider"]["require_parameters"], true);
            } else {
                assert!(body.get("provider").is_none());
            }
        }
    }
}
