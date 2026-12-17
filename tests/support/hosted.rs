use llmserde_providers::types::{ChatResponse, Content, FinishReason, Message, Role};

// Successful HTTP and valid-looking text alone cannot qualify a deployment.
fn completed(response: &ChatResponse, reason: FinishReason) -> Option<&Message> {
    let [choice] = response.choices.as_slice() else {
        return None;
    };
    let message = &choice.message;
    if choice.index != 0
        || choice.finish_reason.as_ref() != Some(&reason)
        || message.role != Role::Assistant
        || response.extra.get("error").is_some_and(|v| !v.is_null())
        || choice.extra.get("error").is_some_and(|v| !v.is_null())
        || message.extra.get("refusal").is_some_and(|v| !v.is_null())
    {
        return None;
    }
    Some(message)
}

pub(super) fn valid_structured_reply(response: &ChatResponse, backend: &str) -> bool {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Expected {
        backend: String,
        status: String,
    }
    let Some(message) = completed(response, FinishReason::Stop) else {
        return false;
    };
    let Content::Text(text) = &message.content else {
        return false;
    };
    message.tool_calls.is_empty()
        && text.trim_start().starts_with('{')
        && serde_json::from_str::<Expected>(text)
            .is_ok_and(|value| value.backend == backend && value.status == "ok")
}

pub(super) fn valid_tool_reply(response: &ChatResponse) -> bool {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Search {
        pattern: String,
        path: String,
    }
    let Some(message) = completed(response, FinishReason::ToolCalls) else {
        return false;
    };
    let [call] = message.tool_calls.as_slice() else {
        return false;
    };
    !call.id.trim().is_empty()
        && call.function.name == "search_code"
        && call.function.arguments.trim_start().starts_with('{')
        && serde_json::from_str::<Search>(&call.function.arguments).is_ok_and(|args| {
            args.pattern == "TODO" && matches!(args.path.as_str(), "src" | "src/")
        })
}
