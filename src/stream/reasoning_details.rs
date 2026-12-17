//! OpenRouter Chat's ordered `delta.reasoning_details` blocks for one choice.
//! <https://openrouter.ai/docs/guides/best-practices/reasoning-tokens>
//! <https://github.com/OpenRouterTeam/ai-sdk-provider/issues/519>

use serde_json::{Map, Value};

#[derive(Clone, Debug, Default)]
pub(super) enum ReasoningDetails {
    #[default]
    Missing,
    // An explicit [] is meaningful even when no reasoning text was returned.
    Present(Vec<Value>),
    Invalid,
}

impl ReasoningDetails {
    pub(super) fn observe(&mut self, value: &Value) {
        if value.is_null() || matches!(self, Self::Invalid) {
            return;
        }
        let Some(items) = value.as_array() else {
            *self = Self::Invalid;
            return;
        };
        if matches!(self, Self::Missing) {
            *self = Self::Present(Vec::new());
        }
        if let Self::Present(blocks) = self {
            for item in items {
                if !append(blocks, item) {
                    // A partial sequence cannot safely stand in for the original.
                    *self = Self::Invalid;
                    return;
                }
            }
        }
    }
}

fn append(blocks: &mut Vec<Value>, item: &Value) -> bool {
    let Some(detail) = item.as_object() else {
        return false;
    };
    let Some(kind) = item["type"].as_str().filter(|s| !s.is_empty()) else {
        return false;
    };
    let string_or_null = |v: &Value| v.is_string() || v.is_null();
    if !string_or_null(&item["id"])
        || !string_or_null(&item["format"])
        || detail.get("index").is_some_and(|v| !v.is_u64())
    {
        return false;
    }

    // Some upstreams restart index at zero on every chunk. Keep wire order
    // and never use a provider index as an allocation size or a unique key.
    let fragment = match kind {
        "reasoning.text" if string_or_null(&item["text"]) && string_or_null(&item["signature"]) => {
            Some("text")
        }
        "reasoning.summary" if item["summary"].is_string() => Some("summary"),
        "reasoning.text" | "reasoning.summary" => return false,
        "reasoning.encrypted" if !item["data"].is_string() => return false,
        // Encrypted and future block types remain independent opaque objects.
        _ => None,
    };
    if let (Some(field), Some(Value::Object(last))) = (fragment, blocks.last_mut()) {
        if merge(last, detail, field) {
            return true;
        }
    }
    blocks.push(item.clone());
    true
}

fn merge(last: &mut Map<String, Value>, detail: &Map<String, Value>, field: &str) -> bool {
    // A signature closes its block. Distinct IDs, indices, formats or
    // conflicting extension fields must not be collapsed into one block.
    let filled = |key: &str, value: &Value| {
        !(value.is_null() || (key == "signature" && value.as_str() == Some("")))
    };
    if last
        .get("signature")
        .is_some_and(|v| filled("signature", v))
        || detail.iter().any(|(key, value)| {
            key != field
                && filled(key, value)
                && last
                    .get(key)
                    .is_some_and(|old| filled(key, old) && old != value)
        })
    {
        return false;
    }
    for (key, value) in detail {
        if key == field {
            if let (Some(Value::String(text)), Some(delta)) = (last.get_mut(key), value.as_str()) {
                text.push_str(delta);
                continue;
            }
        }
        // IDs, formats and signatures can first appear in a later frame.
        if last.get(key).is_none_or(|old| !filled(key, old)) {
            last.insert(key.clone(), value.clone());
        }
    }
    true
}
