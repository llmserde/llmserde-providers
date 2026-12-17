//! Alias policy opted into only by adapters whose wire contract uses `reasoning`.
//! This is not a default for arbitrary OpenAI-shaped backends.
use crate::convert::ConvertError;
use serde_json::{Map, Value};

/// Resolve synonyms without concatenating or exposing model output in errors.
pub(super) fn resolve_reasoning(
    canonical: &mut Option<String>,
    extra: &Map<String, Value>,
    field: &'static str,
) -> Result<(), ConvertError> {
    for name in ["reasoning", "reasoning_content"] {
        let Some(value) = extra.get(name).filter(|value| !value.is_null()) else {
            continue;
        };
        let text = value.as_str().ok_or_else(|| ConvertError::InvalidField {
            field: field.into(),
            reason: "reasoning must be a string or null".into(),
        })?;
        match canonical {
            Some(existing) if existing != text => {
                return Err(ConvertError::InvalidField {
                    field: field.into(),
                    reason: "reasoning and reasoning_content contain conflicting values".into(),
                });
            }
            Some(_) => {}
            None => *canonical = Some(text.to_owned()),
        }
    }
    Ok(())
}
