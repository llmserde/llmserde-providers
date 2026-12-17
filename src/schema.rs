//! Schema helpers for structured output, powered by `llmserde-jsonschema`.
//!
//! Available when the `schema` feature is enabled.

pub use llmserde_jsonschema::{
    gbnf_for, json_schema_for, normalize_for_constrained_output,
    normalize_for_constrained_output_with, GrammarEffect, GrammarError, GrammarIssue,
    GrammarIssueScope, GrammarMode, GrammarOutput, GrammarPreservation, NormalizeBudget,
    NormalizeError,
};

use crate::types::{ChatRequest, JsonSchemaSpec, ResponseFormat};

/// Build a [`ResponseFormat::JsonSchema`] for `T`.
///
/// Convenience wrapper that generates the JSON Schema via
/// [`llmserde_jsonschema::json_schema_for`] and wraps it in the canonical
/// [`ResponseFormat`] ready for any provider adapter.
/// This uses provider-oriented schema normalization, which may strengthen or
/// weaken the original constraints. `strict` asks the provider to enforce the
/// emitted schema; it does not prove equivalence to `T`'s original schema or
/// validate a returned instance. Keep the original schema for local validation.
pub fn structured_output_for<T: schemars::JsonSchema>(
    name: &str,
    description: Option<&str>,
    strict: bool,
) -> Result<ResponseFormat, NormalizeError> {
    let schema = json_schema_for::<T>();
    // Strict generation applies the documented provider-oriented approximation.
    // Refusal errors propagate; successful normalization is not equivalence.
    let schema = if strict {
        normalize_for_constrained_output(schema)?
    } else {
        schema
    };

    Ok(ResponseFormat::JsonSchema {
        json_schema: JsonSchemaSpec {
            name: name.to_owned(),
            description: description.map(ToOwned::to_owned),
            schema,
            strict,
        },
    })
}

/// Attach a legacy `guided_json` schema to [`ChatRequest::extra`].
///
/// Retained for backends that still accept this legacy parameter. vLLM removed
/// it in v0.12.0; current vLLM uses `response_format` or `structured_outputs.json`.
/// This helper does not select a server version or migrate the request.
/// See <https://docs.vllm.ai/en/stable/features/structured_outputs/>.
pub fn attach_guided_json(
    request: &mut ChatRequest,
) -> Result<Option<serde_json::Value>, NormalizeError> {
    let Some(schema) = response_schema(request) else {
        return Ok(None);
    };
    let schema = normalize_for_constrained_output(schema.clone())?;
    request
        .extra
        .insert("guided_json".to_string(), schema.clone());
    Ok(Some(schema))
}

/// Attach a grammar compiled from the request schema to [`ChatRequest::extra`].
///
/// The default field is the legacy `guided_grammar`. vLLM removed that parameter
/// in v0.12.0; its current nested `structured_outputs.grammar` control is not
/// populated by this helper. Check the backend's grammar dialect and support.
/// For a different top-level field, use [`attach_gbnf_grammar_as`]; that helper
/// does not construct nested `structured_outputs` objects either.
///
/// The caller explicitly selects exact translation or approximation. The result
/// retains grammar issues; only the grammar text is sent to the endpoint.
/// Guarantees concern the schema currently in `response_format`. If that schema
/// was previously normalized, exact compilation cannot restore its original
/// constraints. Retain the original application schema for local validation.
pub fn attach_guided_grammar(
    request: &mut ChatRequest,
    mode: GrammarMode,
) -> Result<Option<GrammarOutput>, GrammarError> {
    attach_gbnf_grammar_as(request, "guided_grammar", mode)
}

/// Attach a GBNF grammar compiled from the request schema under `field_name`.
pub fn attach_gbnf_grammar_as(
    request: &mut ChatRequest,
    field_name: &str,
    mode: GrammarMode,
) -> Result<Option<GrammarOutput>, GrammarError> {
    let Some(schema) = response_schema(request) else {
        return Ok(None);
    };
    let output = gbnf_for(schema, mode)?;
    request.extra.insert(
        field_name.to_string(),
        serde_json::Value::String(output.grammar.clone()),
    );
    Ok(Some(output))
}

fn response_schema(request: &ChatRequest) -> Option<&serde_json::Value> {
    match &request.response_format {
        Some(ResponseFormat::JsonSchema { json_schema }) => Some(&json_schema.schema),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use schemars::JsonSchema;

    #[derive(Debug, JsonSchema)]
    // The fields exist so `JsonSchema` derives a schema from them; nothing
    // reads them back.
    #[allow(dead_code)]
    struct Sentiment {
        label: String,
        confidence: f64,
    }

    #[test]
    fn structured_output_builds_response_format() {
        let format = structured_output_for::<Sentiment>("sentiment", Some("Classify"), true)
            .expect("schema normalizes");
        match format {
            ResponseFormat::JsonSchema { json_schema } => {
                assert_eq!(json_schema.name, "sentiment");
                assert!(json_schema.strict);
                assert!(json_schema.schema.is_object());
                assert_eq!(json_schema.schema["additionalProperties"], false);
                assert_eq!(
                    json_schema.schema["required"],
                    serde_json::json!(["confidence", "label"])
                );
            }
            _ => panic!("expected json schema response format"),
        }
    }

    #[test]
    fn attach_guided_json_adds_normalized_schema_extra() {
        let mut request = ChatRequest {
            response_format: Some(
                structured_output_for::<Sentiment>("sentiment", None, true)
                    .expect("schema normalizes"),
            ),
            ..ChatRequest::default()
        };

        let schema = attach_guided_json(&mut request).unwrap();

        let schema = schema.expect("guided_json attached");
        assert_eq!(request.extra.get("guided_json"), Some(&schema));
        assert_eq!(schema["additionalProperties"], false);
    }

    #[test]
    fn attach_guided_grammar_adds_gbnf_extra() {
        let mut request = ChatRequest {
            response_format: Some(
                structured_output_for::<Sentiment>("sentiment", None, true)
                    .expect("schema normalizes"),
            ),
            ..ChatRequest::default()
        };

        let grammar = attach_guided_grammar(&mut request, GrammarMode::Approximate)
            .unwrap()
            .unwrap();

        assert!(grammar.grammar.contains("root ::= space object-"));
        assert_eq!(
            request.extra.get("guided_grammar"),
            Some(&serde_json::Value::String(grammar.grammar))
        );
    }

    #[test]
    fn attach_guided_grammar_ignores_unstructured_requests() {
        let mut request = ChatRequest::default();

        assert!(attach_guided_grammar(&mut request, GrammarMode::Exact)
            .unwrap()
            .is_none());
        assert!(request.extra.is_empty());
    }

    #[test]
    fn exact_refusal_preserves_request_and_approximation_retains_issues() {
        let mut request = ChatRequest {
            response_format: Some(ResponseFormat::JsonSchema {
                json_schema: JsonSchemaSpec {
                    name: "bounded".into(),
                    description: None,
                    schema: serde_json::json!({"type":"integer", "minimum":0, "maximum":10}),
                    strict: true,
                },
            }),
            ..ChatRequest::default()
        };
        request
            .extra
            .insert("guided_grammar".into(), serde_json::json!("prior"));
        let before = serde_json::to_value(&request).unwrap();
        let error = attach_guided_grammar(&mut request, GrammarMode::Exact).unwrap_err();
        assert!(!error.issues.is_empty());
        assert_eq!(serde_json::to_value(&request).unwrap(), before);

        let output = attach_guided_grammar(&mut request, GrammarMode::Approximate)
            .unwrap()
            .unwrap();
        assert!(output
            .issues
            .iter()
            .any(|issue| issue.pointer == "/minimum"));
        assert!(output
            .issues
            .iter()
            .any(|issue| issue.pointer == "/maximum"));
        assert_eq!(request.extra["guided_grammar"], output.grammar);
        assert_eq!(
            request
                .response_format
                .as_ref()
                .map(|_| response_schema(&request).unwrap()),
            Some(&serde_json::json!({"type":"integer", "minimum":0, "maximum":10}))
        );
    }
}
