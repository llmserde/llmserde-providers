use serde::{Deserialize, Serialize};

use crate::types::message::Message;
use crate::types::tool::{ToolChoice, ToolDefinition};

/// Provider-agnostic chat completion request.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChatRequest {
    /// Model identifier understood by the target provider.
    pub model: String,
    /// Ordered conversation messages to send to the model.
    pub messages: Vec<Message>,

    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sampling temperature.
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Nucleus sampling threshold.
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Maximum number of tokens the model may generate.
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Sequences that should terminate generation when emitted.
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Whether the provider should stream incremental output.
    pub stream: Option<bool>,

    /// Structured output settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    /// Tool use definitions.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tool-choice policy applied to the request.
    pub tool_choice: Option<ToolChoice>,

    /// Provider-specific passthrough values.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for ChatRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            messages: Vec::new(),
            temperature: None,
            top_p: None,
            max_tokens: None,
            stop: None,
            stream: None,
            response_format: None,
            tools: Vec::new(),
            tool_choice: None,
            extra: serde_json::Map::new(),
        }
    }
}

/// Response format constraints for provider APIs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResponseFormat {
    /// Plain text output with no structured constraints.
    Text,
    /// Any valid JSON object. Extended forms such as Cohere's
    /// `{"type":"json_object","schema":{...}}` decode as [`Self::Other`].
    #[serde(deserialize_with = "decode_plain_json_object")]
    JsonObject,
    /// JSON output constrained by the supplied schema.
    JsonSchema {
        /// Structured output schema descriptor.
        json_schema: JsonSchemaSpec,
    },
    /// A response format this crate does not model, kept verbatim.
    ///
    /// The doc comment here used to say "deserialized without data loss" and
    /// then, two lines later, that the value "is discarded on
    /// deserialization". The second sentence was the true one: `#[serde(other)]`
    /// matched on the tag and dropped the object, so re-encoding produced
    /// `{"type":"other"}`. Keeping the original value makes the first sentence
    /// true instead.
    #[serde(untagged)]
    Other(serde_json::Value),
}

// Serde normally ignores extra keys on a unit variant. Only accept the empty
// payload after removing the tag so the untagged fallback keeps any extensions.
fn decode_plain_json_object<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Plain {}

    Plain::deserialize(deserializer).map(|_| ())
}

/// JSON schema descriptor for structured output.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct JsonSchemaSpec {
    /// Provider-visible schema name.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Human-readable description of the schema.
    pub description: Option<String>,
    /// JSON Schema document.
    pub schema: serde_json::Value,
    #[serde(default)]
    /// Whether the provider should reject outputs that do not exactly match.
    pub strict: bool,
}
