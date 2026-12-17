use std::fmt;

use serde::{Deserialize, Serialize};

/// Tool definition for function-calling capable APIs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    /// Tool kind recognized by the provider.
    pub r#type: ToolType,
    /// Function schema exposed to the model.
    pub function: FunctionDef,
}

/// Supported tool types.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ToolType {
    #[default]
    /// Function-calling tool.
    Function,
}

impl fmt::Display for ToolType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Function => f.write_str("function"),
        }
    }
}

/// Function schema for tool definitions.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FunctionDef {
    /// Function name exposed to the model.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Human-readable function description.
    pub description: Option<String>,
    /// JSON Schema for arguments.
    pub parameters: serde_json::Value,
    #[serde(default)]
    /// Whether the provider should enforce the schema strictly.
    pub strict: bool,
}

/// Tool invocation emitted by a model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    /// Provider-generated tool call identifier.
    pub id: String,
    /// Tool kind used for the invocation.
    pub r#type: ToolType,
    /// Function invocation payload.
    pub function: FunctionCall,
}

/// Function invocation payload.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    /// Function name selected by the model.
    pub name: String,
    /// JSON-encoded argument object.
    pub arguments: String,
}

/// Tool-choice configuration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum ToolChoice {
    /// One of "none", "auto", or "required".
    Mode(ToolChoiceMode),
    /// Force a specific function call.
    Specific {
        /// Tool kind to invoke.
        r#type: ToolType,
        /// Specific function to invoke.
        function: ToolChoiceFunction,
    },
}

/// Tool-choice mode values.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ToolChoiceMode {
    /// Disable tool use for the request.
    None,
    /// Let the model decide whether to call tools.
    Auto,
    /// Require the model to call at least one tool.
    Required,
}

impl fmt::Display for ToolChoiceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Auto => f.write_str("auto"),
            Self::Required => f.write_str("required"),
        }
    }
}

/// Tool function selector used by `ToolChoice::Specific`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolChoiceFunction {
    /// Name of the function the model must call.
    pub name: String,
}
