//! The request side of `POST /v1/responses`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::wire_controls::{invalid, WireControls, WireSurface};
use crate::ConvertError;

/// A request to `POST /v1/responses`.
///
/// The modelled fields are the ones with semantics this crate can state. The
/// rest of the endpoint's surface — `tools`, `tool_choice`, `reasoning`,
/// `include`, `conversation`, `background`, `truncation`, `prompt_cache_key`
/// and the others — is reachable through [`extra`], which is flattened onto the
/// body verbatim.
///
/// That is a deliberate floor rather than a finished ceiling. Modelling
/// `tools` here would mean modelling OpenAI's built-in tool catalogue, which
/// changes on OpenAI's schedule and would put this crate permanently behind it.
/// A passthrough that is honest about being a passthrough ages better than a
/// typed surface that is quietly out of date.
///
/// [`extra`]: ResponseRequest::extra
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ResponseRequest {
    /// Model identifier.
    pub model: String,
    /// The input. A bare string is a user message; an array is a list of input
    /// items. Kept as [`Value`] because the item vocabulary is the same
    /// open-ended one the output uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    /// System/developer instruction. Separate from `input`, and not prepended
    /// to it: on a `previous_response_id` turn, `instructions` from the earlier
    /// response are not carried over, which is the whole reason it is its own
    /// field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Text and structured-output configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<ResponseTextConfig>,
    /// Cap on generated tokens. Note the name: `max_output_tokens`, not
    /// `max_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Sampling temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Nucleus sampling threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Whether to stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Optional root boolean `store`. Omission never satisfies a wire control
    /// requirement for this field. See the [Responses create reference](https://developers.openai.com/api/reference/resources/responses/methods/create)
    /// (retrieved 2026-11-21).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Continue from an earlier response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Everything else, flattened onto the body verbatim.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[cfg_attr(docsrs, doc(cfg(feature = "openai-responses")))]
impl WireSurface {
    /// Apply controls to a native Responses request, serialize it directly to
    /// bytes and check that buffer. A supplied `model_pin` must match the
    /// decoded identifier exactly. Requires [`Self::OpenAiResponses`] even
    /// with empty controls.
    pub fn checked_response_body(
        self,
        native: ResponseRequest,
        controls: WireControls,
        model_pin: Option<&str>,
    ) -> Result<Vec<u8>, ConvertError> {
        let controlled = self.with_response_controls(native, controls)?;
        self.checked_bytes(&controlled, controls, model_pin)
    }

    /// Express controls on a native Responses request for the selected surface.
    /// Requires [`Self::OpenAiResponses`] even with empty controls.
    /// Requesting `store` refuses a conflicting typed value or any `store` key
    /// in `extra`. After edits, serialize directly to bytes and use
    /// [`Self::check_request`] or [`Self::check_request_for_model`].
    /// An intermediate JSON value can erase duplicate flattened members.
    pub fn with_response_controls(
        self,
        mut native: ResponseRequest,
        controls: WireControls,
    ) -> Result<ResponseRequest, ConvertError> {
        controls.ensure_supported(match self {
            Self::OpenAiResponses => self.supported_controls(),
            _ => &[],
        })?;
        if self != Self::OpenAiResponses {
            return Err(ConvertError::UnsupportedFeature {
                feature: "checked Responses body".into(),
            });
        }
        if let Some(store) = controls.store {
            if native.extra.contains_key("store") {
                return Err(invalid("store", "control also present in extra"));
            }
            if native.store.is_some_and(|existing| existing != store) {
                return Err(invalid("store", "conflicting control"));
            }
            native.store = Some(store);
        }
        Ok(native)
    }
}

impl ResponseRequest {
    /// A request carrying one text input.
    #[must_use]
    pub fn new(model: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            input: Some(Value::String(input.into())),
            ..Self::default()
        }
    }

    /// Set the instruction.
    #[must_use]
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Ask for output conforming to a JSON Schema.
    #[must_use]
    pub fn with_json_schema(
        mut self,
        name: impl Into<String>,
        schema: Value,
        strict: bool,
    ) -> Self {
        self.text = Some(ResponseTextConfig {
            format: Some(TextFormat::JsonSchema {
                name: name.into(),
                schema,
                strict: Some(strict),
                description: None,
            }),
            extra: Map::new(),
        });
        self
    }
}

/// `text` on a request or response.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ResponseTextConfig {
    /// How the output should be shaped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<TextFormat>,
    /// Anything else, e.g. `verbosity`.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The `text.format` discriminant.
///
/// Note that this is Responses' spelling of structured output. Chat Completions
/// spells the same intent `response_format`, and Anthropic spells it
/// `output_config.format`. They are three names for one idea and are not
/// unified here, because unifying them across protocol families is exactly the
/// abstraction this crate has not yet earned.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TextFormat {
    /// Ordinary text.
    Text,
    /// Any syntactically valid JSON. No schema is enforced, so a model can
    /// still answer with valid JSON of the wrong shape.
    JsonObject,
    /// JSON conforming to a schema.
    JsonSchema {
        /// Schema name.
        name: String,
        /// The schema itself.
        schema: Value,
        /// Whether the provider must enforce the schema rather than treat it as
        /// a hint. `Some(true)` is the one that makes the guarantee.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
        /// Optional description passed to the model.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    /// A format this crate does not model, preserved verbatim.
    #[serde(untagged)]
    Unknown(Value),
}
