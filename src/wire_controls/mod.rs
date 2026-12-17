//! Typed controls and a closed check of a serialized native request.
//!
//! Select the surface from the intended destination. The shared OpenAI Chat
//! codec alone cannot distinguish hosted OpenAI, OpenRouter and other servers.
//! [`WireSurface::checked_chat_body`] and `WireSurface::checked_response_body`
//! apply the controls, serialize the native request, and return the exact bytes
//! that passed the check. Send that buffer to the configured endpoint.
//! The closed check does not interpret the meaning of a model identifier on any
//! surface. The deployment pins it with [`WireSurface::check_request_for_model`]
//! or the checked builder's `model_pin`.
//!
//! With no requirements, the check establishes only the closed request shape.
//! A control may be omitted or have any well-typed value. A present control
//! without a requirement is checked only for type.
//!
//! ```
//! # #[cfg(feature = "openai")] {
//! use llmserde_providers::{IntoProviderRequest, providers::openai::OpenAi, types::{ChatRequest, Message}};
//! use llmserde_providers::wire_controls::{WireControls, WireSurface};
//!
//! let surface = WireSurface::OpenAiChat;
//! let required = WireControls::default().with_store(false);
//! let native = OpenAi::into_provider_request_owned(ChatRequest {
//!     model: "gpt-4o".into(),
//!     messages: vec![Message { content: "Hello".into(), ..Default::default() }],
//!     ..Default::default()
//! })?;
//! let body = surface.checked_chat_body::<OpenAi>(&native, required, Some("gpt-4o"))?;
//! // Send this same buffer to the bound endpoint.
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The lower-level `with_chat_controls` and `with_response_controls` builders
//! allow further edits. Serialize their final output directly to bytes and run
//! `check_request` or `check_request_for_model` on that buffer. Flattened extras
//! can introduce duplicate members, and a round trip through `serde_json::Value`
//! can erase evidence of a duplicate before the check. The Chat builder refuses
//! existing root control members before exposing its serialization.
//!
//! # Request allowlist
//!
//! Every object below is closed except the two schema payload positions. The
//! check reads the serialized members regardless of their origin in typed
//! fields, flattened extras or a catch-all enum variant.
//!
//! | Root member | Surfaces | Reason for admission |
//! |---|---|---|
//! | `model` | All three | Required, 1–128 decoded bytes. OpenRouter Chat requires `author/slug`, each segment matching ASCII `[a-z0-9]+([._-][a-z0-9]+)*`, with author distinct from `openrouter`. Hosted OpenAI accepts visible ASCII (`0x21..=0x7E`) except `"`, `\`, `?`, `#` and `%`. |
//! | `temperature` | All three | Numeric sampling parameter. |
//! | `top_p` | All three | Numeric nucleus sampling parameter. |
//! | `stream` | All three | Boolean response framing selection. |
//! | `messages` | Both Chat | Required array of closed transcript messages. |
//! | `max_tokens` | Both Chat | Chat output token cap. |
//! | `stop` | Both Chat | Array of text stop sequences. |
//! | `response_format` | Both Chat | Typed output format envelope. |
//! | `tools` | Both Chat | Array of caller function declarations. |
//! | `tool_choice` | Both Chat | Typed mode or named caller function. |
//! | `input` | Responses | Required inline string. Item arrays can carry references or continuations. |
//! | `instructions` | Responses | Inline instruction string. |
//! | `text` | Responses | Closed output format configuration. |
//! | `max_output_tokens` | Responses | Responses output token cap. |
//! | `store` | Hosted OpenAI Chat and Responses | Documented boolean control. |
//! | `provider` | OpenRouter Chat | Object containing the two documented controls below. |
//!
//! | Nested member | Reason for admission |
//! |---|---|
//! | `provider.data_collection` | Typed `allow` or `deny` value. |
//! | `provider.zdr` | Boolean routing field. |
//! | `messages[].role` | Known speaker role. |
//! | `messages[].content` | Inline text, text parts, or null for an assistant function call. |
//! | `content[].type` | Selects the text part. |
//! | `content[].text` | Inline part payload. |
//! | `messages[].name` | Transcript participant name. |
//! | `messages[].tool_calls` | Array of caller function invocations in history. |
//! | `messages[].tool_call_id` | Matches a result to a transcript call. |
//! | `tool_calls[].id` | Transcript call identifier. |
//! | `tools[].type`, `tool_calls[].type`, `tool_choice.type` | Selects a function. |
//! | `tools[].function`, `tool_calls[].function`, `tool_choice.function` | Closed declaration, invocation or selector. |
//! | `function.name` | Caller function identifier. |
//! | `function.description` | Inline declaration description. |
//! | `function.parameters` | Argument schema payload in a declaration. |
//! | `function.strict` | Boolean schema setting in a declaration. |
//! | `function.arguments` | Inline argument string in an invocation. |
//! | `text.format` | Typed Responses output format. |
//! | `format.type` | Selects text, JSON object or JSON Schema in either format envelope. |
//! | `response_format.json_schema` | Chat's nested schema descriptor. Responses puts its descriptor directly in `text.format`. |
//! | Descriptor `name` | Schema identifier. |
//! | Descriptor `description` | Inline schema description. |
//! | Descriptor `schema` | Output schema payload. |
//! | Descriptor `strict` | Boolean schema setting. |
//!
//! This closes `ChatRequest.extra`, `Message.extra`, `ResponseRequest.extra`
//! and `ResponseTextConfig.extra`. The Chat tool, function, selector and call
//! envelopes have no extra maps in these types. Extra members supplied in
//! their place on the wire are refused too. `ResponseFormat::Other` and
//! `TextFormat::Unknown` must still match a listed format exactly.
//! `ResponseRequest.input` accepts only the string form of its open JSON value.
//! Image/audio parts, cache hints, opaque history, Responses tools and
//! `previous_response_id` are outside this allowlist.
//!
//! `FunctionDef.parameters` and the Chat/Responses output `schema` are
//! embedded schema documents (objects or booleans). Their member names belong
//! to the schema author. Only JSON syntax, duplicate names and resource limits
//! are checked inside them. Schema references are never resolved. Text,
//! arguments and schema contents receive no content review. The client binds
//! the surface and model to the actual destination and owns the URL, headers
//! and bytes sent on each attempt.

mod check;
mod json;

use std::io::{self, Write};

use serde::Serialize;

use crate::{ConvertError, IntoProviderRequest, ProviderMeta};

/// The intended wire destination, independent of the codec used to reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WireSurface {
    /// Hosted OpenAI Chat Completions.
    OpenAiChat,
    /// Hosted OpenAI Responses.
    OpenAiResponses,
    /// OpenRouter Chat Completions.
    OpenRouterChat,
    /// Any other destination, including an unspecified compatible server.
    Other,
}

/// A field that a destination can express.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WireControl {
    /// Root `store`.
    Store,
    /// `provider.data_collection`.
    DataCollection,
    /// `provider.zdr`.
    Zdr,
}

// Both expansions use the same variants. An enum edit that misses this list
// leaves the match non-exhaustive and fails even in a library-only build.
macro_rules! wire_inventory {
    ($ty:ident { $($variant:ident),+ }) => {
        impl $ty {
            /// All variants modelled by this version of the crate.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];
        }
        const _: fn($ty) = |value| match value {
            $($ty::$variant => ()),+
        };
    };
}

wire_inventory!(WireSurface {
    OpenAiChat,
    OpenAiResponses,
    OpenRouterChat,
    Other
});
wire_inventory!(WireControl {
    Store,
    DataCollection,
    Zdr
});

/// Documented string values of OpenRouter's `provider.data_collection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum DataCollection {
    /// Wire value `"allow"`.
    Allow,
    /// Wire value `"deny"`.
    Deny,
}

impl TryFrom<String> for DataCollection {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "allow" => Ok(Self::Allow),
            "deny" => Ok(Self::Deny),
            _ => Err("unknown data_collection value"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
struct ProviderPreferences {
    #[serde(skip_serializing_if = "Option::is_none")]
    data_collection: Option<DataCollection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    zdr: Option<bool>,
}

/// Explicit values to express or require. The default requires no fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WireControls {
    pub(crate) store: Option<bool>,
    provider: ProviderPreferences,
}

impl WireControls {
    /// Set the required root `store` boolean.
    #[must_use]
    pub fn with_store(mut self, value: bool) -> Self {
        self.store = Some(value);
        self
    }

    /// Set the required `provider.data_collection` string.
    #[must_use]
    pub fn with_data_collection(mut self, value: DataCollection) -> Self {
        self.provider.data_collection = Some(value);
        self
    }

    /// Set the required `provider.zdr` boolean.
    #[must_use]
    pub fn with_zdr(mut self, value: bool) -> Self {
        self.provider.zdr = Some(value);
        self
    }

    pub(crate) fn ensure_supported(self, supported: &[WireControl]) -> Result<(), ConvertError> {
        for (control, present, path) in [
            (WireControl::Store, self.store.is_some(), "store"),
            (
                WireControl::DataCollection,
                self.provider.data_collection.is_some(),
                "provider.data_collection",
            ),
            (
                WireControl::Zdr,
                self.provider.zdr.is_some(),
                "provider.zdr",
            ),
        ] {
            if present && !supported.contains(&control) {
                return Err(ConvertError::UnsupportedFeature {
                    feature: path.into(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct BodyWriter {
    bytes: Vec<u8>,
    exceeded: bool,
}

impl Write for BodyWriter {
    fn write(&mut self, chunk: &[u8]) -> io::Result<usize> {
        if chunk.len() > json::MAX_BYTES - self.bytes.len() {
            #[cfg(test)]
            tests::BUFFERED_AT_OVERFLOW.set(Some(self.bytes.len()));
            self.exceeded = true;
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        self.bytes.extend_from_slice(chunk);
        Ok(chunk.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn serialize_body(native: &impl Serialize) -> Result<Vec<u8>, ConvertError> {
    let mut writer = BodyWriter::default();
    let result = serde_json::to_writer(&mut writer, native);
    if writer.exceeded {
        return Err(invalid("body", "byte limit exceeded"));
    }
    result.map_err(|_| invalid("body", "serialization failed"))?;
    Ok(writer.bytes)
}

impl WireSurface {
    /// Explicit control fields modelled by this crate on this destination.
    /// The body checker works independently of the Cargo features that enable
    /// the native codecs.
    ///
    /// OpenAI lists `store` for [Chat](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
    /// and [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create).
    /// OpenRouter lists both provider fields in its
    /// [routing guide](https://openrouter.ai/docs/guides/routing/provider-selection.md)
    /// and documents `zdr` in its [ZDR guide](https://openrouter.ai/docs/guides/features/zdr.md).
    /// Its [OpenAPI ChatRequest](https://openrouter.ai/openapi.json) omits root
    /// `store`. All five sources retrieved 2026-11-21.
    #[must_use]
    pub fn supported_controls(self) -> &'static [WireControl] {
        match self {
            Self::OpenAiChat | Self::OpenAiResponses => &[WireControl::Store],
            Self::OpenRouterChat => &[WireControl::DataCollection, WireControl::Zdr],
            Self::Other => &[],
        }
    }

    /// Apply controls to a native Chat request, serialize it directly to bytes
    /// and check that buffer. A supplied `model_pin` must match the decoded
    /// identifier exactly. Serialization errors omit the native content.
    /// The codec must serve the selected Chat surface even with empty controls.
    pub fn checked_chat_body<P: IntoProviderRequest + ProviderMeta>(
        self,
        native: &P::Native,
        controls: WireControls,
        model_pin: Option<&str>,
    ) -> Result<Vec<u8>, ConvertError> {
        let controlled = self.chat_fields::<P>(native, controls)?;
        self.checked_bytes(&controlled, controls, model_pin)
    }

    pub(crate) fn checked_bytes(
        self,
        native: &impl Serialize,
        controls: WireControls,
        model_pin: Option<&str>,
    ) -> Result<Vec<u8>, ConvertError> {
        let body = serialize_body(native)?;
        check::request(self, &body, controls, model_pin)?;
        Ok(body)
    }

    /// Express controls alongside the native Chat fields. The codec must
    /// declare the selected Chat surface via [`ProviderMeta::serves_surface`],
    /// even with empty controls. Both the surface and the codec must support
    /// each requested control. When applying controls, the builder checks the
    /// native serialization (up to 1 MiB) for an existing root control key,
    /// including a null or equal value. Other flattened extras
    /// can produce duplicate members. After edits, serialize directly to bytes
    /// and use [`Self::check_request`] or [`Self::check_request_for_model`].
    /// An intermediate JSON value can silently discard one of the members.
    pub fn with_chat_controls<P: IntoProviderRequest + ProviderMeta>(
        self,
        native: &P::Native,
        controls: WireControls,
    ) -> Result<impl Serialize + '_, ConvertError> {
        let fields = self.chat_fields::<P>(native, controls)?;
        let key = if controls.store.is_some() {
            "store"
        } else if controls.provider != ProviderPreferences::default() {
            "provider"
        } else {
            return Ok(fields);
        };
        // A third-party codec's Native is only constrained by Serialize.
        // Inspect its actual root names, including anything flattened there.
        let bytes = serialize_body(native)?;
        let members: std::collections::BTreeMap<String, serde::de::IgnoredAny> =
            serde_json::from_slice(&bytes).map_err(|_| invalid("body", "expected object"))?;
        if members.contains_key(key) {
            return Err(invalid(key, "control already present in native request"));
        }
        Ok(fields)
    }

    fn chat_fields<P: IntoProviderRequest + ProviderMeta>(
        self,
        native: &P::Native,
        controls: WireControls,
    ) -> Result<impl Serialize + '_, ConvertError> {
        #[derive(Serialize)]
        struct Body<'a, T> {
            // Visit the typed provider first so a flattened provider is diagnosed
            // as a duplicate before reading any of its routing preferences.
            #[serde(skip_serializing_if = "Option::is_none")]
            provider: Option<ProviderPreferences>,
            #[serde(flatten)]
            native: &'a T,
            #[serde(skip_serializing_if = "Option::is_none")]
            store: Option<bool>,
        }

        controls.ensure_supported(self.supported_controls())?;
        controls.ensure_supported(P::supported_controls(self))?;
        if !matches!(self, Self::OpenAiChat | Self::OpenRouterChat) || !P::serves_surface(self) {
            return Err(ConvertError::UnsupportedFeature {
                feature: "checked Chat body".into(),
            });
        }
        Ok(Body {
            native,
            store: controls.store,
            provider: (controls.provider != ProviderPreferences::default())
                .then_some(controls.provider),
        })
    }

    /// Check one final JSON body against the [module allowlist](crate::wire_controls).
    /// With no requirements, the check establishes only the closed request
    /// shape. A control may be omitted or have any well-typed value. A present
    /// control without a requirement is checked only for type. A required
    /// control must have its exact value. Omission never satisfies a requirement.
    ///
    /// The decoded `model` must be 1–128 bytes. On OpenRouter Chat the check requires
    /// exactly `author/slug`, with both segments matching ASCII
    /// `[a-z0-9]+([._-][a-z0-9]+)*` and the author distinct from `openrouter`.
    /// On hosted OpenAI it accepts visible ASCII (`0x21..=0x7E`) except
    /// `"`, `\`, `?`, `#` and `%`. The deployment pins an exact identifier with
    /// [`Self::check_request_for_model`].
    ///
    /// Refuses unsupported surfaces even with no requirements. Duplicate
    /// names anywhere and trailing data cause refusal. The upper bounds are
    /// 1 MiB, 64 nested containers and 65,536 JSON values. A number consumes
    /// one value at any precision. Schema numbers follow the unified
    /// `serde_json` number range.
    pub fn check_request(self, body: &[u8], required: WireControls) -> Result<(), ConvertError> {
        check::request(self, body, required, None)
    }

    /// Apply [`Self::check_request`] and require the decoded `model` string
    /// to equal `expected_model` exactly on the selected surface. The caller
    /// supplies the identifier from its destination binding. Errors omit both
    /// identifiers.
    pub fn check_request_for_model(
        self,
        body: &[u8],
        required: WireControls,
        expected_model: &str,
    ) -> Result<(), ConvertError> {
        check::request(self, body, required, Some(expected_model))
    }
}

pub(crate) fn invalid(field: &'static str, reason: &'static str) -> ConvertError {
    ConvertError::InvalidField {
        field: field.into(),
        reason: reason.into(),
    }
}

fn missing(field: &'static str) -> ConvertError {
    ConvertError::MissingField {
        field: field.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        pub(super) static BUFFERED_AT_OVERFLOW: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    #[cfg(any(feature = "openai", feature = "openai-responses"))]
    fn assert_writer_overflow(result: Result<Vec<u8>, ConvertError>) {
        assert!(
            matches!(result, Err(ConvertError::InvalidField {field, reason})
            if &*field == "body" && &*reason == "byte limit exceeded")
        );
        let buffered = BUFFERED_AT_OVERFLOW
            .take()
            .expect("builder must stop in the writer");
        assert!(buffered <= json::MAX_BYTES);
    }

    #[test]
    fn writer_rejects_the_first_overflowing_chunk_before_buffering_it() {
        let mut writer = BodyWriter::default();
        writer.write_all(&vec![0; json::MAX_BYTES - 1]).unwrap();
        assert!(writer.write_all(&[1, 2]).is_err());
        assert_eq!(writer.bytes.len(), json::MAX_BYTES - 1);

        let mut exact = BodyWriter::default();
        exact.write_all(&vec![0; json::MAX_BYTES]).unwrap();
        assert!(exact.write_all(&[1]).is_err());
        assert_eq!(exact.bytes.len(), json::MAX_BYTES);
    }
    #[cfg(feature = "openai")]
    #[test]
    fn checked_chat_stops_at_the_encoded_byte_limit() {
        use crate::{
            providers::openai::OpenAi,
            types::{ChatRequest, Message},
        };
        let request = ChatRequest {
            model: "m".into(),
            messages: vec![Message {
                content: "x".repeat(1024 * 1024).into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let native = OpenAi::into_provider_request_owned(request).unwrap();
        assert_writer_overflow(WireSurface::OpenAiChat.checked_chat_body::<OpenAi>(
            &native,
            WireControls::default().with_store(false),
            None,
        ));
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn checked_responses_stops_at_the_encoded_byte_limit() {
        use crate::responses::ResponseRequest;
        let native = ResponseRequest::new("m", "x".repeat(1024 * 1024));
        assert_writer_overflow(WireSurface::OpenAiResponses.checked_response_body(
            native,
            WireControls::default().with_store(false),
            None,
        ));
    }
}
