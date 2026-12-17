use serde::de::DeserializeOwned;
use serde::Serialize;
use thiserror::Error;

use crate::types::{ChatRequest, ChatResponse, ChatStreamChunk};

/// Convert a canonical request into a provider-native request.
///
/// Provider-specific passthrough values stored in [`ChatRequest::extra`] are
/// forwarded directly to the native request body via `#[serde(flatten)]`.
/// See each provider's documentation for supported passthrough keys.
pub trait IntoProviderRequest {
    /// Provider-native request body type.
    type Native: Serialize;

    /// Convert a canonical request into the provider's native request body.
    fn into_provider_request(request: &ChatRequest) -> Result<Self::Native, ConvertError>;

    /// Convert by taking ownership of the request.
    ///
    /// Pass-through providers (OpenAI, Mistral) override this to avoid
    /// cloning. The default implementation delegates to
    /// [`into_provider_request`](Self::into_provider_request).
    fn into_provider_request_owned(request: ChatRequest) -> Result<Self::Native, ConvertError> {
        Self::into_provider_request(&request)
    }
}

/// Convert a provider-native response into a canonical response.
pub trait FromProviderResponse: Sized {
    /// Provider-native response payload type.
    type Native: DeserializeOwned;

    /// Convert a provider response payload into a canonical chat response.
    fn from_provider_response(native: Self::Native) -> Result<ChatResponse, ConvertError>;
}

/// Convert a provider-native streaming event into a canonical stream chunk.
///
/// Providers emit SSE events in very different shapes — Anthropic uses a
/// state-machine of `message_start`, `content_block_delta`, etc., while
/// Google emits incremental `GoogleResponse` objects. This trait lets
/// callers unify all of them into [`ChatStreamChunk`].
///
/// This conversion is intentionally **single-event** and stateless. Providers
/// that emit full-so-far snapshots rather than true deltas may still need the
/// higher-level `stream::StreamDecoder` layer to normalize events into
/// canonical delta semantics across a whole stream.
///
/// `from_stream_event` returns `Ok(Some(chunk))` for data-bearing events,
/// `Ok(None)` for events that carry no user-visible content (e.g. pings),
/// and `Err` for deserialization or structural problems.
pub trait FromProviderStreamEvent: Sized {
    /// Provider-native streaming event type.
    type Event: DeserializeOwned;

    /// Convert one provider event into a canonical stream chunk.
    fn from_stream_event(event: Self::Event) -> Result<Option<ChatStreamChunk>, ConvertError>;

    /// Whether conversion needs the original parsed event for native metadata.
    fn captures_native_stream_event() -> bool {
        false
    }

    /// Stateful conversion with bounded protocol identity context.
    /// The default preserves the stateless adapter behavior.
    fn from_stream_event_with_state(
        event: Self::Event,
        _raw: Option<&serde_json::Value>,
        _state: &mut StreamConversionState,
    ) -> Result<Option<crate::types::ChatStreamChunk>, ConvertError> {
        Self::from_stream_event(event)
    }

    /// Whether a native event terminates this protocol's stream.
    fn is_terminal_event(_event: &Self::Event) -> bool {
        false
    }

    /// Whether the protocol uses OpenAI's `[DONE]` sentinel.
    fn uses_done_marker() -> bool {
        true
    }

    /// Whether EOF is normal once every observed choice has a finish reason.
    /// Gemini uses this contract instead of a separate stream terminator.
    fn finishes_at_eof() -> bool {
        false
    }

    /// Whether this provider's text fields carry increments or full snapshots.
    ///
    /// This is a documented property of each provider's streaming contract, so
    /// it must be declared rather than guessed. Defaults to
    /// [`StreamTextSemantics::Delta`], which is both the common case and the
    /// safe one: treating a genuine delta as a snapshot silently discards
    /// repeated text.
    fn text_semantics() -> StreamTextSemantics {
        StreamTextSemantics::Delta
    }

    /// Whether argument deltas require an earlier identified tool-call start.
    /// Anthropic content blocks open before their input JSON deltas.
    fn requires_tool_call_start() -> bool {
        false
    }

    /// Whether this provider streams tool calls in fragments or whole.
    ///
    /// Defaults to [`StreamToolCallSemantics::Fragmented`], the OpenAI shape
    /// the canonical delta types were modelled on.
    fn tool_call_semantics() -> StreamToolCallSemantics {
        StreamToolCallSemantics::Fragmented
    }
}

/// How a provider's streaming tool calls arrive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamToolCallSemantics {
    /// Tool calls arrive in fragments keyed by `index`: the name in one event,
    /// the JSON arguments a few characters at a time in later ones. OpenAI,
    /// OpenAI-compatible gateways, Mistral, llama.cpp and Anthropic stream
    /// this way, and `index` identifies the call across the whole stream.
    Fragmented,
    /// Each event carries whole tool calls, and `index` is only a position
    /// within *that* event. Ollama's native `/api/chat` does this: one NDJSON
    /// line holds complete `{"function": {"name", "arguments"}}` objects.
    ///
    /// Merging these by index would concatenate the arguments of two unrelated
    /// calls that each happened to arrive first in their own event, so the
    /// decoder renumbers them onto a stream-wide sequence instead.
    Complete,
}

/// How a provider's streaming text fields accumulate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamTextSemantics {
    /// Each event carries only the new text. Concatenate.
    ///
    /// OpenAI and OpenAI-compatible gateways, Anthropic, Mistral, Ollama and
    /// llama.cpp all behave this way.
    Delta,
    /// Each event carries the full text so far. Difference against the
    /// previous snapshot to recover the increment.
    Snapshot,
}

/// Provider endpoint metadata.
pub trait ProviderMeta {
    /// Whether this Chat codec can build closed requests for the selected
    /// surface, including requests with no controls. Implementors opt in
    /// independently of the fields returned by [`Self::supported_controls`].
    fn serves_surface(_surface: crate::wire_controls::WireSurface) -> bool {
        false
    }

    /// Controls this codec can express on the explicitly selected destination.
    /// The built-in markers describe Chat or Messages codecs and all return
    /// an empty slice for `WireSurface::OpenAiResponses`. The native Responses
    /// family has its own request type and endpoint. Query
    /// [`WireSurface::OpenAiResponses.supported_controls()`](crate::wire_controls::WireSurface::supported_controls)
    /// for that surface. It reports the root `store` field.
    fn supported_controls(
        _surface: crate::wire_controls::WireSurface,
    ) -> &'static [crate::wire_controls::WireControl] {
        &[]
    }

    /// Default provider base URL.
    fn default_base_url() -> &'static str;
    /// Path for chat completions/messages endpoint.
    fn chat_completions_path() -> &'static str;
    /// Additional required headers, excluding authorization.
    fn extra_headers() -> Vec<(&'static str, &'static str)> {
        Vec::new()
    }
    /// HTTP content type for request bodies.
    fn content_type() -> &'static str {
        "application/json"
    }
}

/// Errors during canonical/provider conversion.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ConvertError {
    /// A field has an invalid type or conflicts with another representation.
    #[error("invalid field {field}: {reason}")]
    InvalidField {
        /// Structural field path, without generated output contents.
        field: Box<str>,
        /// Explanation of the violated conversion contract.
        reason: Box<str>,
    },
    /// The canonical request uses a feature the provider cannot express.
    #[error("unsupported feature for this provider: {feature}")]
    UnsupportedFeature {
        /// Name of the unsupported canonical feature.
        feature: Box<str>,
    },
    /// A required canonical field was absent during conversion.
    #[error("missing required field: {field}")]
    MissingField {
        /// Name of the missing field.
        field: Box<str>,
    },
    /// Provider JSON could not be deserialized into the native type.
    #[error("deserialization error: {0}")]
    DeserializeError(#[from] serde_json::Error),
    /// The provider reported a failure inside an otherwise-successful response.
    ///
    /// Providers that commit an HTTP 200 before generation starts — Ollama
    /// most visibly — report a runner crash or a model that failed to load as
    /// a payload on the stream rather than as a transport error.
    #[error("provider reported an error: {message}")]
    ProviderError {
        /// Provider diagnostic; adapters may prefix the error type and bound its length.
        message: Box<str>,
    },
}

/// Bounded protocol classification state; generated content is not retained here.
#[derive(Debug, Default)]
pub struct StreamConversionState {
    #[cfg(feature = "google")]
    pub(crate) google_tool_count: u32,
    #[cfg(feature = "ollama")]
    pub(crate) ollama_tool_count: u32,
    #[cfg(feature = "anthropic")]
    pub(crate) blocks: std::collections::BTreeMap<u32, (StreamBlockKind, bool)>,
}

#[cfg(feature = "anthropic")]
#[derive(Debug, Clone, Copy)]
pub(crate) enum StreamBlockKind {
    CallerTool,
    ServerTool,
    Other,
}
