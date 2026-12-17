use std::fmt;

use serde::{Deserialize, Serialize};

use crate::types::tool::ToolCall;

/// Canonical chat message used across providers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Message {
    /// Logical speaker associated with the message.
    pub role: Role,
    /// Text or multimodal payload carried by the message.
    ///
    /// Absent and explicit null content both decode to [`Content::None`].
    /// Tool-only and reasoning-only replies may omit this field. Canonical
    /// serialization emits null in either case; capture the original payload
    /// separately when field presence matters. Malformed content is still an error.
    #[serde(default)]
    pub content: Content,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional participant name for providers that support named messages.
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    /// Tool calls emitted by assistant messages.
    pub tool_calls: Vec<ToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Tool call identifier echoed by tool result messages.
    pub tool_call_id: Option<String>,
    /// Extended thinking / reasoning output emitted by models like
    /// Claude 3.7 Sonnet and OpenAI o1/o3 before their main response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Provider-specific cache control hints (e.g. Anthropic `cache_control`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    /// Provider fields with no canonical equivalent, preserved verbatim.
    ///
    /// See `PROVIDER_MAINTENANCE.md`: the vendor canary reports what each
    /// provider has added, and this map is why an unmodelled addition is
    /// invisible-but-present rather than lost.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for Message {
    fn default() -> Self {
        Self {
            role: Role::User,
            content: Content::Text(String::new()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
            cache_control: None,
            extra: serde_json::Map::new(),
        }
    }
}

/// Cache control hints for prompt caching.
///
/// Used by Anthropic's prompt caching API (`cache_control: { type: "ephemeral" }`)
/// and similar mechanisms in other providers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CacheControl {
    /// Cache this block for the duration of the request session.
    Ephemeral,
}

/// Message role.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Role {
    /// System instruction message.
    System,
    /// OpenAI o-series models use `developer` in place of `system`.
    Developer,
    #[default]
    /// End-user message.
    User,
    /// Model-authored assistant message.
    Assistant,
    /// Tool result message.
    Tool,
    /// A role with no canonical equivalent, preserved verbatim.
    ///
    /// Without this a provider adding a role failed the whole response decode:
    /// one unrecognised string and a complete, otherwise-valid message was
    /// unreadable. OpenAI added `developer` after `system`, so the vocabulary
    /// does grow. Same treatment as [`FinishReason::Other`], for the same
    /// reason.
    ///
    /// [`FinishReason::Other`]: crate::types::FinishReason::Other
    #[serde(untagged)]
    Other(String),
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::System => f.write_str("system"),
            Self::Developer => f.write_str("developer"),
            Self::User => f.write_str("user"),
            Self::Assistant => f.write_str("assistant"),
            Self::Tool => f.write_str("tool"),
            Self::Other(role) => f.write_str(role),
        }
    }
}

/// Message content (plain text or multimodal parts).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Content {
    /// Plain text.
    Text(String),
    /// Structured content parts (e.g., text + images).
    Parts(Vec<ContentPart>),
    /// Absent content (`null`, or an omitted message content field on the wire).
    ///
    /// OpenAI-compatible assistant messages that carry only `tool_calls` send
    /// `"content": null`, which is valid per the official response model. This
    /// variant preserves that distinction instead of rejecting the response or
    /// silently coercing it to an empty string.
    #[default]
    None,
}

impl fmt::Display for Content {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => Ok(()),
            Self::Text(text) => f.write_str(text),
            Self::Parts(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        f.write_str("\n")?;
                    }
                    match part {
                        ContentPart::Text { text } => f.write_str(text)?,
                        ContentPart::ImageUrl { image_url } => {
                            write!(f, "[image: {}]", image_url.url)?;
                        }
                        ContentPart::InputAudio { input_audio } => {
                            write!(f, "[audio: {}]", input_audio.format)?;
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

impl From<String> for Content {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&str> for Content {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}

impl From<Vec<ContentPart>> for Content {
    fn from(parts: Vec<ContentPart>) -> Self {
        Self::Parts(parts)
    }
}

/// Content part for multimodal requests.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContentPart {
    /// Plain text content part.
    Text {
        /// Text payload for this content part.
        text: String,
    },
    /// Image content part referenced by URL or data URI.
    ImageUrl {
        /// Image URL payload.
        image_url: ImageUrl,
    },
    /// Audio input (OpenAI Realtime / multimodal).
    InputAudio {
        /// Inline audio payload.
        input_audio: InputAudio,
    },
}

/// Image URL content part details.
///
/// The `url` field may contain either a standard HTTPS URL or a
/// [data URI](https://developer.mozilla.org/en-US/docs/Web/HTTP/Basics_of_HTTP/Data_URLs)
/// of the form `data:<media_type>;base64,<data>`. Use [`ImageUrl::parse_data_uri`]
/// to extract the media type and raw base64 payload when converting to providers
/// that require inline base64 (Anthropic, Google Gemini).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ImageUrl {
    /// HTTPS URL or `data:` URI containing the image payload.
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Provider hint that controls image fidelity and token budget.
    pub detail: Option<ImageDetail>,
}

impl ImageUrl {
    /// If `url` is a `data:` URI, return `(media_type, base64_data)`.
    ///
    /// Returns `None` for:
    /// - Regular HTTP(S) URLs (no `data:` prefix)
    /// - Malformed data URIs missing the `;base64,` marker
    /// - Data URIs that are syntactically valid but have no trailing payload
    ///
    /// An empty media-type string (e.g. `data:;base64,…`) is returned as `("", data)`,
    /// not as `None`.
    ///
    /// ```
    /// use llmserde_providers::types::ImageUrl;
    ///
    /// let img = ImageUrl {
    ///     url: "data:image/png;base64,iVBORw0KGgo=".to_owned(),
    ///     detail: None,
    /// };
    /// let (mime, data) = img.parse_data_uri().unwrap();
    /// assert_eq!(mime, "image/png");
    /// assert_eq!(data, "iVBORw0KGgo=");
    /// ```
    pub fn parse_data_uri(&self) -> Option<(&str, &str)> {
        let rest = self.url.strip_prefix("data:")?;
        let semi = rest.find(';')?;
        let media_type = &rest[..semi];
        let after_semi = &rest[semi + 1..];
        let data = after_semi.strip_prefix("base64,")?;
        Some((media_type, data))
    }
}

/// Audio input for multimodal requests (OpenAI Realtime API etc.).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct InputAudio {
    /// Base64-encoded audio data.
    pub data: String,
    /// Audio format, e.g. `"wav"`, `"mp3"`, `"pcm16"`.
    pub format: String,
}

/// Image detail hint.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ImageDetail {
    #[default]
    /// Let the provider choose the appropriate fidelity.
    Auto,
    /// Prefer a lower-detail image representation.
    Low,
    /// Prefer a higher-detail image representation.
    High,
}

impl fmt::Display for ImageDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Low => f.write_str("low"),
            Self::High => f.write_str("high"),
        }
    }
}
