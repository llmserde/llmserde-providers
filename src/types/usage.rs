use serde::{Deserialize, Serialize};

/// Provider-agnostic token usage metrics.
///
/// `#[non_exhaustive]`: providers keep adding usage counters (cache reads,
/// reasoning tokens, audio tokens). Unknown fields already land in [`extra`],
/// and reserving the right to promote them to named fields keeps that from
/// being a breaking change. Construct with [`TokenUsage::new`] or
/// [`TokenUsage::default`].
///
/// [`extra`]: TokenUsage::extra
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct TokenUsage {
    /// Number of tokens consumed by the prompt.
    pub prompt_tokens: u32,
    /// Number of tokens generated in the completion.
    pub completion_tokens: u32,
    /// Total number of tokens billed for the request.
    pub total_tokens: u32,
    /// Provider-specific usage details.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl TokenUsage {
    /// Build usage metrics from the three counters every provider reports.
    ///
    /// Provider-specific counters are left empty; add them to [`extra`]
    /// afterwards.
    ///
    /// [`extra`]: TokenUsage::extra
    #[must_use]
    pub fn new(prompt_tokens: u32, completion_tokens: u32, total_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            extra: serde_json::Map::new(),
        }
    }
}
