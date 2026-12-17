#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
//! # llmserde-providers
//!
//! Provider adapters and canonical chat transport types for
//! [`llmserde`](https://docs.rs/llmserde).
//!
//! This crate owns:
//!
//! - **Canonical types** — `ChatRequest`, `ChatResponse`, `ChatStreamChunk`,
//!   `Message`, `ToolCall`, and friends.
//! - **Conversion traits** — `IntoProviderRequest`, `FromProviderResponse`,
//!   `FromProviderStreamEvent`, `ProviderMeta`.
//! - **Streaming utilities** — `GenericStreamDecoder`, `StreamDecoder`,
//!   `StreamAccumulator`.
//! - **Provider adapters** — OpenAI, Anthropic, Google Gemini, Mistral,
//!   Ollama, llama.cpp, and vLLM (feature-gated).
//! - **The Responses protocol family** — `responses`, OpenAI's `/v1/responses`
//!   surface, modelled separately from chat completions because it is a
//!   different protocol rather than a different spelling of the same one.
//!
//! This crate intentionally does **not** own HTTP transport, auth, retry
//! orchestration, transcript repair, or UI-specific stream state.
//!
//! ## Quick start
//!
//! ```rust
//! use llmserde_providers::convert::IntoProviderRequest;
//! use llmserde_providers::providers::openai::OpenAi;
//! use llmserde_providers::types::{ChatRequest, Content, Message, Role};
//!
//! let request = ChatRequest {
//!     model: "gpt-4o-mini".into(),
//!     messages: vec![Message {
//!         role: Role::User,
//!         content: Content::Text("ping".into()),
//!         ..Default::default()
//!     }],
//!     ..Default::default()
//! };
//!
//! // `into_provider_request` returns the provider's *native* type, distinct
//! // from the canonical one even where the wire shape is identical, so the
//! // direction of travel is visible in the signature.
//! let native = OpenAi::into_provider_request(&request).unwrap();
//! let body = serde_json::to_string(&native).unwrap();
//! assert!(body.contains("gpt-4o-mini"));
//! assert_eq!(native.into_inner().model, "gpt-4o-mini");
//! ```

pub mod convert;
pub mod providers;
#[cfg(feature = "openai-responses")]
#[cfg_attr(docsrs, doc(cfg(feature = "openai-responses")))]
pub mod responses;
pub mod stream;
pub mod types;
pub mod wire_controls;

#[cfg(feature = "schema")]
#[cfg_attr(docsrs, doc(cfg(feature = "schema")))]
pub mod schema;

pub use convert::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
};

// Compile the README examples together when their documented features are available.
#[cfg(all(doctest, feature = "openai", feature = "schema"))]
#[doc = include_str!("../README.md")]
mod readme {}

#[cfg(test)]
mod tests {
    #[cfg(feature = "openai")]
    #[test]
    fn openai_surface_is_available() {
        use crate::convert::IntoProviderRequest;
        use crate::providers::openai::OpenAi;
        use crate::types::{ChatRequest, Content, Message, Role};

        let request = ChatRequest {
            model: "gpt-4o-mini".to_owned(),
            messages: vec![Message {
                role: Role::User,
                content: Content::Text("ping".to_owned()),
                ..Message::default()
            }],
            ..ChatRequest::default()
        };

        let native = OpenAi::into_provider_request(&request).unwrap();
        let native = native.into_inner();
        assert_eq!(native.model, "gpt-4o-mini");
        assert_eq!(native.messages.len(), 1);
    }
}
