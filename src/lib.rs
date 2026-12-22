#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
//! # llmserde-providers
//!
//! Convert chat requests, replies and stream events between Rust types and
//! provider wire formats. Use your own HTTP client or
//! [`llmserde-client`](https://docs.rs/llmserde-client) for transport.
//!
//! - [`types`] defines shared chat messages, tool calls, requests and replies.
//! - [`providers`] implements the [`convert`] traits for each enabled adapter.
//! - [`stream`] decodes events and accumulates the caller's chosen responses.
//! - Enable `openai-responses` for OpenAI's separate `/v1/responses` protocol.
//!
//! OpenAI Chat, llama.cpp and vLLM are enabled by default. See the
//! [feature list](https://github.com/llmserde/llmserde-providers#cargo-features)
//! for Anthropic, Gemini, Mistral, Ollama and schema generation.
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
//! // Serialize the provider's native request for the HTTP client.
//! let native = OpenAi::into_provider_request(&request).unwrap();
//! let body = serde_json::to_value(&native).unwrap();
//! assert_eq!(body["model"], "gpt-4o-mini");
//! assert_eq!(body["messages"][0]["role"], "user");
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
