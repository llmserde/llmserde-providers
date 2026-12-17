//! Provider-native API type definitions.
//!
//! Each provider submodule is gated behind its matching cargo feature.
//! DeepSeek is a documented OpenAI-compatible target that reuses
//! `openai::OpenAi`. llama.cpp and vLLM have dedicated compatibility modules
//! under `openai`: llama.cpp exposes typed extras; vLLM maps native reasoning
//! fields into the canonical reasoning channel.
//!
//! > **Note:** `providers::llama_cpp` is compiled when the `openai` feature is
//! > enabled — there is no separate `llama-cpp` feature. Enable it with
//! > `--features openai` or `--features all-providers`.

// Native Anthropic/Google codecs do not use OpenAI-shaped wire wrappers.
#[cfg(any(feature = "openai", feature = "mistral", feature = "ollama"))]
pub(crate) mod wire;

#[cfg(any(feature = "openai", feature = "ollama"))]
mod reasoning;

#[cfg(feature = "anthropic")]
#[cfg_attr(docsrs, doc(cfg(feature = "anthropic")))]
pub mod anthropic;
#[cfg(feature = "google")]
#[cfg_attr(docsrs, doc(cfg(feature = "google")))]
pub mod google;
#[cfg(feature = "openai")]
#[cfg_attr(docsrs, doc(cfg(feature = "openai")))]
pub mod llama_cpp;
#[cfg(feature = "mistral")]
#[cfg_attr(docsrs, doc(cfg(feature = "mistral")))]
pub mod mistral;
#[cfg(feature = "ollama")]
#[cfg_attr(docsrs, doc(cfg(feature = "ollama")))]
pub mod ollama;
/// OpenAI-compatible provider adapter and native payload types.
#[cfg(feature = "openai")]
#[cfg_attr(docsrs, doc(cfg(feature = "openai")))]
pub mod openai;
/// vLLM Chat Completions adapter and native payload types.
#[cfg(feature = "openai")]
#[cfg_attr(docsrs, doc(cfg(feature = "openai")))]
pub mod vllm;
