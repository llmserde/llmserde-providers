//! The OpenAI Responses protocol surface.
//!
//! Responses is not another spelling of Chat Completions, and it is not
//! modelled as one. Chat Completions answers with `choices[].message`; Responses
//! answers with an ordered `output` array whose items are messages, reasoning,
//! tool calls of two dozen kinds, and whatever OpenAI adds next. It carries
//! conversation state, background execution and status semantics that
//! `ChatRequest` has nowhere to put. Forcing the two together would make one of
//! them lie, so this module is a separate family alongside
//! [`crate::types`] rather than an extension of it.
//!
//! # These are OpenAI's shapes, not a neutral canon — yet
//!
//! The chat types in [`crate::types`] are provider-neutral because six
//! providers earned that: the abstraction was extracted from implementations
//! that already existed. Nothing comparable has happened here. This module
//! models **the OpenAI Responses wire contract**, and the names are deliberately
//! not promises of neutrality.
//!
//! Alibaba's Qwen exposes an OpenAI-compatible Responses endpoint and documents
//! that the compatibility is imperfect — some OpenAI parameters are accepted and
//! ignored. When that second implementation is actually replayed against this
//! corpus, the differences it exposes are what should decide which of these
//! fields are protocol and which are OpenAI's. Until then, generalising would be
//! guessing, and this crate does not guess.
//!
//! # What is modelled, and what is preserved
//!
//! The spine is modelled exactly: the response envelope, its status and usage,
//! and the three output items that carry meaning for a caller who wants text or
//! a tool call — `message`, `reasoning`, `function_call`. The upstream unions also include
//! built-in tools (web search, code interpreter, MCP, shell, apply
//! patch) whose semantics belong to whoever enabled that tool.
//!
//! Everything not modelled is kept verbatim as
//! `OutputItem::Unknown` / `ResponseStreamEvent::Unknown` rather than
//! dropped or flattened to a tag. A caller who enables a tool this crate has
//! never heard of still gets its JSON value and can round-trip it. Original
//! wire bytes, whitespace, numeric spelling and object ordering are not retained. That is the same rule the chat types follow, and it exists because the
//! alternative — `#[serde(other)]` — silently discarded the object and made
//! re-encoding a block OpenAI had just sent produce `{"type":"unknown"}`.

mod accumulator;
mod fidelity;
mod request;
mod stream;
mod types;

pub use accumulator::{ResponseAccumulateError, ResponseAccumulator};
pub use request::{ResponseRequest, ResponseTextConfig, TextFormat};
pub use stream::ResponseStreamEvent;
pub use types::{
    IncompleteDetails, OutputContent, OutputItem, OutputMessage, ReasoningItem, Response,
    ResponseError, ResponseFunctionCall, ResponseStatus, ResponseUsage,
};

/// Maximum number of output items tracked while folding a stream.
///
/// `output_index` arrives from the provider and is used to place an item in a
/// vector. The chat decoder learned this the hard way: an index cast straight
/// to `usize` let a single `"output_index": 4294967295` size an allocation.
/// The ceiling bounds allocation; it is not a claim about how many items a real
/// response has.
pub const MAX_OUTPUT_ITEMS: usize = 1024;

/// Maximum number of content parts tracked within one output item.
pub const MAX_CONTENT_PARTS: usize = 1024;
