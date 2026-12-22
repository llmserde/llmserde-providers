//! The OpenAI Responses protocol surface.
//!
//! Responses uses an ordered `output` array with messages, reasoning and tool
//! calls. Its request and lifecycle types represent conversation state,
//! background execution and completion status separately from the chat types
//! in [`crate::types`]. Compatibility with other Responses endpoints, including
//! Qwen, requires separate evidence for the parameters each endpoint honors.
//!
//! # Output items and stream events
//!
//! [`OutputItem`] models `message`, `reasoning` and `function_call`. Other
//! items, such as built-in tool calls, arrive as [`OutputItem::Unknown`].
//! [`ResponseStreamEvent::Unknown`] serves the same purpose for stream events.
//! Both variants retain the JSON value so it can be re-encoded. A unit
//! `#[serde(other)]` variant would lose the payload. Original wire bytes,
//! whitespace, numeric spelling and object ordering are outside this guarantee.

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
