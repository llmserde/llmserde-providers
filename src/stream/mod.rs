//! Stream decoding and assembly for canonical LLM chat streams.
//!
//! This module owns two things:
//!
//! - decoding provider-native stream events into canonical
//!   [`ChatStreamChunk`](crate::types::ChatStreamChunk) values
//! - reassembling those deltas into complete
//!   [`ChatResponse`](crate::types::ChatResponse) objects
//!
//! The canonical contract is **delta-only** output from the stream layer.
//! Snapshot-style providers are normalized here before they reach callers.
//!
//! This module does not own transcript repair, UI stream modes, or transport
//! lifecycle concerns.

mod accumulator;
mod decoder;
/// Bounds on provider-controlled collection indices.
pub mod limits;
mod reasoning_details;

pub use accumulator::StreamAccumulator;
pub use decoder::{GenericStreamDecoder, StreamDecoder, StreamError};
pub use limits::{MAX_STREAM_CHOICES, MAX_STREAM_TOOL_CALLS};
