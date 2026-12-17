//! Bounds on provider-controlled collection indices.
//!
//! Choice and tool-call indices arrive from the provider and were previously
//! cast to `usize` and used to size a vector directly, so a single hostile or
//! buggy `"index": 4294967295` triggered a multi-billion-element allocation
//! and aborted the process. Every index is now checked against these ceilings
//! before it can influence an allocation.

/// Maximum number of choices tracked for one stream.
///
/// `n` above a handful is already unusual; the ceiling exists to bound
/// allocation, not to express a useful limit.
pub const MAX_STREAM_CHOICES: usize = 128;

/// Maximum number of tool calls tracked within a single choice.
pub const MAX_STREAM_TOOL_CALLS: usize = 1024;
