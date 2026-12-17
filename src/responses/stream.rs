//! Responses streaming events.
//!
//! The events modelled here are
//! the ones that change what a caller holds: the lifecycle envelopes, the item
//! and content-part boundaries, and the three delta kinds that carry generated
//! content. Other events include built-in tool progress — web search
//! searching, code interpreter interpreting, MCP listing tools — and arrive as
//! [`ResponseStreamEvent::Unknown`] with their payload intact.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::types::{OutputContent, OutputItem, Response};

/// One event off `POST /v1/responses` with `stream: true`.
///
/// Every event carries `sequence_number`. It is modelled because it is the only
/// thing that makes a gap detectable: SSE gives no delivery guarantee, and a
/// dropped `output_text.delta` is otherwise indistinguishable from a model that
/// paused.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum ResponseStreamEvent {
    /// The response envelope, before any output.
    #[serde(rename = "response.created")]
    Created {
        /// The response so far.
        response: Response,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// The response started running.
    #[serde(rename = "response.in_progress")]
    InProgress {
        /// The response so far.
        response: Response,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// Accepted and waiting. Only with `background: true`.
    #[serde(rename = "response.queued")]
    Queued {
        /// The response so far.
        response: Response,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// An output item was opened.
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        /// Position in `output`.
        output_index: usize,
        /// The item, usually with empty content.
        item: OutputItem,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// An output item was completed. Carries the whole finished item.
    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        /// Position in `output`.
        output_index: usize,
        /// The finished item.
        item: OutputItem,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// A content part was opened within an item.
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        /// The item this part belongs to.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// Position within the item's `content`.
        content_index: usize,
        /// The part, usually empty.
        part: OutputContent,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// A content part was completed.
    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        /// The item this part belongs to.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// Position within the item's `content`.
        content_index: usize,
        /// The finished part.
        part: OutputContent,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// Generated text. Increments, not snapshots: concatenate.
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        /// The item this text belongs to.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// Position within the item's `content`.
        content_index: usize,
        /// The new text.
        delta: String,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// A text part finished; carries the whole text.
    #[serde(rename = "response.output_text.done")]
    OutputTextDone {
        /// The item this text belongs to.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// Position within the item's `content`.
        content_index: usize,
        /// The complete text.
        text: String,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// Function-call arguments, a fragment at a time.
    ///
    /// Note that this event has no `content_index`: arguments belong to the
    /// item, not to a content part.
    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta {
        /// The `function_call` item.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// The new argument text.
        delta: String,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// Function-call arguments finished; carries the whole string.
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        /// The `function_call` item.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// The complete argument string, still unparsed.
        arguments: String,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// Refusal text, a fragment at a time.
    #[serde(rename = "response.refusal.delta")]
    RefusalDelta {
        /// The item refusing.
        #[serde(default)]
        item_id: String,
        /// Position in `output`.
        output_index: usize,
        /// Position within the item's `content`.
        content_index: usize,
        /// The new refusal text.
        delta: String,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// The response finished normally. Carries the final response.
    #[serde(rename = "response.completed")]
    Completed {
        /// The final response.
        response: Response,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// The response stopped early. Carries the final response, whose
    /// `incomplete_details` says why.
    #[serde(rename = "response.incomplete")]
    Incomplete {
        /// The final response.
        response: Response,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// The response failed. Carries the final response, whose `error` says why.
    #[serde(rename = "response.failed")]
    Failed {
        /// The final response.
        response: Response,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// A stream-level error, with no response envelope behind it.
    #[serde(rename = "error")]
    Error {
        /// Provider error code.
        #[serde(default)]
        code: Option<String>,
        /// Human-readable message.
        #[serde(default)]
        message: String,
        /// The offending parameter, when the provider names one.
        #[serde(default)]
        param: Option<String>,
        /// Monotonic event counter.
        #[serde(default)]
        sequence_number: u64,
    },
    /// An event this crate does not model, preserved verbatim.
    #[serde(untagged)]
    Unknown(Value),
}

impl ResponseStreamEvent {
    /// The `sequence_number`, when the event carries one.
    ///
    /// `None` for [`Unknown`], whose shape is not known well enough to read a
    /// field out of — and reporting `0` there would break gap detection by
    /// looking like a legitimate first event.
    ///
    /// [`Unknown`]: ResponseStreamEvent::Unknown
    #[must_use]
    pub fn sequence_number(&self) -> Option<u64> {
        match self {
            Self::Created {
                sequence_number, ..
            }
            | Self::InProgress {
                sequence_number, ..
            }
            | Self::Queued {
                sequence_number, ..
            }
            | Self::OutputItemAdded {
                sequence_number, ..
            }
            | Self::OutputItemDone {
                sequence_number, ..
            }
            | Self::ContentPartAdded {
                sequence_number, ..
            }
            | Self::ContentPartDone {
                sequence_number, ..
            }
            | Self::OutputTextDelta {
                sequence_number, ..
            }
            | Self::OutputTextDone {
                sequence_number, ..
            }
            | Self::FunctionCallArgumentsDelta {
                sequence_number, ..
            }
            | Self::FunctionCallArgumentsDone {
                sequence_number, ..
            }
            | Self::RefusalDelta {
                sequence_number, ..
            }
            | Self::Completed {
                sequence_number, ..
            }
            | Self::Incomplete {
                sequence_number, ..
            }
            | Self::Failed {
                sequence_number, ..
            }
            | Self::Error {
                sequence_number, ..
            } => Some(*sequence_number),
            Self::Unknown(value) => value
                .get("sequence_number")
                .and_then(serde_json::Value::as_u64),
        }
    }

    /// Whether this event ends the stream.
    ///
    /// `error` counts: it arrives instead of a terminal envelope, not before
    /// one, so a reader that waits for `response.completed` after an `error`
    /// waits forever.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed { .. }
                | Self::Incomplete { .. }
                | Self::Failed { .. }
                | Self::Error { .. }
        )
    }

    /// The final response carried by a terminal lifecycle event.
    #[must_use]
    pub fn terminal_response(&self) -> Option<&Response> {
        match self {
            Self::Completed { response, .. }
            | Self::Incomplete { response, .. }
            | Self::Failed { response, .. } => Some(response),
            _ => None,
        }
    }
}
