//! Folding a Responses stream back into a [`Response`].

use super::stream::ResponseStreamEvent;
use super::types::{OutputContent, OutputItem, Response};
use super::{MAX_CONTENT_PARTS, MAX_OUTPUT_ITEMS};

/// A provider-driven index or count exceeded its ceiling.
///
/// Reported rather than clamped. Clamping would write the item to the wrong
/// position, which is a corrupted response that looks like a valid one.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ResponseAccumulateError {
    /// An `output_index` was past [`MAX_OUTPUT_ITEMS`].
    #[error("output_index {index} exceeds the maximum of {max}")]
    OutputIndex {
        /// The offending index.
        index: usize,
        /// The ceiling.
        max: usize,
    },
    /// A `content_index` was past [`MAX_CONTENT_PARTS`].
    #[error("content_index {index} exceeds the maximum of {max}")]
    ContentIndex {
        /// The offending index.
        index: usize,
        /// The ceiling.
        max: usize,
    },
    /// A recognized event arrived after the stream had already terminated.
    #[error("response stream event arrived after a terminal event")]
    EventAfterTerminal,
    /// A lifecycle event disagreed with the status in its response snapshot.
    #[error("{event} carries a contradictory response status")]
    LifecycleContradiction {
        /// The recognized event kind.
        event: &'static str,
    },
    /// Lifecycle snapshots changed response identity within one stream.
    #[error("response identity changed within one stream")]
    ConflictingResponseIdentity,
    /// The provider emitted a terminal stream error without a response.
    #[error("response stream ended with a provider error")]
    ProviderTerminalError,
}

/// Folds a Responses event stream into the response it describes.
///
/// Two things make this more than a string concatenation.
///
/// The stream is *positional*: deltas name an `output_index` and a
/// `content_index` rather than arriving in order, and items interleave — a
/// reasoning item, a message, and a function call can all be open at once, each
/// receiving deltas. So the accumulator holds a sparse buffer and places text
/// where the provider says it goes.
///
/// And the terminal event carries the whole finished response. When it arrives
/// it is preferred over anything accumulated, because it is the provider's own
/// account of what it sent — including fields that were never streamed at all,
/// like `usage`. The accumulated text is what you have if the stream breaks
/// before that point, which is exactly when you need it. Recognized lifecycle
/// events must agree with the embedded status, keep one response identity, and
/// cannot mutate the accumulator after termination.
#[derive(Clone, Debug, Default)]
pub struct ResponseAccumulator {
    envelope: Option<Response>,
    final_response: Option<Response>,
    items: Vec<Option<PendingItem>>,
    last_sequence: Option<u64>,
    gap_detected: bool,
    response_id: Option<String>,
    terminal_seen: bool,
}

#[derive(Clone, Debug, Default)]
struct PendingItem {
    item: Option<OutputItem>,
    text_parts: Vec<Option<String>>,
    refusal_parts: Vec<Option<String>>,
    arguments: String,
}

impl ResponseAccumulator {
    /// A new, empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `sequence_number` ever skipped.
    ///
    /// A gap means the stream lost an event in transit. The text assembled from
    /// what did arrive is then incomplete in a way nothing else reveals: it
    /// reads as a shorter answer, not as a broken one.
    #[must_use]
    pub fn saw_sequence_gap(&self) -> bool {
        self.gap_detected
    }

    /// Fold one event in.
    pub fn push(&mut self, event: &ResponseStreamEvent) -> Result<(), ResponseAccumulateError> {
        if self.terminal_seen {
            return Err(ResponseAccumulateError::EventAfterTerminal);
        }
        if let Some((kind, response, valid_status, terminal)) = lifecycle(event) {
            if !valid_status {
                return Err(ResponseAccumulateError::LifecycleContradiction { event: kind });
            }
            if let Some(expected) = &self.response_id {
                if expected != &response.id {
                    return Err(ResponseAccumulateError::ConflictingResponseIdentity);
                }
            } else {
                self.response_id = Some(response.id.clone());
            }
            self.terminal_seen = terminal;
        } else if matches!(event, ResponseStreamEvent::Error { .. }) {
            self.terminal_seen = true;
            return Err(ResponseAccumulateError::ProviderTerminalError);
        }
        if let Some(seq) = event.sequence_number() {
            if let Some(previous) = self.last_sequence {
                if seq > previous.saturating_add(1) {
                    self.gap_detected = true;
                }
            }
            self.last_sequence = Some(seq.max(self.last_sequence.unwrap_or(0)));
        }

        match event {
            ResponseStreamEvent::Created { response, .. }
            | ResponseStreamEvent::InProgress { response, .. }
            | ResponseStreamEvent::Queued { response, .. } => {
                self.envelope = Some(response.clone());
            }

            ResponseStreamEvent::Completed { response, .. }
            | ResponseStreamEvent::Incomplete { response, .. }
            | ResponseStreamEvent::Failed { response, .. } => {
                self.final_response = Some(response.clone());
            }

            ResponseStreamEvent::OutputItemAdded {
                output_index, item, ..
            }
            | ResponseStreamEvent::OutputItemDone {
                output_index, item, ..
            } => {
                let slot = self.item_mut(*output_index)?;
                slot.item = Some(item.clone());
            }

            ResponseStreamEvent::OutputTextDelta {
                output_index,
                content_index,
                delta,
                ..
            } => {
                let slot = self.item_mut(*output_index)?;
                let part = grow(&mut slot.text_parts, *content_index)?;
                part.get_or_insert_with(String::new).push_str(delta);
            }

            ResponseStreamEvent::OutputTextDone {
                output_index,
                content_index,
                text,
                ..
            } => {
                // The done event carries the whole text, so it replaces rather
                // than appends. A provider that sent both deltas and a done
                // would otherwise duplicate the answer.
                let slot = self.item_mut(*output_index)?;
                let part = grow(&mut slot.text_parts, *content_index)?;
                *part = Some(text.clone());
            }

            ResponseStreamEvent::RefusalDelta {
                output_index,
                content_index,
                delta,
                ..
            } => {
                let slot = self.item_mut(*output_index)?;
                let part = grow(&mut slot.refusal_parts, *content_index)?;
                part.get_or_insert_with(String::new).push_str(delta);
            }

            ResponseStreamEvent::FunctionCallArgumentsDelta {
                output_index,
                delta,
                ..
            } => {
                let slot = self.item_mut(*output_index)?;
                slot.arguments.push_str(delta);
            }

            ResponseStreamEvent::FunctionCallArgumentsDone {
                output_index,
                arguments,
                ..
            } => {
                let slot = self.item_mut(*output_index)?;
                slot.arguments.clone_from(arguments);
            }

            ResponseStreamEvent::ContentPartAdded { .. }
            | ResponseStreamEvent::ContentPartDone { .. }
            | ResponseStreamEvent::Error { .. }
            | ResponseStreamEvent::Unknown(_) => {}
        }

        Ok(())
    }

    /// The text accumulated so far, across every item and part in order.
    ///
    /// Available mid-stream, which is the point: this is what a caller shows a
    /// user while the answer is still arriving, and what survives a stream that
    /// dies before its terminal event.
    #[must_use]
    pub fn text_so_far(&self) -> String {
        let mut out = String::new();
        for slot in self.items.iter().flatten() {
            for part in slot.text_parts.iter().flatten() {
                out.push_str(part);
            }
        }
        out
    }

    /// The finished response.
    ///
    /// The terminal event's own response when there was one. Otherwise a
    /// response reconstructed from the envelope and the accumulated deltas,
    /// which is what a stream that broke mid-flight leaves behind.
    ///
    /// Preferring the terminal envelope is right for a caller: it is the
    /// provider's own account of what it sent, and it carries fields that were
    /// never streamed at all. It does mean the deltas are not observable
    /// through this method — see [`accumulated`](Self::accumulated) when that
    /// matters.
    #[must_use]
    pub fn finish(mut self) -> Option<Response> {
        if let Some(final_response) = self.final_response.take() {
            return Some(final_response);
        }
        self.accumulated()
    }

    /// The response the *deltas alone* describe, ignoring any terminal envelope.
    ///
    /// [`finish`](Self::finish) prefers the provider's terminal snapshot, which
    /// is correct for a caller and useless for anyone checking that the
    /// incremental path works: on a stream that ends with `response.completed`,
    /// every text and tool-call assertion is satisfied by the snapshot whether
    /// or not a single delta was decoded. This method is the other half, and it
    /// exists because that gap was real — a conformance case built to catch a
    /// delta-duplication bug passed against a decoder that discarded every
    /// delta, and against one that appended the terminal restatement twice.
    ///
    /// Comparing the two is also how a caller detects a provider contradicting
    /// itself: they should agree, and a stream where they do not is one where
    /// something was dropped in transit.
    #[must_use]
    pub fn accumulated(&self) -> Option<Response> {
        let mut response = self.envelope.clone()?;
        response.output = self
            .items
            .iter()
            .filter_map(|slot| slot.as_ref().and_then(Self::materialise))
            .collect();
        Some(response)
    }

    /// Rebuild one item from what was streamed into it.
    fn materialise(slot: &PendingItem) -> Option<OutputItem> {
        let item = slot.item.clone()?;
        Some(match item {
            OutputItem::Message(mut message) => {
                let mut content = Vec::new();
                // Visit each content position once, including sparse mixed parts.
                // Separate text/refusal passes duplicate refusals in text gaps.
                for index in 0..slot.text_parts.len().max(slot.refusal_parts.len()) {
                    if let Some(Some(text)) = slot.text_parts.get(index) {
                        content.push(OutputContent::OutputText {
                            text: text.clone(),
                            annotations: Vec::new(),
                            logprobs: None,
                        });
                    } else if let Some(Some(refusal)) = slot.refusal_parts.get(index) {
                        content.push(OutputContent::Refusal {
                            refusal: refusal.clone(),
                        });
                    }
                }
                if !content.is_empty() {
                    message.content = content;
                }
                OutputItem::Message(message)
            }
            OutputItem::FunctionCall(mut call) => {
                if !slot.arguments.is_empty() {
                    call.arguments.clone_from(&slot.arguments);
                }
                OutputItem::FunctionCall(call)
            }
            other => other,
        })
    }

    fn item_mut(&mut self, index: usize) -> Result<&mut PendingItem, ResponseAccumulateError> {
        if index >= MAX_OUTPUT_ITEMS {
            return Err(ResponseAccumulateError::OutputIndex {
                index,
                max: MAX_OUTPUT_ITEMS,
            });
        }
        if self.items.len() <= index {
            self.items.resize_with(index + 1, || None);
        }
        Ok(self.items[index].get_or_insert_with(PendingItem::default))
    }
}

fn lifecycle(event: &ResponseStreamEvent) -> Option<(&'static str, &Response, bool, bool)> {
    use super::types::ResponseStatus;
    let (kind, response, valid, terminal) = match event {
        ResponseStreamEvent::Created { response, .. } => (
            "response.created",
            response,
            !matches!(
                response.status.as_ref(),
                Some(
                    ResponseStatus::Completed
                        | ResponseStatus::Incomplete
                        | ResponseStatus::Failed
                        | ResponseStatus::Cancelled
                )
            ),
            false,
        ),
        ResponseStreamEvent::InProgress { response, .. } => (
            "response.in_progress",
            response,
            matches!(response.status.as_ref(), Some(ResponseStatus::InProgress)),
            false,
        ),
        ResponseStreamEvent::Queued { response, .. } => (
            "response.queued",
            response,
            matches!(response.status.as_ref(), Some(ResponseStatus::Queued)),
            false,
        ),
        ResponseStreamEvent::Completed { response, .. } => (
            "response.completed",
            response,
            matches!(response.status.as_ref(), Some(ResponseStatus::Completed)),
            true,
        ),
        ResponseStreamEvent::Incomplete { response, .. } => (
            "response.incomplete",
            response,
            matches!(response.status.as_ref(), Some(ResponseStatus::Incomplete)),
            true,
        ),
        ResponseStreamEvent::Failed { response, .. } => (
            "response.failed",
            response,
            matches!(response.status.as_ref(), Some(ResponseStatus::Failed)),
            true,
        ),
        _ => return None,
    };
    Some((kind, response, valid, terminal))
}

/// Grow a sparse part buffer to reach `index`, refusing an index past the cap.
fn grow(
    parts: &mut Vec<Option<String>>,
    index: usize,
) -> Result<&mut Option<String>, ResponseAccumulateError> {
    if index >= MAX_CONTENT_PARTS {
        return Err(ResponseAccumulateError::ContentIndex {
            index,
            max: MAX_CONTENT_PARTS,
        });
    }
    if parts.len() <= index {
        parts.resize_with(index + 1, || None);
    }
    Ok(&mut parts[index])
}
