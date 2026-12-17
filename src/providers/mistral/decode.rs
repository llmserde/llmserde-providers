//! Mistral's assistant content and stream deltas permit chunk lists.
//! Deserialize typed envelopes so a malformed chunk fails the entire event,
//! without first collapsing duplicate fields into a JSON map.

use crate::types::{
    ChatResponse, ChatStreamChunk, Choice, Content, ContentPart, FinishReason, Message,
    StreamChoice, StreamDelta, StreamToolCallDelta, TokenUsage, ToolCall,
};
use serde::{de::Error, Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

type Extra = Map<String, Value>;

#[derive(Deserialize)]
struct Envelope<C> {
    id: Option<String>,
    model: String,
    choices: Vec<C>,
    usage: Option<TokenUsage>,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Deserialize)]
struct ResponseChoice {
    index: u32,
    message: Payload<Message, ToolCall>,
    finish_reason: Option<FinishReason>,
    reasoning_content: Option<String>,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Deserialize)]
struct DeltaChoice {
    index: u32,
    delta: Payload<StreamDelta, StreamToolCallDelta>,
    finish_reason: Option<FinishReason>,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Deserialize)]
struct Payload<M, T> {
    content: Option<WireContent>,
    // Mistral also sends null in place of an empty list.
    tool_calls: Option<Vec<T>>,
    #[serde(flatten)]
    rest: M,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireContent {
    Plain(String),
    List(Vec<Chunk>),
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Chunk {
    Thinking {
        thinking: Vec<Inner>,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        closed: Option<bool>,
        #[serde(flatten)]
        extra: Extra,
    },
    #[serde(untagged)]
    Part(ContentPart),
}

// Only the text subset of ThinkChunk is projected. Reject other inner
// discriminators rather than presenting a partial reasoning trace.
#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Inner {
    Text { text: String },
}

fn set_reasoning(slot: &mut Option<String>, text: String) -> Result<(), &'static str> {
    if slot.as_ref().is_some_and(|existing| existing != &text) {
        return Err("conflicting Mistral reasoning content");
    }
    *slot = Some(text);
    Ok(())
}

fn content(
    wire: Option<WireContent>,
    streaming: bool,
    reasoning: &mut Option<String>,
    extra: &mut Extra,
) -> Result<Content, &'static str> {
    let chunks = match wire {
        None => return Ok(Content::None),
        Some(WireContent::Plain(text)) => return Ok(Content::Text(text)),
        Some(WireContent::List(chunks)) => chunks,
    };
    let mut parts = Vec::new();
    let mut trace = None;
    let mut annotated = Vec::new();
    for chunk in chunks {
        match chunk {
            Chunk::Part(part) => parts.push(part),
            Chunk::Thinking {
                ref thinking,
                ref signature,
                closed,
                extra: ref fields,
            } => {
                let text = trace.get_or_insert_with(String::new);
                for Inner::Text { text: inner } in thinking {
                    text.push_str(inner);
                }
                if signature.is_some() || closed.is_some() || !fields.is_empty() {
                    annotated.push(
                        serde_json::to_value(chunk)
                            .map_err(|_| "invalid Mistral thinking block")?,
                    );
                }
            }
        }
    }
    // Preserve the established multipart representation for ordinary replies.
    if !streaming && trace.is_none() {
        return Ok(Content::Parts(parts));
    }
    if let Some(text) = trace {
        set_reasoning(reasoning, text)?;
    }
    if !annotated.is_empty()
        && extra
            .insert("mistral_thinking_blocks".into(), Value::Array(annotated))
            .is_some()
    {
        return Err("conflicting Mistral thinking metadata");
    }
    let mut answer = None;
    for part in parts {
        let ContentPart::Text { text } = part else {
            return Err("unsupported non-text Mistral reasoning or stream chunk");
        };
        answer.get_or_insert_with(String::new).push_str(&text);
    }
    Ok(answer.map_or(Content::None, Content::Text))
}

pub(super) fn response<'de, D: Deserializer<'de>>(d: D) -> Result<ChatResponse, D::Error> {
    let wire = Envelope::<ResponseChoice>::deserialize(d)?;
    let mut choices = Vec::with_capacity(wire.choices.len());
    for choice in wire.choices {
        let mut message = choice.message.rest;
        message.tool_calls = choice.message.tool_calls.unwrap_or_default();
        let mut reasoning_content = choice.reasoning_content;
        let mut trace = None;
        message.content = content(
            choice.message.content,
            false,
            &mut trace,
            &mut message.extra,
        )
        .map_err(D::Error::custom)?;
        if let Some(text) = trace {
            set_reasoning(&mut message.reasoning_content, text.clone())
                .map_err(D::Error::custom)?;
            set_reasoning(&mut reasoning_content, text).map_err(D::Error::custom)?;
        }
        choices.push(Choice {
            index: choice.index,
            message,
            finish_reason: choice.finish_reason,
            reasoning_content,
            extra: choice.extra,
        });
    }
    Ok(ChatResponse {
        id: wire.id,
        model: wire.model,
        choices,
        usage: wire.usage,
        extra: wire.extra,
        raw: None,
    })
}

pub(super) fn stream<'de, D: Deserializer<'de>>(d: D) -> Result<ChatStreamChunk, D::Error> {
    let wire = Envelope::<DeltaChoice>::deserialize(d)?;
    let mut choices = Vec::with_capacity(wire.choices.len());
    for choice in wire.choices {
        let mut delta = choice.delta.rest;
        delta.tool_calls = choice.delta.tool_calls.unwrap_or_default();
        delta.content = match content(
            choice.delta.content,
            true,
            &mut delta.reasoning_content,
            &mut delta.extra,
        )
        .map_err(D::Error::custom)?
        {
            Content::None => None,
            Content::Text(text) => Some(text),
            Content::Parts(_) => return Err(D::Error::custom("unsupported Mistral stream parts")),
        };
        choices.push(StreamChoice {
            index: choice.index,
            delta,
            finish_reason: choice.finish_reason,
            extra: choice.extra,
        });
    }
    Ok(ChatStreamChunk {
        id: wire.id,
        model: wire.model,
        choices,
        usage: wire.usage,
        extra: wire.extra,
    })
}
