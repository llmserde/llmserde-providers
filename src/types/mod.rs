//! Canonical provider-agnostic chat request/response types.

/// Canonical message roles and multimodal content payloads.
pub mod message;
/// Canonical chat request types.
pub mod request;
/// Canonical chat response types.
pub mod response;
/// Canonical streaming delta types.
pub mod stream;
/// Canonical tool-calling types.
pub mod tool;
/// Canonical token usage accounting types.
pub mod usage;

pub use message::{
    CacheControl, Content, ContentPart, ImageDetail, ImageUrl, InputAudio, Message, Role,
};
pub use request::{ChatRequest, JsonSchemaSpec, ResponseFormat};
pub use response::{ChatResponse, Choice, FinishReason};
pub use stream::{
    ChatStreamChunk, StreamChoice, StreamDelta, StreamFunctionDelta, StreamToolCallDelta,
};
pub use tool::{
    FunctionCall, FunctionDef, ToolCall, ToolChoice, ToolChoiceFunction, ToolChoiceMode,
    ToolDefinition, ToolType,
};
pub use usage::TokenUsage;
