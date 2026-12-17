//! Conversion traits between canonical and provider-native types.

mod traits;
pub(crate) mod util;

pub use traits::{
    ConvertError, FromProviderResponse, FromProviderStreamEvent, IntoProviderRequest, ProviderMeta,
    StreamConversionState, StreamTextSemantics, StreamToolCallSemantics,
};

#[cfg(feature = "anthropic")]
pub(crate) use traits::StreamBlockKind;
