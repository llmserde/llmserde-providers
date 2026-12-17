//! Newtypes giving each OpenAI-shaped provider its own wire types.
//!
//! OpenAI, Mistral and Ollama's compatibility endpoint share a base JSON
//! shape with the canonical types. They used to be declared as *aliases* —
//! `pub type OpenAiChatResponse = ChatResponse` — which meant native and
//! canonical were literally the same type. Nothing then distinguished "what
//! this provider sent" from "the provider-agnostic value", so a provider-
//! specific field could only ever be added by changing the canonical type.
//!
//! These newtypes serialize transparently and keep the provider-specific
//! type boundary at compile time. A provider can opt into a decoder for
//! additional input shapes, such as Mistral's thinking chunks.
//!
//! Provider fields with no canonical equivalent are not lost either way —
//! [`ChatResponse::extra`] and [`Choice::extra`] preserve them.
//!
//! [`ChatResponse::extra`]: crate::types::ChatResponse::extra
//! [`Choice::extra`]: crate::types::Choice::extra

/// Define a transparent newtype over a canonical transport type.
macro_rules! wire_type {
    ($(#[$meta:meta])* $name:ident, $inner:ty, $what:literal $(, deserialize_with = $decode:literal)?) => {
        $(#[$meta])*
        #[doc = concat!("The provider's native ", $what, ".")]
        ///
        /// Serializes as the canonical type. Providers may normalize additional
        /// wire shapes on input.
        #[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, PartialEq)]
        #[serde(transparent)]
        pub struct $name($(#[serde(deserialize_with = $decode)])? pub $inner);

        impl $name {
            /// Take the canonical value out of the wire wrapper.
            #[must_use]
            pub fn into_inner(self) -> $inner {
                self.0
            }
        }

        impl AsRef<$inner> for $name {
            fn as_ref(&self) -> &$inner {
                &self.0
            }
        }

        /// Adjust provider-specific fields after conversion — setting `stream`
        /// on a request body being the common case — without unwrapping and
        /// rewrapping.
        impl AsMut<$inner> for $name {
            fn as_mut(&mut self) -> &mut $inner {
                &mut self.0
            }
        }

        impl From<$inner> for $name {
            fn from(inner: $inner) -> Self {
                Self(inner)
            }
        }

        impl From<$name> for $inner {
            fn from(wire: $name) -> Self {
                wire.0
            }
        }
    };
}

pub(crate) use wire_type;
