//! Serialisation helpers for fields where absent and `null` are different.
//!
//! JSON distinguishes "the provider omitted this field" from "the provider sent
//! this field as null", and a plain `Option<T>` cannot: `None` serialises to
//! either, depending on `skip_serializing_if`. For most crates that does not
//! matter. For this one it does — a response that changes null into absence does not preserve the
//! original JSON value. This is not an original wire-byte preservation claim.
//!
//! `Option<Option<T>>` carries the distinction: the outer option is presence,
//! the inner one is null.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Deserialize into the outer/inner option pair.
///
/// A present field becomes `Some(..)`; `null` becomes `Some(None)`; an absent
/// field falls through to the container's `Default`, which is `None`.
pub fn deserialize<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// Serialize the pair back, writing an explicit `null` for `Some(None)`.
///
/// `None` never reaches this function: the field carries
/// `skip_serializing_if = "Option::is_none"`, which is what makes an absent
/// field stay absent.
pub fn serialize<T, S>(value: &Option<Option<T>>, serializer: S) -> Result<S::Ok, S::Error>
where
    T: Serialize,
    S: Serializer,
{
    match value {
        Some(Some(inner)) => inner.serialize(serializer),
        _ => serializer.serialize_none(),
    }
}
