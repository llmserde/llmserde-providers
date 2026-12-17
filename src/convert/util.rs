//! Shared helpers used by provider conversion implementations.

#[cfg(test)]
#[cfg(any(feature = "anthropic", feature = "google"))]
use std::borrow::Cow;

#[cfg(test)]
#[cfg(any(feature = "anthropic", feature = "google"))]
use crate::types::{Content, ContentPart};

/// Add two token counts, saturating at `u32::MAX`.
///
/// Emits a `tracing::debug!` when saturation would occur. Providers should
/// prefer this over `a.saturating_add(b)` so that unexpected overflow in
/// provider token counts is visible in traces.
#[cfg(any(feature = "anthropic", feature = "google"))]
#[inline]
pub fn saturating_token_add(a: u32, b: u32) -> u32 {
    let result = a.saturating_add(b);
    if result == u32::MAX && (a != u32::MAX || b != 0) {
        tracing::debug!(
            prompt_tokens = a,
            completion_tokens = b,
            "token count saturated at u32::MAX; provider may be returning \
             counts in unexpected units"
        );
    }
    result
}

/// Extract plain text from canonical [`Content`], returning a borrowed slice
/// when the content is a single text string (the common case).
///
/// Image parts are silently omitted. Use the provider-specific content block
/// builders when you need to map images to native representations.
#[cfg(test)]
#[cfg(any(feature = "anthropic", feature = "google"))]
pub fn content_to_text(content: &Content) -> Cow<'_, str> {
    match content {
        Content::None => Cow::Borrowed(""),
        Content::Text(text) => Cow::Borrowed(text),
        Content::Parts(parts) => {
            let mut out = String::new();
            for part in parts {
                if let ContentPart::Text { text } = part {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(text);
                }
            }
            Cow::Owned(out)
        }
    }
}

#[cfg(test)]
#[cfg(any(feature = "anthropic", feature = "google"))]
mod tests {
    use super::content_to_text;
    use crate::types::{Content, ContentPart, ImageUrl};

    #[test]
    fn extracts_plain_text() {
        let content = Content::Text("hello".to_owned());
        assert_eq!(&*content_to_text(&content), "hello");
    }

    #[test]
    fn joins_text_parts_and_skips_images() {
        let content = Content::Parts(vec![
            ContentPart::Text {
                text: "first".to_owned(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/img.png".to_owned(),
                    detail: None,
                },
            },
            ContentPart::Text {
                text: "second".to_owned(),
            },
        ]);
        assert_eq!(content_to_text(&content), "first\nsecond");
    }
}
