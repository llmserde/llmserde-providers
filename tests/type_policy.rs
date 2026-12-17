//! Enforce the `#[non_exhaustive]` policy from `PROVIDER_MAINTENANCE.md`.
//!
//! Provider APIs gain fields and variants continuously, so "which types may a
//! vendor extend?" is a question this crate answers on every new type, forever.
//! An audit found 76 public types and zero `#[non_exhaustive]`; that was not a
//! decision anyone made, it was one nobody was prompted to make.
//!
//! This test reads the crate's own source and applies the policy:
//!
//! - **Every public enum** is `#[non_exhaustive]`. On an enum the attribute
//!   costs a wildcard arm when matching and nothing when constructing, and
//!   every enum here models a vendor-owned vocabulary that can gain a variant.
//! - **Public structs** are `#[non_exhaustive]` when they are *received* —
//!   responses, streaming chunks, usage, provider-native response bodies.
//!   Structs callers *build* stay exhaustive so struct literals keep working,
//!   and each is listed below with the reason.
//!
//! A new public type fails this test until it is classified. That is the point:
//! the failure is the prompt.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Structs deliberately left exhaustive, with why.
///
/// Adding to this list is a decision to make callers' struct literals keep
/// compiling at the cost of a future field being a breaking change. It is the
/// right trade for types callers construct; it is the wrong trade for anything
/// a provider sends.
const EXHAUSTIVE_BY_DESIGN: &[(&str, &str)] = &[
    // Zero-field markers used as type parameters. Never constructed as values.
    ("Anthropic", "provider marker type"),
    ("Google", "provider marker type"),
    ("LlamaCpp", "provider marker type"),
    ("Mistral", "provider marker type"),
    ("OllamaChat", "provider marker type"),
    ("OllamaOpenAi", "provider marker type"),
    ("OpenAi", "provider marker type"),
    ("Vllm", "provider marker type"),
    // Stateful engines with private fields: struct literals are already
    // impossible from outside, so the attribute would add nothing.
    ("GenericStreamDecoder", "private fields; built via new()"),
    (
        "StreamConversionState",
        "private protocol bookkeeping; built via default(), never wire data",
    ),
    ("StreamAccumulator", "private fields; built via new()"),
    // Canonical types callers build.
    ("ChatRequest", "callers build requests"),
    ("Message", "callers build messages"),
    ("ImageUrl", "callers build content parts"),
    ("InputAudio", "callers build content parts"),
    ("JsonSchemaSpec", "callers declare structured output"),
    // The Responses protocol family. Same rule, same direction of use.
    ("ResponseRequest", "callers build requests"),
    ("ResponseTextConfig", "callers declare structured output"),
    ("ResponseAccumulator", "private fields; built via new()"),
    ("ToolDefinition", "callers declare tools"),
    ("FunctionDef", "callers declare tools"),
    ("ToolChoiceFunction", "callers pin a tool"),
    ("ToolCall", "callers replay tool calls into a transcript"),
    (
        "FunctionCall",
        "callers replay tool calls into a transcript",
    ),
    // Provider-native *request* bodies. Built by the adapters and by callers
    // reaching for a provider-specific knob.
    ("AnthropicRequest", "provider request body"),
    ("AnthropicOutputConfig", "provider request body"),
    ("AnthropicMessage", "provider request body"),
    ("AnthropicToolDef", "provider request body"),
    ("GoogleRequest", "provider request body"),
    ("GoogleGenerationConfig", "provider request body"),
    ("GoogleToolDeclaration", "provider request body"),
    ("GoogleSearchRetrieval", "provider request body"),
    ("GoogleDynamicRetrievalConfig", "provider request body"),
    ("GoogleFunctionDeclaration", "provider request body"),
    ("GoogleToolConfig", "provider request body"),
    ("GoogleFunctionCallingConfig", "provider request body"),
    ("LlamaCppRequest", "provider request body"),
    ("OllamaChatRequest", "provider request body"),
    ("OllamaOptions", "provider request body"),
];

struct Item {
    name: String,
    is_enum: bool,
    marked: bool,
    file: PathBuf,
}

fn scan(dir: &Path, out: &mut Vec<Item>) {
    for entry in std::fs::read_dir(dir).expect("read src dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            scan(&path, out);
            continue;
        }
        if path.extension().is_none_or(|ext| ext != "rs") {
            continue;
        }

        let text = std::fs::read_to_string(&path).expect("read source");
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let Some(rest) = line
                .strip_prefix("pub struct ")
                .map(|r| (r, false))
                .or_else(|| line.strip_prefix("pub enum ").map(|r| (r, true)))
            else {
                continue;
            };
            let (rest, is_enum) = rest;
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();

            // Walk back over the attribute and doc-comment block.
            let mut marked = false;
            let mut j = i;
            while j > 0 {
                let prev = lines[j - 1].trim_start();
                if !(prev.starts_with("#[")
                    || prev.starts_with(")]")
                    || prev.starts_with("///")
                    || prev.starts_with("//"))
                {
                    break;
                }
                if prev.starts_with("#[non_exhaustive]") {
                    marked = true;
                }
                j -= 1;
            }

            out.push(Item {
                name,
                is_enum,
                marked,
                file: path.clone(),
            });
        }
    }
}

fn public_items() -> Vec<Item> {
    let mut items = Vec::new();
    scan(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut items,
    );
    assert!(
        items.len() > 50,
        "found only {} public items -- the scanner is broken, not the crate",
        items.len()
    );
    items
}

#[test]
fn every_public_enum_is_non_exhaustive() {
    let offenders: Vec<String> = public_items()
        .into_iter()
        .filter(|item| item.is_enum && !item.marked)
        .map(|item| format!("{} ({})", item.name, item.file.display()))
        .collect();

    assert!(
        offenders.is_empty(),
        "these public enums are not `#[non_exhaustive]`.\n\
         A provider adding a variant would then be a breaking change, and the \
         attribute costs callers only a wildcard match arm -- construction is \
         unaffected.\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn every_public_struct_is_marked_or_classified() {
    let allowed: BTreeSet<&str> = EXHAUSTIVE_BY_DESIGN.iter().map(|(name, _)| *name).collect();

    let unclassified: Vec<String> = public_items()
        .into_iter()
        .filter(|item| !item.is_enum && !item.marked && !allowed.contains(item.name.as_str()))
        .map(|item| format!("{} ({})", item.name, item.file.display()))
        .collect();

    assert!(
        unclassified.is_empty(),
        "these public structs are neither `#[non_exhaustive]` nor listed in \
         EXHAUSTIVE_BY_DESIGN.\n\
         Decide by direction of use: if a provider sends it, mark it; if a \
         caller builds it, add it to the list with the reason.\n  {}",
        unclassified.join("\n  ")
    );
}

#[test]
fn the_exhaustive_list_has_no_stale_entries() {
    let items = public_items();

    let stale: Vec<&str> = EXHAUSTIVE_BY_DESIGN
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| {
            !items
                .iter()
                .any(|item| item.name == *name && !item.is_enum && !item.marked)
        })
        .collect();

    assert!(
        stale.is_empty(),
        "EXHAUSTIVE_BY_DESIGN names types that no longer exist, are now enums, \
         or are now marked. Remove them so the list stays a statement about \
         this crate rather than about its history:\n  {}",
        stale.join("\n  ")
    );
}

/// Marked structs that carry no `extra` map, with why.
///
/// This is the second half of the classification. `#[non_exhaustive]` on a
/// struct is this crate's marker for "a provider sends this", and a type a
/// provider sends must be able to hold a field this crate has not modelled.
/// The exceptions are the few marked types nothing is ever *decoded* into.
const NO_EXTRA_BY_DESIGN: &[(&str, &str)] = &[
    (
        "WireControls",
        "caller-selected control values, built with setters and never decoded from a provider",
    ),
    (
        "GoogleBlob",
        "request-side inline data; Gemini does not return blobs in candidates",
    ),
    (
        "GoogleFunctionResponse",
        "request-side only: this crate writes tool results, never reads them",
    ),
];

#[test]
fn every_received_type_can_absorb_unknown_fields() {
    // The other half of forward compatibility. `#[non_exhaustive]` keeps
    // *adding* a field from breaking callers; a `#[serde(flatten)] extra` map
    // keeps a field this crate has not modelled yet from being *dropped*.
    //
    // The set of types this applies to is derived, not listed. It was a
    // hard-coded list of fourteen names, which meant the check could not fail
    // for a type nobody had thought to add to it -- a new provider-received
    // struct passed while silently discarding every unmodelled field. The two
    // guards now read from the same source of truth: `#[non_exhaustive]` says
    // "received", and received says "needs an `extra` map".
    let allowed: BTreeSet<&str> = NO_EXTRA_BY_DESIGN.iter().map(|(name, _)| *name).collect();

    let missing: Vec<String> = public_items()
        .into_iter()
        .filter(|item| !item.is_enum && item.marked && !allowed.contains(item.name.as_str()))
        .filter(|item| !struct_body(&item.file, &item.name).contains("pub extra:"))
        .map(|item| format!("{} ({})", item.name, item.file.display()))
        .collect();

    assert!(
        missing.is_empty(),
        "these types are marked `#[non_exhaustive]` -- this crate's marker for \
         \"a provider sends this\" -- but have no `#[serde(flatten)] extra` \
         map, so a provider field the crate does not model is silently \
         discarded.\n\
         Add the map, or add the type to NO_EXTRA_BY_DESIGN with the reason it \
         is never decoded into:\n  {}",
        missing.join("\n  ")
    );
}

#[test]
fn the_no_extra_list_has_no_stale_entries() {
    let items = public_items();

    let stale: Vec<&str> = NO_EXTRA_BY_DESIGN
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| {
            !items.iter().any(|item| {
                item.name == *name
                    && !item.is_enum
                    && item.marked
                    && !struct_body(&item.file, &item.name).contains("pub extra:")
            })
        })
        .collect();

    assert!(
        stale.is_empty(),
        "NO_EXTRA_BY_DESIGN names types that no longer exist, are no longer \
         marked, or have since gained an `extra` map:\n  {}",
        stale.join("\n  ")
    );
}

/// The source text of one struct's declaration, braces included.
fn struct_body(file: &Path, name: &str) -> String {
    let text = std::fs::read_to_string(file).expect("read source");
    let Some(start) = text.find(&format!("pub struct {name} {{")) else {
        return String::new();
    };
    let mut depth = 0usize;
    for (offset, ch) in text[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return text[start..start + offset + 1].to_owned();
                }
            }
            _ => {}
        }
    }
    text[start..].to_owned()
}
