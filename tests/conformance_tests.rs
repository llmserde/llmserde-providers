//! Runs the conformance corpus end to end.
//!
//! ```text
//! vendor payload → native decode → canonical conversion
//!                → stream accumulation → canonical assertions
//! ```
//!
//! Every case in `conformance/transcripts/` records a documentation example or
//! contract-derived synthetic payload together with expected canonical values. The
//! expectations are written from vendor semantics, so a case failing means
//! either the implementation or the vendor's contract moved — not that a
//! fixture drifted out of step with the code.

use llmserde_providers::convert::FromProviderResponse;
use llmserde_providers::providers::{
    anthropic::Anthropic, google::Google, llama_cpp::LlamaCpp, ollama::OllamaChat, openai::OpenAi,
    vllm::Vllm,
};
use llmserde_providers::stream::{GenericStreamDecoder, StreamAccumulator, StreamDecoder};
use llmserde_providers::types::{ChatResponse, Content, FinishReason};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Corpus loading
// ---------------------------------------------------------------------------

/// One stream frame as it arrived on the wire.
///
/// SSE cases may carry the `event:` name alongside the payload. Anthropic sends
/// one on every frame; this crate's adapter dispatches on the payload's own
/// `type` instead, but an implementation replaying this corpus may not, so the
/// corpus records it.
struct Frame {
    event: Option<String>,
    data: String,
}

struct Case {
    path: PathBuf,
    protocol: String,
    implementation: String,
    description: String,
    response: Option<Value>,
    transport: Option<String>,
    stream: Option<Vec<Frame>>,
    expect: Value,
}

fn corpus_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance/transcripts")
}

fn load_corpus() -> Vec<Case> {
    let root = corpus_root();
    let mut cases = Vec::new();

    let providers = std::fs::read_dir(&root)
        .unwrap_or_else(|error| panic!("corpus missing at {}: {error}", root.display()));

    for provider_dir in providers {
        let provider_dir = provider_dir.expect("readable corpus entry");
        if !provider_dir.file_type().expect("file type").is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(provider_dir.path()).expect("readable provider dir") {
            let path = entry.expect("readable case").path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("readable case file");
            let value: Value = serde_json::from_str(&text)
                .unwrap_or_else(|error| panic!("{} is not valid JSON: {error}", path.display()));

            cases.push(Case {
                protocol: value["protocol"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{} has no `protocol`", path.display()))
                    .to_owned(),
                implementation: value["implementation"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{} has no `implementation`", path.display()))
                    .to_owned(),
                description: value["description"].as_str().unwrap_or_default().to_owned(),
                response: value.get("response").cloned(),
                transport: value
                    .get("transport")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                stream: value.get("stream").and_then(|s| {
                    s.as_array().map(|frames| {
                        frames
                            .iter()
                            .map(|frame| match frame {
                                Value::String(data) => Frame {
                                    event: None,
                                    data: data.clone(),
                                },
                                Value::Object(_) => Frame {
                                    event: frame["event"].as_str().map(str::to_owned),
                                    data: frame["data"]
                                        .as_str()
                                        .expect("a frame object has a string `data`")
                                        .to_owned(),
                                },
                                other => panic!("a stream frame is a string or an object: {other}"),
                            })
                            .collect()
                    })
                }),
                expect: value["expect"].clone(),
                path,
            });
        }
    }

    cases.sort_by(|a, b| a.path.cmp(&b.path));
    cases
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// Pick the adapter for a `(protocol, implementation)` pair.
///
/// The rule is the corpus's whole argument in one function: an implementation
/// gets its own adapter only when it has been shown to need one. `llama_cpp`
/// has one because its server adds fields to the OpenAI shape; `ollama` has one
/// for the same reason. vLLM needs its native `reasoning` mapped into the
/// canonical reasoning channel, including during accumulation. Everything else
/// speaking `openai_chat` — a gateway, Qwen, Kimi — uses the *reference* adapter, and a
/// passing case is then evidence that the contract held, not that we wrote code
/// for that vendor.
///
/// A new bespoke adapter should appear here only after a conformance failure
/// has proved the reference one cannot decode that implementation honestly.
macro_rules! dispatch {
    ($protocol:expr, $implementation:expr, $run:ident, $input:expr) => {
        match ($protocol, $implementation) {
            ("openai_chat", "llama_cpp") => $run::<LlamaCpp>($input),
            ("openai_chat", "vllm") => $run::<Vllm>($input),
            ("openai_chat", "ollama") => {
                $run::<llmserde_providers::providers::ollama::OllamaOpenAi>($input)
            }
            ("openai_chat", _) => $run::<OpenAi>($input),
            ("anthropic_messages", _) => $run::<Anthropic>($input),
            ("google_generate_content", _) => $run::<Google>($input),
            ("ollama_native", _) => $run::<OllamaChat>($input),
            (protocol, implementation) => {
                panic!("no adapter for protocol `{protocol}` served by `{implementation}`")
            }
        }
    };
}

/// Decode a non-streaming response through the adapter for this case.
fn decode_response(
    protocol: &str,
    implementation: &str,
    payload: &Value,
) -> Result<ChatResponse, String> {
    fn convert<P>(payload: &Value) -> Result<ChatResponse, String>
    where
        P: FromProviderResponse,
    {
        let native: P::Native =
            serde_json::from_value(payload.clone()).map_err(|error| error.to_string())?;
        P::from_provider_response(native).map_err(|error| error.to_string())
    }

    dispatch!(protocol, implementation, convert, payload)
}

/// Decode a stream through the adapter for this case and accumulate it.
fn decode_stream(
    protocol: &str,
    implementation: &str,
    frames: &[Frame],
) -> Result<ChatResponse, String> {
    fn run<P>(frames: &[Frame]) -> Result<ChatResponse, String>
    where
        P: llmserde_providers::convert::FromProviderStreamEvent,
    {
        let mut decoder: GenericStreamDecoder<P> = GenericStreamDecoder::new();
        let mut accumulator = StreamAccumulator::new();
        for frame in frames {
            match decoder.decode_data(&frame.data, frame.event.as_deref()) {
                Ok(Some(chunk)) => accumulator.push(&chunk),
                Ok(None) => {}
                Err(error) => return Err(error.to_string()),
            }
        }
        Ok(accumulator.finish())
    }

    dispatch!(protocol, implementation, run, frames)
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn canonical_text(response: &ChatResponse) -> String {
    match &response.choices.first().map(|c| &c.message.content) {
        Some(Content::Text(text)) => text.clone(),
        Some(Content::None) | None => String::new(),
        Some(Content::Parts(parts)) => format!("{parts:?}"),
        // `Content` is `#[non_exhaustive]`: a content shape this crate has not
        // learned about yet must not fail the conformance run.
        Some(other) => format!("{other:?}"),
    }
}

fn finish_reason_name(reason: &FinishReason) -> String {
    reason.to_string()
}

fn check(case: &Case, response: &ChatResponse) -> Result<(), String> {
    let where_ = format!("{} ({})", case.path.display(), case.description);

    if let Some(expected) = case.expect.get("text").and_then(Value::as_str) {
        let actual = canonical_text(response);
        if actual != expected {
            return Err(format!("{where_}: text {actual:?}, expected {expected:?}"));
        }
    }

    if let Some(expected) = case.expect.get("finish_reason").and_then(Value::as_str) {
        let actual = response
            .choices
            .first()
            .and_then(|c| c.finish_reason.as_ref())
            .map(finish_reason_name);
        if actual.as_deref() != Some(expected) {
            return Err(format!(
                "{where_}: finish_reason {actual:?}, expected {expected:?}"
            ));
        }
    }

    if let Some(expected) = case.expect.get("reasoning_content").and_then(Value::as_str) {
        let actual = response
            .choices
            .first()
            .and_then(|choice| choice.message.reasoning_content.as_deref())
            .or_else(|| {
                response
                    .choices
                    .first()
                    .and_then(|choice| choice.reasoning_content.as_deref())
            });
        if actual != Some(expected) {
            return Err(format!(
                "{where_}: reasoning_content {actual:?}, expected {expected:?}"
            ));
        }
    }

    if let Some(expected) = case.expect.get("usage") {
        let usage = response
            .usage
            .as_ref()
            .ok_or_else(|| format!("{where_}: expected usage, got none"))?;
        for (field, actual) in [
            ("prompt_tokens", usage.prompt_tokens),
            ("completion_tokens", usage.completion_tokens),
            ("total_tokens", usage.total_tokens),
        ] {
            if let Some(want) = expected.get(field).and_then(Value::as_u64) {
                if u64::from(actual) != want {
                    return Err(format!("{where_}: usage.{field} {actual}, expected {want}"));
                }
            }
        }
    }

    if let Some(expected) = case.expect.get("tool_calls").and_then(Value::as_array) {
        let actual = &response
            .choices
            .first()
            .ok_or_else(|| format!("{where_}: no choices"))?
            .message
            .tool_calls;
        if actual.len() != expected.len() {
            return Err(format!(
                "{where_}: {} tool calls, expected {}",
                actual.len(),
                expected.len()
            ));
        }
        for (index, want) in expected.iter().enumerate() {
            let call = &actual[index];
            if let Some(name) = want.get("name").and_then(Value::as_str) {
                if call.function.name != name {
                    return Err(format!(
                        "{where_}: tool_calls[{index}].name {:?}, expected {name:?}",
                        call.function.name
                    ));
                }
            }
            if let Some(args) = want.get("arguments").and_then(Value::as_str) {
                if call.function.arguments != args {
                    return Err(format!(
                        "{where_}: tool_calls[{index}].arguments {:?}, expected {args:?}",
                        call.function.arguments
                    ));
                }
            }
            // The identifier a tool result must echo back. Unasserted, a decoder
            // that dropped or invented it passed every tool case in the corpus
            // while producing a conversation the model never sees a result for.
            if let Some(expected) = want.get("call_id").and_then(Value::as_str) {
                if call.id != expected {
                    return Err(format!(
                        "{where_}: tool_calls[{index}].call_id {:?}, expected {expected:?}",
                        call.id
                    ));
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// The Responses contract
//
// `openai_responses` decodes to `Response`, not `ChatResponse`, so it gets its
// own path. Mapping one onto the other to reuse the chat assertions is exactly
// the collapse the protocol split exists to prevent: it would make a passing
// case mean "we could squeeze Responses into a shape it does not have".
// ---------------------------------------------------------------------------

#[cfg(feature = "openai-responses")]
mod responses {
    use super::{Case, Frame};
    use llmserde_providers::responses::{
        OutputItem, Response, ResponseAccumulator, ResponseStreamEvent,
    };
    use serde_json::Value;

    pub fn decode_response(payload: &Value) -> Result<Response, String> {
        serde_json::from_value(payload.clone()).map_err(|error| error.to_string())
    }

    /// Decode a stream twice over: once as a caller would read it, and once
    /// from the deltas alone.
    ///
    /// Both must satisfy the case. A Responses stream ends with
    /// `response.completed` carrying the whole `output`, so checking only the
    /// caller's view makes every delta inert: an adversarial pass over this
    /// corpus proved it by deleting every `output_text.delta` frame, and by
    /// mutating the decoder to append the terminal restatement twice — the
    /// suite stayed green through both. A case that cannot fail for the reason
    /// it was written is not evidence, so the incremental path is asserted
    /// separately rather than trusted.
    pub fn decode_stream(frames: &[Frame]) -> Result<(Response, Response), String> {
        let mut accumulator = ResponseAccumulator::new();
        for frame in frames {
            let event: ResponseStreamEvent =
                serde_json::from_str(&frame.data).map_err(|error| error.to_string())?;
            accumulator
                .push(&event)
                .map_err(|error| error.to_string())?;
        }
        let from_deltas = accumulator
            .accumulated()
            .ok_or_else(|| "the stream carried no response envelope".to_owned())?;
        let as_a_caller_sees_it = accumulator
            .finish()
            .ok_or_else(|| "the stream produced no response envelope".to_owned())?;
        Ok((as_a_caller_sees_it, from_deltas))
    }

    /// Which expectations a given view of a stream is answerable for.
    ///
    /// `status` and `usage` reach a caller only on the terminal envelope --
    /// mid-stream the status is `in_progress` and usage is absent -- so the
    /// delta-only view is asked about text and tool calls, which are the things
    /// the deltas are actually carrying. Asking it about status would just
    /// assert that a stream is unfinished while it is unfinished.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Scope {
        /// Everything the case asserts.
        Whole,
        /// Only what the incremental events carry.
        DeltasOnly,
    }

    pub fn check(case: &Case, response: &Response, scope: Scope) -> Result<(), String> {
        let where_ = format!("{} ({})", case.path.display(), case.description);

        if let Some(expected) = case.expect.get("text").and_then(Value::as_str) {
            let actual = response.output_text();
            if actual != expected {
                return Err(format!("{where_}: text {actual:?}, expected {expected:?}"));
            }
        }

        if let Some(expected) = case
            .expect
            .get("status")
            .filter(|_| scope == Scope::Whole)
            .and_then(Value::as_str)
        {
            let actual = response
                .status
                .as_ref()
                .and_then(|status| serde_json::to_value(status).ok())
                .and_then(|value| value.as_str().map(str::to_owned));
            if actual.as_deref() != Some(expected) {
                return Err(format!(
                    "{where_}: status {actual:?}, expected {expected:?}"
                ));
            }
        }

        if let Some(expected) = case.expect.get("usage").filter(|_| scope == Scope::Whole) {
            let usage = response
                .usage
                .as_ref()
                .ok_or_else(|| format!("{where_}: expected usage, none reported"))?;
            for (key, actual) in [
                ("input_tokens", usage.input_tokens),
                ("output_tokens", usage.output_tokens),
                ("total_tokens", usage.total_tokens),
            ] {
                if let Some(want) = expected.get(key).and_then(Value::as_u64) {
                    if actual != want {
                        return Err(format!("{where_}: usage.{key} {actual}, expected {want}"));
                    }
                }
            }
        }

        if let Some(expected) = case.expect.get("tool_calls").and_then(Value::as_array) {
            let actual: Vec<&llmserde_providers::responses::ResponseFunctionCall> = response
                .output
                .iter()
                .filter_map(|item| match item {
                    OutputItem::FunctionCall(call) => Some(call),
                    _ => None,
                })
                .collect();
            if actual.len() != expected.len() {
                return Err(format!(
                    "{where_}: {} tool calls, expected {}",
                    actual.len(),
                    expected.len()
                ));
            }
            for (index, want) in expected.iter().enumerate() {
                let call = actual[index];
                for (key, got) in [
                    ("name", call.name.as_str()),
                    ("arguments", call.arguments.as_str()),
                    ("call_id", call.call_id.as_str()),
                ] {
                    if let Some(expected) = want.get(key).and_then(Value::as_str) {
                        if got != expected {
                            return Err(format!(
                                "{where_}: tool_calls[{index}].{key} {got:?}, expected {expected:?}"
                            ));
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn every_transcript_produces_its_canonical_values() {
    let cases = load_corpus();
    assert!(!cases.is_empty(), "the corpus must not be empty");

    let mut failures = Vec::new();
    // Only the `openai-responses` arm below pushes onto this, so without that
    // feature the binding is never mutated.
    #[allow(unused_mut)]
    let mut not_run: Vec<String> = Vec::new();
    for case in &cases {
        if case.protocol == "openai_responses" {
            // Without the feature there is no decoder, so the case genuinely
            // cannot run. It is counted and reported rather than skipped in
            // silence -- a suite that quietly checks 8 of 20 cases and prints
            // "ok" is how a corpus stops being evidence. This is the same
            // distinction `report.schema.json` draws between `not_run` and
            // `pass`.
            #[cfg(not(feature = "openai-responses"))]
            {
                not_run.push(case.path.display().to_string());
            }
            #[cfg(feature = "openai-responses")]
            {
                let decoded = match (&case.response, &case.stream) {
                    (Some(payload), None) => responses::decode_response(payload)
                        .map(|r| vec![("response", r, responses::Scope::Whole)]),
                    (None, Some(lines)) => responses::decode_stream(lines).map(|(seen, deltas)| {
                        vec![
                            ("stream", seen, responses::Scope::Whole),
                            (
                                "stream, from deltas alone",
                                deltas,
                                responses::Scope::DeltasOnly,
                            ),
                        ]
                    }),
                    _ => panic!(
                        "{}: a case sets exactly one of `response` or `stream`",
                        case.path.display()
                    ),
                };
                match decoded {
                    Ok(views) => {
                        for (view, response, scope) in views {
                            if let Err(message) = responses::check(case, &response, scope) {
                                failures.push(format!("[{view}] {message}"));
                            }
                        }
                    }
                    Err(error) => failures.push(format!(
                        "{} ({}): decode failed: {error}",
                        case.path.display(),
                        case.description
                    )),
                }
            }
            continue;
        }

        let decoded = match (&case.response, &case.stream) {
            (Some(payload), None) => decode_response(&case.protocol, &case.implementation, payload),
            (None, Some(lines)) => decode_stream(&case.protocol, &case.implementation, lines),
            _ => panic!(
                "{}: a case sets exactly one of `response` or `stream`",
                case.path.display()
            ),
        };

        match decoded {
            Ok(response) => {
                if let Err(message) = check(case, &response) {
                    failures.push(message);
                }
            }
            Err(error) => failures.push(format!(
                "{} ({}): decode failed: {error}",
                case.path.display(),
                case.description
            )),
        }
    }

    let report = build_report(&cases, &failures, &not_run);
    validate_report(&report);
    let out = std::env::var_os("LLMSERDE_CONFORMANCE_REPORT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("target/conformance-report.json")
        });
    std::fs::create_dir_all(out.parent().unwrap()).expect("report directory");
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n")
        .expect("write executed conformance report");

    if !not_run.is_empty() {
        eprintln!(
            "{} case(s) not run: the `openai-responses` feature is off, so this \
             build has no decoder for the `openai_responses` contract:\n  {}",
            not_run.len(),
            not_run.join("\n  ")
        );
    }

    assert!(
        failures.is_empty(),
        "{} of {} conformance cases failed:\n  {}",
        failures.len(),
        cases.len(),
        failures.join("\n  ")
    );
}

/// Write a `report.schema.json` document for this run.
///
/// Terminal output is for whoever is watching; this is for whatever reads the
/// result later. `not_run` rows are the reason it exists: a run that checked 8
/// of 20 cases and printed "ok" is indistinguishable from a clean sweep once
/// the scrollback is gone, and a badge generated from that would report a pass
/// the suite never earned.
fn build_report(cases: &[Case], failures: &[String], not_run: &[String]) -> Value {
    use sha2::{Digest, Sha256};

    let index_path = conformance_dir().join("index.json");
    let index_sha256 = std::fs::read(&index_path)
        .map(|bytes| format!("{:x}", Sha256::digest(&bytes)))
        .unwrap_or_default();
    let format_version: u64 = std::fs::read_to_string(&index_path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|index| index.get("format_version").and_then(Value::as_u64))
        .unwrap_or(0);

    // A case is named in a failure message by its path, so match on that rather
    // than threading a result out of the assertion loop.
    let failed = |path: &Path| {
        failures
            .iter()
            .find(|message| message.contains(&path.display().to_string()))
    };
    let skipped: Vec<&str> = not_run.iter().map(String::as_str).collect();

    let results: Vec<Value> = cases
        .iter()
        .map(|case| {
            let relative = case
                .path
                .strip_prefix(conformance_dir())
                .unwrap_or(&case.path)
                .display()
                .to_string();
            if skipped
                .iter()
                .any(|s| case.path.display().to_string() == *s)
            {
                return serde_json::json!({
                    "case": relative,
                    "status": "not_run",
                    "detail": "the `openai-responses` feature is off, so this build has no decoder \
                               for the `openai_responses` contract",
                });
            }
            match failed(&case.path) {
                Some(message) => serde_json::json!({
                    "case": relative,
                    "status": "fail",
                    "detail": message,
                }),
                // Selected-field assertions do not measure whole-payload preservation.
                None => serde_json::json!({
                    "case": relative,
                    "status": "pass",
                    "fidelity": "unknown",
                    "detail": "Selected-field assertions passed; preservation was not measured.",
                }),
            }
        })
        .collect();

    serde_json::json!({
        "reporter": concat!("llmserde-providers@", env!("CARGO_PKG_VERSION")),
        "corpus": { "format_version": format_version, "index_sha256": index_sha256 },
        "results": results,
    })
}

// Validate the actual result before writing it. A schema-only/filtered test
// must never fabricate a file claiming that decoding ran.
fn validate_report(report: &Value) {
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(conformance_dir().join("report.schema.json"))
            .expect("report.schema.json is committed"),
    )
    .expect("the schema is valid JSON");

    for result in report["results"].as_array().unwrap() {
        if result["status"] == "pass" {
            assert_eq!(
                result["fidelity"], "unknown",
                "selected assertions are not a preservation oracle"
            );
        }
    }
    let validator = jsonschema::validator_for(&schema).expect("the schema compiles");
    let errors: Vec<String> = validator
        .iter_errors(report)
        .map(|error| format!("{error} at {}", error.instance_path()))
        .collect();
    assert!(
        errors.is_empty(),
        "the emitted conformance report does not satisfy report.schema.json:\n  {}",
        errors.join("\n  ")
    );
}

/// The corpus is only evidence if it actually covers every contract the crate
/// claims to speak.
#[test]
fn the_corpus_covers_every_supported_protocol() {
    let cases = load_corpus();
    let mut seen: Vec<&str> = cases.iter().map(|c| c.protocol.as_str()).collect();
    seen.sort_unstable();
    seen.dedup();

    for required in [
        "openai_chat",
        "anthropic_messages",
        "google_generate_content",
        "ollama_native",
    ] {
        assert!(
            seen.contains(&required),
            "no conformance case covers protocol `{required}`; the corpus covers {seen:?}"
        );
    }
}

/// An implementation that speaks a contract it did not define is the evidence
/// worth having, so the corpus must keep at least one such case.
///
/// Without this the corpus can quietly decay into "each vendor, decoded by its
/// own adapter", which proves only that the adapters match the fixtures written
/// for them. `llama_cpp` speaking `openai_chat` is the shape that says
/// something: a contract held across an implementation that does not own it.
#[test]
fn the_corpus_proves_at_least_one_cross_implementation_claim() {
    let cases = load_corpus();
    let cross: Vec<(&str, &str)> = cases
        .iter()
        .map(|case| (case.protocol.as_str(), case.implementation.as_str()))
        .filter(|(protocol, implementation)| {
            !protocol.starts_with(implementation) && !protocol.contains(implementation)
        })
        .collect();

    assert!(
        !cross.is_empty(),
        "every case is an implementation decoded by its own adapter; \
         the corpus proves nothing about contracts holding across implementations"
    );
}

/// Every case must declare where its payload came from, so a reader can check
/// it against the vendor rather than trusting it.
#[test]
fn every_case_cites_its_source() {
    for case in load_corpus() {
        let text = std::fs::read_to_string(&case.path).expect("readable");
        let value: Value = serde_json::from_str(&text).expect("valid JSON");
        let source = value.get("source").and_then(Value::as_str).unwrap_or("");
        assert!(
            !source.trim().is_empty(),
            "{} has no `source`; a fixture with no provenance is not evidence",
            case.path.display()
        );
    }
}

// ---------------------------------------------------------------------------
// The corpus as a published artefact
// ---------------------------------------------------------------------------
//
// These do not test this crate. They test that the corpus stays usable by an
// implementation that has never seen this crate: a stated format, a stated
// transport, and an index that lists what is actually there.

fn conformance_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance")
}

#[test]
fn provider_registry_has_scoped_evidence_and_resolvable_sources() {
    let registry: Value =
        serde_json::from_str(include_str!("../conformance/provider-registry.json")).unwrap();
    let schema: Value =
        serde_json::from_str(include_str!("../conformance/provider-registry.schema.json")).unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    validator.validate(&registry).unwrap();
    let mut ids = BTreeSet::new();
    for row in registry["surfaces"].as_array().unwrap() {
        assert!(
            ids.insert(row["id"].as_str().unwrap()),
            "duplicate surface id"
        );
        if let Some(review) = row["review"].as_str() {
            assert!(registry["reviewed_declarations"].get(review).is_some());
        }
        let observations = row["evidence"].as_array().unwrap();
        for reference in
            std::iter::once(&row["source"]).chain(observations.iter().map(|e| &e["source"]))
        {
            let source = reference.as_str().unwrap();
            if !source.starts_with("https://") {
                let path = source.split('#').next().unwrap();
                assert!(
                    Path::new(env!("CARGO_MANIFEST_DIR")).join(path).is_file(),
                    "{source}"
                );
            }
        }
    }
    let mut altered = registry.clone();
    altered["surfaces"][0]["evidence"][0]["kind"] = "adopted".into();
    assert!(!validator.is_valid(&altered));
    altered = registry;
    altered["reviewed_declarations"]["google"]["revision"] = "main".into();
    assert!(!validator.is_valid(&altered));
}

#[test]
fn every_case_validates_against_the_published_schema() {
    let schema_path = conformance_dir().join("case.schema.json");
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(&schema_path).expect("the case schema is committed"),
    )
    .expect("the case schema is valid JSON");
    let validator = jsonschema::validator_for(&schema).expect("the case schema compiles");

    let mut failures = Vec::new();
    for case in load_corpus() {
        let value: Value =
            serde_json::from_str(&std::fs::read_to_string(&case.path).expect("readable"))
                .expect("valid JSON");
        for error in validator.iter_errors(&value) {
            failures.push(format!(
                "{} at {}: {error}",
                case.path.display(),
                error.instance_path()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "cases do not match `conformance/case.schema.json`. A consumer in \
         another language validates against that file, so a case it rejects is \
         a case they cannot run:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn the_published_index_lists_what_is_actually_there() {
    let index: Value = serde_json::from_str(
        &std::fs::read_to_string(conformance_dir().join("index.json"))
            .expect("the index is committed"),
    )
    .expect("the index is valid JSON");

    let listed: BTreeSet<String> = index["cases"]
        .as_array()
        .expect("`cases` is an array")
        .iter()
        .map(|case| case["path"].as_str().expect("a case path").to_owned())
        .collect();

    let on_disk: BTreeSet<String> = load_corpus()
        .iter()
        .map(|case| {
            case.path
                .strip_prefix(conformance_dir())
                .expect("cases live under conformance/")
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();

    assert_eq!(
        listed, on_disk,
        "conformance/index.json is out of step with the corpus. It is what a \
         consumer fetches instead of walking the tree, so a case missing from \
         it is a case nobody outside this repository will run.\n\
         Regenerate: python3 scripts/build-conformance-index.py"
    );

    // The hashes are what let a consumer notice a case changed without diffing
    // every file, so a stale one is worse than none.
    for case in index["cases"].as_array().expect("`cases` is an array") {
        let path = conformance_dir().join(case["path"].as_str().expect("a case path"));
        let bytes = std::fs::read(&path).expect("readable case");
        let digest = format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&bytes));
        assert_eq!(
            case["sha256"].as_str(),
            Some(digest.as_str()),
            "{} does not match its recorded sha256",
            path.display()
        );
    }
}

#[test]
fn every_stream_case_declares_its_transport() {
    // Frames are payloads, not raw bytes: an SSE consumer has to know they are
    // `data:` values and an NDJSON consumer has to know they are whole lines.
    // Leaving it implicit meant the corpus was only replayable by someone who
    // already knew which provider used which.
    for case in load_corpus() {
        if case.stream.is_none() {
            continue;
        }
        assert!(
            matches!(case.transport.as_deref(), Some("sse" | "ndjson")),
            "{} streams but declares no transport",
            case.path.display()
        );
    }
}

#[test]
fn report_failures_and_missing_features_cannot_claim_a_complete_pass() {
    let cases = load_corpus();
    let failed = vec![format!(
        "{}: deliberately wrong decoder",
        cases[0].path.display()
    )];
    let not_run = vec![cases[1].path.display().to_string()];
    let report = build_report(&cases, &failed, &not_run);
    validate_report(&report);
    assert_eq!(report["results"][0]["status"], "fail");
    assert_eq!(report["results"][1]["status"], "not_run");
    // This test deliberately does not write an execution report.
}
