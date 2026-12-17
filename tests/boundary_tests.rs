//! Replays the MCP-boundary suite through the Rust parser and validator.
//!
//! ```text
//! proposed fragments → concatenate → parse_with_report → validate against the
//!                      ORIGINAL inputSchema → admission → dispatch → the
//!                      recorded tools/call reply → interaction, result, outcome
//! ```
//!
//! Five decisions, kept apart. Admission judges the model's arguments and
//! nothing else. Dispatch says whether a request reached the wire. Interaction
//! says how far the exchange with the tool got. Result says whether a
//! `tools/call` result was received at all. Outcome says whether that result
//! is an application-usable value — `succeeded`, `failed` (a delivered,
//! answered call whose content is feedback for the model, never application
//! data), or `none`. Nothing here talks to a server: a case's `response` IS
//! the recorded reply, an `input_required` reply means the request was sent
//! and the tool has not finished — never that dispatch was refused — and a
//! `complete` reply with `is_error: true` means a result IS available and it
//! is unsuccessful, never that no result exists.
//!
//! Every case in `conformance/boundary/cases/` is a tool binding, a proposal
//! and the decision a host is expected to reach. Unlike the provider corpus,
//! whose expectations are observations about a vendor contract, these are
//! policy decisions — see that directory's README. A case failing here means
//! this implementation and the recorded decision disagree, which is either a
//! bug or an argument to have; it is never a report about a vendor.
//!
//! The Python replay in `conformance/examples/replay.py --suite boundary`
//! decides the same cases independently. The two are checked against the cases,
//! not against each other.

use llmserde::{parse_with_report, ParseConfig};
use serde_json::Value;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Suite loading
// ---------------------------------------------------------------------------

struct BoundaryCase {
    /// Path as `index.json` spells it, relative to the suite root.
    path: String,
    bytes: Vec<u8>,
    value: Value,
}

fn suite_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance/boundary")
}

fn load_suite() -> Vec<BoundaryCase> {
    let cases_dir = suite_root().join("cases");
    let entries = std::fs::read_dir(&cases_dir).unwrap_or_else(|error| {
        panic!("boundary suite missing at {}: {error}", cases_dir.display())
    });

    let mut cases = Vec::new();
    for entry in entries {
        let path = entry.expect("readable boundary case").path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let bytes = std::fs::read(&path).expect("readable boundary case file");
        let value: Value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|error| panic!("{} is not valid JSON: {error}", path.display()));
        cases.push(BoundaryCase {
            path: format!(
                "cases/{}",
                path.file_name().expect("file name").to_string_lossy()
            ),
            bytes,
            value,
        });
    }

    cases.sort_by(|a, b| a.path.cmp(&b.path));
    assert!(!cases.is_empty(), "the boundary suite has no cases");
    cases
}

fn suite_index() -> Value {
    let path = suite_root().join("index.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{} is unreadable: {error}", path.display()));
    serde_json::from_str(&text).expect("the boundary index is valid JSON")
}

// ---------------------------------------------------------------------------
// The decision
// ---------------------------------------------------------------------------

/// What one host decided about one proposal. Each field is a separate fact:
/// collapsing "the parser never ran" into "the schema failed" would let one
/// refusal stand in for another, which is exactly what the suite exists to stop.
#[derive(Debug, PartialEq, Eq)]
struct Decision {
    parser_status: &'static str,
    parser_code: Option<String>,
    schema: &'static str,
    admission: &'static str,
    dispatch: &'static str,
    interaction: &'static str,
    /// Whether a `tools/call` result was received back from the server, independent
    /// of whether it is usable.
    result: &'static str,
    /// Whether that result is an application-usable value: `succeeded`, `failed`
    /// (a delivered, answered call whose content is feedback for the model, never
    /// application data), or `none` (no result was ever received).
    outcome: &'static str,
}

impl Decision {
    /// Nothing was admitted, so nothing was sent and nothing came back. The
    /// consequences are still recorded separately: `not_sent` is a fact about
    /// the wire, `not_started` about the exchange, `unavailable`/`none` about
    /// what the model can be told.
    fn not_admitted(
        parser_status: &'static str,
        parser_code: Option<String>,
        schema: &'static str,
    ) -> Self {
        Decision {
            parser_status,
            parser_code,
            schema,
            admission: "refused",
            dispatch: "not_sent",
            interaction: "not_started",
            result: "unavailable",
            outcome: "none",
        }
    }
}

/// The argument text a host would parse, and whether the generation terminated.
///
/// Fragments concatenate in arrival order and nothing else: no fragment is
/// individually parseable, so any other reassembly invents content.
fn proposal_text(proposal: &Value) -> (String, bool) {
    if let Some(arguments) = proposal.get("arguments").and_then(Value::as_str) {
        return (arguments.to_owned(), true);
    }
    let fragments = proposal["fragments"]
        .as_array()
        .expect("a fragment proposal carries an array");
    let text = fragments
        .iter()
        .map(|fragment| fragment.as_str().expect("a fragment is a string"))
        .collect::<String>();
    (
        text,
        proposal["terminal"]
            .as_bool()
            .expect("a fragment proposal states whether the generation terminated"),
    )
}

/// Validate against the **original** advertised schema, never a projection.
///
/// A schema the validator refuses to build is `not_run`, not `passed`: a
/// boundary that treats an unenforceable schema as satisfied has dropped the
/// check, and a projection that strips the offending keyword does it quietly.
fn validate_original(schema: &Value, value: &Value) -> &'static str {
    let validator = match jsonschema::options()
        .with_draft(jsonschema::Draft::Draft202012)
        .should_validate_formats(false)
        .build(schema)
    {
        Ok(validator) => validator,
        Err(_) => return "not_run",
    };
    if validator.is_valid(value) {
        "passed"
    } else {
        "failed"
    }
}

fn decide(case: &Value) -> Decision {
    let proposal = &case["proposal"];
    let (text, terminal) = proposal_text(proposal);

    // A syntactically complete prefix is not a completed generation. Refused
    // here means refused before the parser ever saw the text.
    if !terminal {
        return Decision::not_admitted("not_run", None, "not_run");
    }

    // Whole-input strict JSON: repair off, nested salvage off, duplicate
    // members rejected, competing candidates rejected. `ParseConfig::new()`
    // and nothing else.
    let value = match parse_with_report::<Value>(&text, ParseConfig::new()) {
        Ok(parsed) => {
            assert_eq!(
                parsed.report.disposition, "accepted",
                "ParseConfig::new() must not recover a value: {text}"
            );
            parsed.value
        }
        Err(rejection) => {
            let code = rejection.error["code"]
                .as_str()
                .unwrap_or("parse_failed")
                .to_owned();
            return Decision::not_admitted("rejected", Some(code), "not_run");
        }
    };

    let schema = validate_original(&case["tool"]["input_schema"], &value);
    if schema != "passed" {
        return Decision::not_admitted("accepted", None, schema);
    }

    // Admitted, so the request goes out. Everything below is the server's
    // answer, read off the reply the case recorded — this replay speaks to no
    // server. An absent `response` on a sent request records an ordinary
    // completed result.
    let response = case.get("response");
    let result_type = response
        .and_then(|response| response.get("result_type"))
        .and_then(Value::as_str)
        .unwrap_or("complete");
    // A tool execution error is not a third resultType: it is a `complete`
    // result with `is_error: true`. Conflating it with an absent result would
    // lose the fact that the request was delivered and answered.
    let is_error = response
        .and_then(|response| response.get("is_error"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (interaction, result, outcome) = match result_type {
        "complete" if is_error => ("error", "available", "failed"),
        "complete" => ("completed", "available", "succeeded"),
        // Not completion, and not a refused dispatch: the call was delivered
        // and the tool needs more input before it finishes.
        "input_required" => ("awaiting_input", "unavailable", "none"),
        other => panic!("unknown recorded tools/call result type: {other}"),
    };

    Decision {
        parser_status: "accepted",
        parser_code: None,
        schema,
        admission: "allowed",
        dispatch: "sent",
        interaction,
        result,
        outcome,
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn every_boundary_case_reaches_its_expected_decision() {
    let mut failures = Vec::new();

    for case in load_suite() {
        let expect = &case.value["expect"];
        let decision = decide(&case.value);

        let expected_status = expect["parser"]["status"]
            .as_str()
            .expect("an expected parser status");
        if decision.parser_status != expected_status {
            failures.push(format!(
                "{}: parser {} but the case expects {}",
                case.path, decision.parser_status, expected_status
            ));
        }
        let expected_code = expect["parser"].get("code").and_then(Value::as_str);
        if decision.parser_code.as_deref() != expected_code {
            failures.push(format!(
                "{}: parser code {:?} but the case expects {:?}",
                case.path, decision.parser_code, expected_code
            ));
        }
        // Each decision is compared on its own. A host that refuses to
        // dispatch an `input_required` exchange, or that calls an unfinished
        // interaction a completed one, is wrong in a way a single verdict
        // would hide.
        for (name, decided) in [
            ("schema", decision.schema),
            ("admission", decision.admission),
            ("dispatch", decision.dispatch),
            ("interaction", decision.interaction),
            ("result", decision.result),
            ("outcome", decision.outcome),
        ] {
            let expected = expect[name]
                .as_str()
                .unwrap_or_else(|| panic!("{}: the case states no expected {name}", case.path));
            if decided != expected {
                failures.push(format!(
                    "{}: {name} {} but the case expects {} ({})",
                    case.path,
                    decided,
                    expected,
                    expect["reason"].as_str().unwrap_or_default()
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "this host and the recorded boundary decisions disagree. Each of these \
         is either a bug here or a decision to argue on the merits; neither is \
         a report about a vendor:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn only_admissible_proposals_reach_the_tool() {
    let sent: Vec<String> = load_suite()
        .into_iter()
        .filter(|case| decide(&case.value).dispatch == "sent")
        .map(|case| case.path)
        .collect();

    // Four proposals are admitted and reach the wire; every other case is
    // refused before it. If a refusal ever stops being load-bearing, this is
    // what notices.
    assert_eq!(
        sent,
        vec![
            "cases/case1_accepted.json".to_owned(),
            "cases/case7_declared_draft_2020_12.json".to_owned(),
            "cases/case8_input_required_result.json".to_owned(),
            "cases/case9_error_result.json".to_owned(),
        ],
        "an unexpected set of proposals is admissible"
    );
}

#[test]
fn a_sent_call_is_not_a_finished_one() {
    // The distinction the suite exists to make since case 8: dispatch and
    // completion are different facts. Three cases put a request on the wire
    // beyond the two that finish successfully; a tool-reported error (case 9)
    // also yields an available result, just not a successful one, so
    // `with_result` below tracks only the `succeeded` outcomes.
    let mut awaiting = 0;
    let mut errored = 0;
    let mut with_result = Vec::new();

    for case in load_suite() {
        let decision = decide(&case.value);
        assert_eq!(
            decision.dispatch == "not_sent",
            decision.interaction == "not_started",
            "{}: a request that was never sent is the only thing that never started",
            case.path
        );
        // A result was received for a completed OR an errored interaction:
        // case 9's tool-reported error is not the same as no result at all.
        assert_eq!(
            decision.result == "available",
            matches!(decision.interaction, "completed" | "error"),
            "{}: only a completed or errored interaction has a received result",
            case.path
        );
        // Only an available result carries an application-usable outcome; a
        // call that never got a result has none to report.
        assert_eq!(
            decision.outcome != "none",
            decision.result == "available",
            "{}: only an available result has a non-`none` outcome",
            case.path
        );
        // `succeeded` and `failed` are the only two outcomes an available
        // result can carry, and each is tied to exactly one interaction: a
        // failed outcome's content is feedback for the model, never
        // application data, so it must never be mistaken for `succeeded`.
        assert_eq!(
            decision.outcome == "succeeded",
            decision.interaction == "completed",
            "{}: only a completed interaction succeeds",
            case.path
        );
        assert_eq!(
            decision.outcome == "failed",
            decision.interaction == "error",
            "{}: only an errored interaction fails, and a failed outcome never yields application data",
            case.path
        );
        match decision.interaction {
            "awaiting_input" => awaiting += 1,
            "error" => errored += 1,
            "completed" => with_result.push(case.path.clone()),
            _ => {}
        }
        // An input_required reply is not a refusal to dispatch. Anything that
        // reached the tool stays reported as having reached it.
        if decision.interaction == "awaiting_input" {
            assert_eq!(
                decision.dispatch, "sent",
                "{}: input_required means the request WAS sent",
                case.path
            );
            assert_eq!(decision.admission, "allowed", "{}", case.path);
        }
    }

    assert_eq!(
        awaiting, 1,
        "the suite no longer covers an unfinished exchange"
    );
    assert_eq!(
        errored, 1,
        "the suite no longer covers a tool-reported error"
    );
    assert_eq!(
        with_result,
        vec![
            "cases/case1_accepted.json".to_owned(),
            "cases/case7_declared_draft_2020_12.json".to_owned(),
        ],
        "an unexpected set of exchanges yields a final result"
    );
}

#[test]
fn boundary_cases_match_their_schema() {
    let path = suite_root().join("boundary.case.schema.json");
    let schema: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("readable"))
        .expect("the boundary case schema is valid JSON");
    let validator = jsonschema::validator_for(&schema).expect("the boundary case schema compiles");

    let mut failures = Vec::new();
    for case in load_suite() {
        for error in validator.iter_errors(&case.value) {
            failures.push(format!(
                "{} at {}: {error}",
                case.path,
                error.instance_path()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "cases do not match `conformance/boundary/boundary.case.schema.json`. A \
         consumer in another language validates against that file, so a case it \
         rejects is a case they cannot run:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn the_boundary_index_lists_exactly_what_is_on_disk() {
    use sha2::{Digest, Sha256};

    let index = suite_index();
    let entries = index["cases"].as_array().expect("indexed cases");
    let cases = load_suite();

    assert_eq!(
        index["case_count"].as_u64(),
        Some(entries.len() as u64),
        "the boundary index's own count disagrees with its entries"
    );
    assert_eq!(
        entries.len(),
        cases.len(),
        "the boundary index and `cases/` list different numbers of cases. \
         Regenerate: python3 scripts/build-conformance-index.py --suite boundary"
    );

    for (entry, case) in entries.iter().zip(&cases) {
        assert_eq!(
            entry["path"].as_str(),
            Some(case.path.as_str()),
            "the boundary index is out of order or names a case that is not there"
        );
        let digest = format!("{:x}", Sha256::digest(&case.bytes));
        assert_eq!(
            entry["sha256"].as_str(),
            Some(digest.as_str()),
            "{} changed without its index entry. Regenerate: \
             python3 scripts/build-conformance-index.py --suite boundary",
            case.path
        );
        assert_eq!(
            entry["tool"].as_str(),
            case.value["tool"]["name"].as_str(),
            "{}: the index names a different bound tool",
            case.path
        );
        assert_eq!(
            entry["protocol_revision"].as_str(),
            case.value["protocol_revision"].as_str(),
            "{}: the index names a different protocol revision",
            case.path
        );
    }
}

#[test]
fn the_boundary_suite_leaves_the_provider_corpus_alone() {
    // The suites share a directory tree and nothing else. A boundary case that
    // leaked into the corpus index would be counted as provider evidence,
    // which is the one thing it is not.
    let corpus: Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance/index.json"),
        )
        .expect("readable corpus index"),
    )
    .expect("the corpus index is valid JSON");

    for entry in corpus["cases"].as_array().expect("corpus cases") {
        let path = entry["path"].as_str().unwrap_or_default();
        assert!(
            !path.starts_with("boundary/"),
            "a boundary case appears in the provider corpus index: {path}"
        );
    }

    let index = suite_index();
    assert_eq!(index["schema"].as_str(), Some("boundary.case.schema.json"));
    assert_ne!(
        index["schema"].as_str(),
        corpus["schema"].as_str(),
        "the two suites must not share a case schema"
    );
}
