//! The Responses surface against OpenAI's own published payloads.
//!
//! Every fixture in `tests/fixtures/responses/` is copied verbatim from the
//! example responses in OpenAI's published OpenAPI specification
//! (`github.com/openai/openai-openapi`, `openapi.json`, the `x-oaiMeta`
//! examples on `POST /responses`). None of them was produced by this crate.
//!
//! That provenance is the point. An earlier audit of this family found the
//! suite green while genuine OpenAI, Gemini and Anthropic payloads were being
//! rejected, because the fixtures had been written to agree with the
//! implementation. A fixture derived from our own output cannot detect that our
//! output is wrong.

#![cfg(feature = "openai-responses")]

use llmserde_providers::responses::{
    OutputItem, Response, ResponseAccumulator, ResponseStatus, ResponseStreamEvent,
};

fn fixture(name: &str) -> String {
    std::fs::read_to_string(format!("tests/fixtures/responses/{name}"))
        .unwrap_or_else(|e| panic!("reading fixture {name}: {e}"))
}

fn parse(name: &str) -> Response {
    serde_json::from_str(&fixture(name)).unwrap_or_else(|e| panic!("decoding fixture {name}: {e}"))
}

#[test]
fn a_text_response_decodes_to_its_text() {
    let response = parse("text_input.json");

    assert_eq!(response.status, Some(ResponseStatus::Completed));
    assert_eq!(response.model, "gpt-6-astra");
    assert_eq!(response.output.len(), 1);
    assert!(response.output_text().starts_with("In a peaceful grove"));

    let usage = response.usage.as_ref().expect("the example reports usage");
    assert_eq!(usage.input_tokens, 36);
    assert!(usage.total_tokens >= usage.input_tokens + usage.output_tokens - 1);
}

#[test]
fn a_function_call_keeps_its_call_id_and_unparsed_arguments() {
    let response = parse("functions.json");

    let calls = response.function_calls();
    assert_eq!(calls.len(), 1);
    let call = calls[0];

    assert_eq!(call.name, "get_current_weather");
    // `call_id` is what a tool result must echo. `id` names the output item and
    // is a different string; sending the wrong one is silently accepted by the
    // provider and produces a model that never sees its result.
    assert_eq!(call.call_id, "call_unLAR8MvFNptuiZK6K6HCy5k");
    assert_eq!(
        call.id,
        "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0"
    );
    assert_ne!(call.call_id, call.id);

    // Arguments stay the string the provider sent. Parsing here would take away
    // the caller's chance to repair output that is not valid JSON -- which is
    // the entire reason `llmserde` exists.
    assert_eq!(
        call.arguments,
        r#"{"location":"Boston, MA","unit":"celsius"}"#
    );
}

#[test]
fn an_unmodelled_output_item_survives_a_round_trip() {
    // The web-search example contains a `web_search_call` item, which this
    // crate deliberately does not model. It must retain the same JSON value: the
    // failure this guards against is `#[serde(other)]`, which matched the tag
    // and discarded the object, so re-encoding an item OpenAI had just sent
    // produced `{"type":"unknown"}`.
    let raw = fixture("web_search.json");
    let response: Response = serde_json::from_str(&raw).expect("decodes");

    let kinds: Vec<&str> = response
        .output
        .iter()
        .map(|item| match item {
            OutputItem::Message(_) => "message",
            OutputItem::Reasoning(_) => "reasoning",
            OutputItem::FunctionCall(_) => "function_call",
            OutputItem::Unknown(value) => value
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?"),
            _ => "?",
        })
        .collect();
    assert!(
        kinds.contains(&"web_search_call"),
        "expected an unmodelled web_search_call, got {kinds:?}"
    );

    let original: serde_json::Value = serde_json::from_str(&raw).expect("raw parses");
    let round_tripped = serde_json::to_value(&response).expect("re-encodes");
    assert_eq!(
        original.get("output"),
        round_tripped.get("output"),
        "an unmodelled output item must survive verbatim"
    );
}

#[test]
fn the_whole_envelope_round_trips_including_unmodelled_fields() {
    // `parallel_tool_calls`, `truncation`, `service_tier`, `reasoning`, `store`
    // and the rest are not modelled. They still have to come back.
    let raw = fixture("text_input.json");
    let response: Response = serde_json::from_str(&raw).expect("decodes");
    let original: serde_json::Value = serde_json::from_str(&raw).expect("raw parses");
    let round_tripped = serde_json::to_value(&response).expect("re-encodes");

    assert_eq!(
        original, round_tripped,
        "the response envelope must round-trip verbatim"
    );
}

/// Split the vendor SSE fixture into its `data:` payloads.
fn stream_events(name: &str) -> Vec<ResponseStreamEvent> {
    fixture(name)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| {
            serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("decoding stream event {data}: {e}"))
        })
        .collect()
}

#[test]
fn the_documented_stream_lifecycle_decodes_in_full() {
    let events = stream_events("streaming.sse");
    assert_eq!(events.len(), 9, "the vendor example carries nine events");

    // Nothing in the documented flow may fall through to Unknown: these are the
    // events every Responses stream is built from.
    for event in &events {
        assert!(
            !matches!(event, ResponseStreamEvent::Unknown(_)),
            "a documented lifecycle event decoded as Unknown: {event:?}"
        );
    }

    assert!(matches!(events[0], ResponseStreamEvent::Created { .. }));
    assert!(events.last().expect("terminal").is_terminal());
}

#[test]
fn folding_the_documented_stream_reproduces_the_final_response() {
    let events = stream_events("streaming.sse");

    let mut accumulator = ResponseAccumulator::new();
    for event in &events {
        accumulator.push(event).expect("folds");
    }

    assert!(
        !accumulator.saw_sequence_gap(),
        "the vendor example has contiguous sequence numbers"
    );

    let terminal = events
        .last()
        .and_then(ResponseStreamEvent::terminal_response)
        .expect("the example ends with response.completed")
        .clone();
    let folded = accumulator.finish().expect("produces a response");

    assert_eq!(
        folded.output_text(),
        terminal.output_text(),
        "the text assembled from deltas must match what the terminal event reports"
    );
    assert_eq!(folded.id, terminal.id);
}

#[test]
fn text_is_available_before_the_stream_ends() {
    // What a caller shows a user mid-answer, and what survives a stream that
    // dies before its terminal event.
    let events = stream_events("streaming.sse");
    let mut accumulator = ResponseAccumulator::new();

    let mut seen_text_before_terminal = false;
    for event in &events {
        if event.is_terminal() {
            break;
        }
        accumulator.push(event).expect("folds");
        if !accumulator.text_so_far().is_empty() {
            seen_text_before_terminal = true;
        }
    }

    assert!(
        seen_text_before_terminal,
        "deltas must be readable before the terminal event arrives"
    );
    let partial = accumulator
        .finish()
        .expect("a broken stream still yields what arrived");
    assert!(!partial.output_text().is_empty());
}

/// Every response example OpenAI publishes for this endpoint.
///
/// Listed explicitly rather than globbed: a fixture that silently stops being
/// exercised because a directory listing changed is the kind of gap this suite
/// exists to prevent.
const VENDOR_RESPONSES: &[&str] = &[
    "text_input.json",
    "image_input.json",
    "file_input.json",
    "web_search.json",
    "file_search.json",
    "functions.json",
    "reasoning.json",
];

#[test]
fn every_published_example_round_trips_as_the_same_json_value() {
    // The claim is protocol fidelity, so it is checked against the whole set
    // rather than the three examples the other tests happen to read. Built-in
    // tool calls, file citations, image and file inputs and reasoning items are
    // all unmodelled or partly modelled here, and all of them must survive.
    for name in VENDOR_RESPONSES {
        let raw = fixture(name);
        let response: Response =
            serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{name} decodes: {e}"));
        let original: serde_json::Value = serde_json::from_str(&raw).expect("raw parses");
        let round_tripped = serde_json::to_value(&response).expect("re-encodes");
        assert_eq!(original, round_tripped, "{name} did not round-trip");
    }
}

#[test]
fn no_published_example_decodes_its_whole_output_as_unknown() {
    // A guard against the opposite failure: `Unknown` preserving everything
    // would make the round-trip test pass while the crate understood nothing.
    // At least one example must produce each modelled item kind.
    let mut saw_message = false;
    let mut saw_function_call = false;

    for name in VENDOR_RESPONSES {
        let response: Response = serde_json::from_str(&fixture(name)).expect("decodes");
        for item in &response.output {
            match item {
                OutputItem::Message(_) => saw_message = true,
                OutputItem::FunctionCall(_) => saw_function_call = true,
                _ => {}
            }
        }
    }

    assert!(saw_message, "no example produced a modelled message item");
    assert!(
        saw_function_call,
        "no example produced a modelled function_call item"
    );
}

#[test]
fn a_refusal_is_readable_without_walking_the_output_tree() {
    let response: Response = serde_json::from_str(
        r#"{"id":"resp_1","object":"response","created_at":1,"error":null,
            "incomplete_details":null,"status":"completed","output":[
              {"type":"message","id":"msg_1","role":"assistant","status":"completed",
               "content":[{"type":"refusal","refusal":"I cannot help with that."}]}]}"#,
    )
    .expect("decodes");

    assert_eq!(response.refusal(), Some("I cannot help with that."));
    assert_eq!(
        response.output_text(),
        "",
        "a refusal is not text; reporting it as text would hide the decline"
    );
}

#[test]
fn a_gap_in_sequence_numbers_is_reported() {
    // SSE gives no delivery guarantee. A dropped delta is otherwise
    // indistinguishable from a model that generated less.
    let events: Vec<ResponseStreamEvent> = [
        r#"{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"a","sequence_number":1}"#,
        r#"{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"c","sequence_number":5}"#,
    ]
    .iter()
    .map(|raw| serde_json::from_str(raw).expect("decodes"))
    .collect();

    let mut accumulator = ResponseAccumulator::new();
    for event in &events {
        accumulator.push(event).expect("folds");
    }

    assert!(accumulator.saw_sequence_gap());
    assert_eq!(accumulator.text_so_far(), "ac");
}

#[test]
fn lifecycle_status_identity_and_terminal_state_must_agree() {
    use llmserde_providers::responses::ResponseAccumulateError;

    let event = |kind: &str, status: &str, id: &str, sequence_number: u64| {
        serde_json::from_value::<ResponseStreamEvent>(serde_json::json!({
            "type": kind,
            "response": {
                "id": id,
                "status": status,
                "output": [],
                "error": null,
                "incomplete_details": null
            },
            "sequence_number": sequence_number
        }))
        .unwrap()
    };

    let mut valid = ResponseAccumulator::new();
    valid
        .push(&event("response.in_progress", "in_progress", "r1", 0))
        .unwrap();
    valid
        .push(&event("response.completed", "completed", "r1", 1))
        .unwrap();
    assert_eq!(
        valid.finish().unwrap().status,
        Some(ResponseStatus::Completed)
    );

    for (kind, status) in [
        ("response.completed", "failed"),
        ("response.failed", "completed"),
        ("response.incomplete", "completed"),
        ("response.in_progress", "completed"),
    ] {
        let error = ResponseAccumulator::new()
            .push(&event(kind, status, "r1", 0))
            .unwrap_err();
        assert!(matches!(
            error,
            ResponseAccumulateError::LifecycleContradiction { .. }
        ));
    }

    let mut changed = ResponseAccumulator::new();
    changed
        .push(&event("response.in_progress", "in_progress", "r1", 0))
        .unwrap();
    assert!(matches!(
        changed
            .push(&event("response.completed", "completed", "r2", 1))
            .unwrap_err(),
        ResponseAccumulateError::ConflictingResponseIdentity
    ));

    let mut terminated = ResponseAccumulator::new();
    terminated
        .push(&event("response.completed", "completed", "r1", 0))
        .unwrap();
    assert!(matches!(
        terminated
            .push(&event("response.completed", "completed", "r1", 1))
            .unwrap_err(),
        ResponseAccumulateError::EventAfterTerminal
    ));
}

#[test]
fn provider_error_is_terminal_and_cannot_be_hidden_by_later_success() {
    use llmserde_providers::responses::ResponseAccumulateError;
    let error_event: ResponseStreamEvent = serde_json::from_value(serde_json::json!({
        "type": "error",
        "code": "provider_error",
        "message": "redacted",
        "sequence_number": 0
    }))
    .unwrap();
    let completed: ResponseStreamEvent = serde_json::from_value(serde_json::json!({
        "type": "response.completed",
        "response": {
            "id": "r1",
            "status": "completed",
            "output": [],
            "error": null,
            "incomplete_details": null
        },
        "sequence_number": 1
    }))
    .unwrap();
    let mut accumulator = ResponseAccumulator::new();
    assert!(matches!(
        accumulator.push(&error_event).unwrap_err(),
        ResponseAccumulateError::ProviderTerminalError
    ));
    assert!(matches!(
        accumulator.push(&completed).unwrap_err(),
        ResponseAccumulateError::EventAfterTerminal
    ));
}

#[test]
fn a_hostile_output_index_is_refused_rather_than_allocated() {
    // The chat decoder learned this the hard way: an index cast straight to
    // `usize` let one field size a multi-billion-element allocation.
    let event: ResponseStreamEvent = serde_json::from_str(
        r#"{"type":"response.output_text.delta","item_id":"m","output_index":4294967295,
            "content_index":0,"delta":"x","sequence_number":1}"#,
    )
    .expect("decodes");

    let mut accumulator = ResponseAccumulator::new();
    let error = accumulator.push(&event).expect_err("refused");
    assert!(matches!(
        error,
        llmserde_providers::responses::ResponseAccumulateError::OutputIndex { .. }
    ));
}

#[test]
fn interleaved_items_keep_their_own_text() {
    // Two message items open at once, deltas arriving out of item order. A
    // decoder that appended to "the current item" would splice them together.
    let events: Vec<ResponseStreamEvent> = [
        r#"{"type":"response.output_item.added","output_index":0,"sequence_number":1,"item":{"type":"message","id":"msg_a","role":"assistant","status":"in_progress","content":[]}}"#,
        r#"{"type":"response.output_item.added","output_index":1,"sequence_number":2,"item":{"type":"message","id":"msg_b","role":"assistant","status":"in_progress","content":[]}}"#,
        r#"{"type":"response.output_text.delta","item_id":"msg_a","output_index":0,"content_index":0,"delta":"first","sequence_number":3}"#,
        r#"{"type":"response.output_text.delta","item_id":"msg_b","output_index":1,"content_index":0,"delta":"second","sequence_number":4}"#,
        r#"{"type":"response.output_text.delta","item_id":"msg_a","output_index":0,"content_index":0,"delta":"-more","sequence_number":5}"#,
    ]
    .iter()
    .map(|raw| serde_json::from_str(raw).expect("decodes"))
    .collect();

    let mut accumulator = ResponseAccumulator::new();
    for event in &events {
        accumulator.push(event).expect("folds");
    }
    assert_eq!(accumulator.text_so_far(), "first-moresecond");
}

#[test]
fn an_unmodelled_stream_event_is_kept_whole() {
    // `response.web_search_call.searching` is one of roughly forty built-in
    // tool events this crate does not model.
    let raw = r#"{"type":"response.web_search_call.searching","output_index":0,"item_id":"ws_1","sequence_number":7}"#;
    let event: ResponseStreamEvent = serde_json::from_str(raw).expect("decodes");

    assert!(matches!(event, ResponseStreamEvent::Unknown(_)));
    // Its sequence number still counts, or an unmodelled event would look like
    // a gap in every stream that uses a built-in tool.
    assert_eq!(event.sequence_number(), Some(7));
    assert_eq!(
        serde_json::to_value(&event).expect("re-encodes"),
        serde_json::from_str::<serde_json::Value>(raw).expect("raw parses")
    );
}
