//! Request fixtures record the dated wire references and this crate's codec inventory.
//! Negative cases exercise the same bytes the sender would have in hand.

use std::collections::BTreeMap;

use llmserde_providers::wire_controls::{DataCollection, WireControl, WireControls, WireSurface};
use llmserde_providers::{ConvertError, IntoProviderRequest, ProviderMeta};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use WireSurface::{OpenAiChat, OpenAiResponses, OpenRouterChat, Other};

#[derive(Deserialize)]
struct Case {
    expressed: Value,
    dropped: Value,
    changed: Value,
    collision_extra: Map<String, Value>,
    conflicting_extra: Map<String, Value>,
}

#[track_caller]
fn assert_invalid<T>(result: Result<T, ConvertError>, field: &str, reason: &str) -> ConvertError {
    let error = result.err().expect("expected InvalidField");
    match &error {
        ConvertError::InvalidField {
            field: found,
            reason: why,
        } => {
            assert_eq!((found.as_ref(), why.as_ref()), (field, reason));
        }
        _ => panic!("expected InvalidField for {field}, got {error:?}"),
    }
    error
}

#[track_caller]
fn assert_missing<T>(result: Result<T, ConvertError>, field: &str) {
    match result {
        Err(ConvertError::MissingField { field: found }) => assert_eq!(&*found, field),
        Err(error) => panic!("expected MissingField for {field}, got {error:?}"),
        Ok(_) => panic!("expected MissingField for {field}"),
    }
}

fn check_case(
    fixture: &str,
    surface: WireSurface,
    required: WireControls,
    path: &str,
    serialize: impl Fn(Map<String, Value>) -> Vec<u8>,
    checked: impl Fn(Map<String, Value>, Option<&str>) -> Result<Vec<u8>, ConvertError>,
) {
    let case: Case = serde_json::from_str(fixture).unwrap();
    let bytes = serialize(Map::new());
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        case.expressed
    );
    surface.check_request(&bytes, required).unwrap();
    let model = case.expressed["model"].as_str().unwrap();
    assert_eq!(checked(Map::new(), None).unwrap(), bytes);
    assert_eq!(checked(Map::new(), Some(model)).unwrap(), bytes);
    assert_model_refusal(
        checked(Map::new(), Some("acme/other-pin")).map(drop),
        "model differs",
        &["acme/other-pin", model],
    );
    assert_missing(
        surface.check_request(&serde_json::to_vec(&case.dropped).unwrap(), required),
        path,
    );
    assert_invalid(
        surface.check_request(&serde_json::to_vec(&case.changed).unwrap(), required),
        path,
        "control value differs",
    );
    // Both copies agree. A check through Value would see precisely the
    // documented positive fixture, including at a flattened provider object.
    let (field, reason) = if surface == OpenAiResponses {
        ("store", "control also present in extra")
    } else {
        ("body", "duplicate object member")
    };
    assert_invalid(checked(case.collision_extra.clone(), None), field, reason);
    let collision = serialize(case.collision_extra);
    assert_eq!(
        serde_json::from_slice::<Value>(&collision).unwrap(),
        case.expressed
    );
    assert_duplicate(surface.check_request(&collision, required));
    let root_key = path.split('.').next().unwrap();
    assert_eq!(case.conflicting_extra[root_key], case.changed[root_key]);
    assert_invalid(
        checked(case.conflicting_extra.clone(), Some(model)),
        field,
        reason,
    );
    assert_duplicate(surface.check_request(&serialize(case.conflicting_extra), required));
}

fn assert_duplicate<T>(result: Result<T, ConvertError>) {
    assert_invalid(result, "body", "duplicate object member");
}

fn store(value: bool) -> WireControls {
    WireControls::default().with_store(value)
}

fn collection(value: DataCollection) -> WireControls {
    WireControls::default().with_data_collection(value)
}

fn zdr(value: bool) -> WireControls {
    WireControls::default().with_zdr(value)
}

#[cfg(feature = "openai")]
#[test]
fn chat_control_fixtures() {
    use llmserde_providers::providers::openai::OpenAi;
    use llmserde_providers::types::{ChatRequest, Message};
    for (fixture, surface, required, path, model) in [
        (
            include_str!("fixtures/wire_controls/openai_chat_store.json"),
            OpenAiChat,
            store(false),
            "store",
            "gpt-4o",
        ),
        (
            include_str!("fixtures/wire_controls/openrouter_data_collection.json"),
            OpenRouterChat,
            collection(DataCollection::Deny),
            "provider.data_collection",
            "openai/gpt-4o",
        ),
        (
            include_str!("fixtures/wire_controls/openrouter_zdr.json"),
            OpenRouterChat,
            zdr(false),
            "provider.zdr",
            "openai/gpt-4o",
        ),
    ] {
        let native = |extra| {
            OpenAi::into_provider_request_owned(ChatRequest {
                model: model.into(),
                messages: vec![Message {
                    content: "Hello".into(),
                    ..Message::default()
                }],
                extra,
                ..ChatRequest::default()
            })
            .unwrap()
        };
        check_case(
            fixture,
            surface,
            required,
            path,
            |extra| {
                let native = native(Map::new());
                let controlled = surface
                    .with_chat_controls::<OpenAi>(&native, required)
                    .unwrap();
                let mut bytes = serde_json::to_vec(&controlled).unwrap();
                if !extra.is_empty() {
                    // Assemble both wire members explicitly: the lower-level
                    // Chat builder now refuses to construct this collision.
                    bytes.pop();
                    bytes.push(b',');
                    bytes.extend_from_slice(&serde_json::to_vec(&extra).unwrap()[1..]);
                }
                bytes
            },
            |extra, pin| surface.checked_chat_body::<OpenAi>(&native(extra), required, pin),
        );
        let case: Case = serde_json::from_str(fixture).unwrap();
        let as_value = |extra| {
            let native = native(extra);
            let controlled = surface.with_chat_controls::<OpenAi>(&native, required)?;
            Ok(serde_json::to_value(&controlled).unwrap())
        };
        assert_eq!(as_value(Map::new()).unwrap(), case.expressed);
        let root = path.split('.').next().unwrap();
        for extra in [
            case.collision_extra,
            case.conflicting_extra,
            Map::from_iter([(root.into(), Value::Null)]),
        ] {
            assert_invalid(
                as_value(extra),
                root,
                "control already present in native request",
            );
        }
        if surface == OpenRouterChat {
            let mut duplicate_provider = Map::new();
            duplicate_provider.insert("provider".into(), json!({"order":["caller-route"]}));
            assert_duplicate(surface.checked_chat_body::<OpenAi>(
                &native(duplicate_provider),
                required,
                None,
            ));
        }
    }
}

#[cfg(feature = "openai-responses")]
#[test]
fn responses_control_fixture() {
    use llmserde_providers::responses::ResponseRequest;
    check_case(
        include_str!("fixtures/wire_controls/openai_responses_store.json"),
        OpenAiResponses,
        store(false),
        "store",
        |extra| {
            let mut native = OpenAiResponses
                .with_response_controls(ResponseRequest::new("gpt-4o", "Hello"), store(false))
                .unwrap();
            // Edits after the builder still reach the flattened serializer.
            native.extra = extra;
            serde_json::to_vec(&native).unwrap()
        },
        |extra, pin| {
            let mut native = ResponseRequest::new("gpt-4o", "Hello");
            native.extra = extra;
            OpenAiResponses.checked_response_body(native, store(false), pin)
        },
    );
    let request = OpenAiResponses
        .with_response_controls(ResponseRequest::new("gpt-4o", "Hello"), store(false))
        .unwrap();
    assert_eq!(
        OpenAiResponses
            .with_response_controls(request.clone(), store(false))
            .unwrap()
            .store,
        Some(false)
    );
    assert_invalid(
        OpenAiResponses.with_response_controls(request, store(true)),
        "store",
        "conflicting control",
    );
}

#[cfg(feature = "openai-responses")]
#[test]
fn responses_builder_refuses_any_store_in_extra_when_store_is_requested() {
    use llmserde_providers::responses::ResponseRequest;
    for value in [
        json!(true),
        json!(false),
        Value::Null,
        json!("false"),
        json!({}),
    ] {
        let mut request = ResponseRequest::new("gpt-4o", "Hello");
        request.extra.insert("store".into(), value);
        assert_invalid(
            OpenAiResponses.with_response_controls(request, store(false)),
            "store",
            "control also present in extra",
        );
    }
    let mut request = ResponseRequest::new("gpt-4o", "Hello");
    request.extra.insert("store".into(), json!(true));
    let native = OpenAiResponses
        .with_response_controls(request, WireControls::default())
        .unwrap();
    let body = serde_json::to_vec(&native).unwrap();
    OpenAiResponses.check_request(&body, store(true)).unwrap();
}

#[cfg(feature = "openai")]
#[test]
fn shared_codec_requires_the_destination() {
    use llmserde_providers::providers::openai::OpenAi;
    let native = OpenAi::into_provider_request_owned(llmserde_providers::types::ChatRequest {
        model: "openai/gpt-4o".into(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        OpenAi::supported_controls(OpenAiChat),
        &[WireControl::Store]
    );
    assert_eq!(
        OpenAi::supported_controls(OpenRouterChat),
        &[WireControl::DataCollection, WireControl::Zdr]
    );
    assert_eq!(OpenAiResponses.supported_controls(), &[WireControl::Store]);
    assert!(OpenAi::supported_controls(OpenAiResponses).is_empty());
    assert!(OpenAi::supported_controls(Other).is_empty());
    let required = collection(DataCollection::Allow).with_zdr(true);
    let bytes = serde_json::to_vec(
        &OpenRouterChat
            .with_chat_controls::<OpenAi>(&native, required)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        json!({
            "model":"openai/gpt-4o", "messages":[], "provider":{"data_collection":"allow","zdr":true}
        })
    );
    OpenRouterChat.check_request(&bytes, required).unwrap();
    for (provider, missing) in [
        (json!({"data_collection":"allow"}), "provider.zdr"),
        (json!({"zdr":true}), "provider.data_collection"),
    ] {
        let bytes =
            serde_json::to_vec(&json!({"model":"openai/gpt-4o","messages":[],"provider":provider}))
                .unwrap();
        assert!(matches!(OpenRouterChat.check_request(&bytes, required),
            Err(ConvertError::MissingField {field}) if &*field == missing));
    }
}

#[derive(Deserialize)]
struct RefusalFixture {
    expected: String,
    cases: Vec<RefusalCase>,
}

#[derive(Deserialize)]
struct RefusalCase {
    subjects: Vec<String>,
    surfaces: Vec<String>,
    controls: Vec<String>,
}

type Expectations = BTreeMap<(String, String), bool>;

#[track_caller]
fn assert_support<T>(result: Result<T, ConvertError>, refusal: Option<&str>) {
    match refusal {
        Some(expected) => match result {
            Err(ConvertError::UnsupportedFeature { feature }) => assert_eq!(&*feature, expected),
            Err(error) => panic!("expected UnsupportedFeature for {expected}, got {error:?}"),
            Ok(_) => panic!("expected UnsupportedFeature for {expected}"),
        },
        None => {
            result.unwrap();
        }
    }
}

fn check_refusals(
    expected: &Expectations,
    pairing_feature: &str,
    exercise: impl Fn(WireSurface, Option<WireControl>, WireControls, Option<&str>),
) {
    let mut untested = expected.clone();
    for &surface in WireSurface::ALL {
        let name = format!("{surface:?}");
        for kind in std::iter::once(None).chain(WireControl::ALL.iter().copied().map(Some)) {
            let (control, path) = match kind {
                None => (WireControls::default(), "none"),
                Some(WireControl::Store) => (store(false), "store"),
                Some(WireControl::DataCollection) => {
                    (collection(DataCollection::Deny), "provider.data_collection")
                }
                Some(WireControl::Zdr) => (zdr(true), "provider.zdr"),
                Some(other) => panic!("missing control fixture for {other:?}"),
            };
            let feature = if kind.is_some() {
                path
            } else {
                pairing_feature
            };
            let supported = untested
                .remove(&(name.clone(), path.to_owned()))
                .unwrap_or_else(|| panic!("missing fixture expectation for {name} / {path}"));
            let refusal = (!supported).then_some(feature);
            exercise(surface, kind, control, refusal);
        }
    }
    assert!(untested.is_empty(), "unknown fixture entries: {untested:?}");
}

fn check_chat_codec<P: IntoProviderRequest + ProviderMeta>(expected: &Expectations) {
    let native = P::into_provider_request(&llmserde_providers::types::ChatRequest {
        model: "a/b".into(),
        ..Default::default()
    })
    .unwrap();
    check_refusals(
        expected,
        "checked Chat body",
        |surface, kind, control, refusal| {
            assert_eq!(
                match kind {
                    None => P::serves_surface(surface),
                    Some(kind) => P::supported_controls(surface).contains(&kind),
                },
                refusal.is_none()
            );
            assert_support(surface.with_chat_controls::<P>(&native, control), refusal);
            assert_support(
                surface.checked_chat_body::<P>(&native, control, None),
                refusal,
            );
        },
    );
}

// Read trivia between the declaration tokens, including nested Rust comments.
fn trim_trivia(mut text: &str) -> &str {
    loop {
        text = text.trim_start();
        if text.starts_with("//") {
            text = text.split_once('\n').map_or("", |(_, rest)| rest);
        } else if let Some(mut rest) = text.strip_prefix("/*") {
            let mut depth = 1;
            while depth > 0 {
                let offset = rest.find(['/', '*']).expect("unterminated comment");
                rest = &rest[offset..];
                if let Some(after) = rest.strip_prefix("/*") {
                    depth += 1;
                    rest = after;
                } else if let Some(after) = rest.strip_prefix("*/") {
                    depth -= 1;
                    rest = after;
                } else {
                    rest = &rest[1..];
                }
            }
            text = rest;
        } else {
            return text;
        }
    }
}

fn marker_occurrences(source: &str) -> Result<Vec<String>, &'static str> {
    let word = |c: char| c == '_' || c.is_alphanumeric();
    let mut names = Vec::new();
    // Start at every trait token, including occurrences inside macro bodies.
    // Looking only for "impl ProviderMeta" would miss generic impls.
    for (start, token) in source.match_indices("ProviderMeta") {
        let before = &source[..start];
        let after = &source[start + token.len()..];
        if before.ends_with(word) || after.starts_with(word) {
            continue;
        }
        let Some(after_for) = trim_trivia(after).strip_prefix("for") else {
            continue;
        };
        if after_for.starts_with(word) {
            continue;
        }
        let marker = trim_trivia(after_for);
        let end = marker.find(|c| !word(c)).unwrap_or(marker.len());
        let name = &marker[..end];
        let simple_impl = before
            .trim_end()
            .strip_suffix("impl")
            .is_some_and(|s| !s.ends_with(word));
        if !simple_impl
            || !name.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic())
            || !trim_trivia(&marker[end..]).starts_with('{')
        {
            return Err("add the marker to the unsupported-controls fixture and test, and teach the inventory scanner its declaration");
        }
        names.push(name.to_owned());
    }
    Ok(names)
}

#[test]
fn inventory_counts_repeated_declarations_and_refuses_unrecognized_forms() {
    let repeated = "impl ProviderMeta for One{} impl ProviderMeta /* gap */ for One {}";
    assert_eq!(marker_occurrences(repeated).unwrap(), ["One", "One"]);
    for unsupported in [
        "impl<T: Send> ProviderMeta for Gateway<T> {",
        "impl<T: Send> ProviderMeta for Gateway {",
        "impl ProviderMeta for $t {",
        "impl crate::ProviderMeta for Gateway {",
        "impl ProviderMeta for module::Gateway {",
    ] {
        assert!(marker_occurrences(unsupported)
            .unwrap_err()
            .contains("add the marker"));
    }
}

fn provider_meta_markers() -> Vec<String> {
    let mut markers = Vec::new();
    let mut paths = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(path) = paths.pop() {
        if path.is_dir() {
            paths.extend(
                std::fs::read_dir(path)
                    .unwrap()
                    .map(|entry| entry.unwrap().path()),
            );
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let source = std::fs::read_to_string(&path).unwrap();
            // A trait's own rustdoc may give examples of implementing it.
            // Remove its attached doc block, leaving all other occurrences visible.
            let source = if path.ends_with("convert/traits.rs") {
                let (prefix, rest) = source.split_once("pub trait ProviderMeta {").unwrap();
                let prefix = prefix.trim_end_matches('\n');
                let end = prefix
                    .split_inclusive('\n')
                    .rev()
                    .skip_while(|line| line.trim_start().starts_with("///"))
                    .map(str::len)
                    .sum::<usize>();
                format!("{}\npub trait ProviderMeta {{{rest}", &prefix[..end])
            } else {
                source
            };
            markers.extend(
                marker_occurrences(&source)
                    .unwrap_or_else(|reason| panic!("{}: {reason}", path.display())),
            );
        }
    }
    markers.sort();
    markers
}

#[test]
fn unsupported_controls_match_the_codec_and_surface_inventory() {
    use llmserde_providers::providers;
    let fixture: RefusalFixture = serde_json::from_str(include_str!(
        "fixtures/wire_controls/unsupported_controls.json"
    ))
    .unwrap();
    assert_eq!(fixture.expected, "UnsupportedFeature");
    let mut inventory = BTreeMap::<&str, Expectations>::new();
    let supported: Vec<RefusalCase> = serde_json::from_str(include_str!(
        "fixtures/wire_controls/supported_controls.json"
    ))
    .unwrap();
    for (case, allowed) in fixture
        .cases
        .iter()
        .map(|case| (case, false))
        .chain(supported.iter().map(|case| (case, true)))
    {
        for subject in &case.subjects {
            let expected = inventory.entry(subject).or_default();
            for surface in &case.surfaces {
                for control in &case.controls {
                    assert!(
                        expected
                            .insert((surface.clone(), control.clone()), allowed)
                            .is_none(),
                        "duplicate expectation in fixture"
                    );
                }
            }
        }
    }
    let raw = inventory
        .remove("check_request")
        .expect("body checker fixture");
    check_refusals(
        &raw,
        "closed request check",
        |surface, kind, control, refusal| {
            let body: &[u8] = match surface {
            OpenAiChat => br#"{"model":"a/b","messages":[],"store":false}"#,
            OpenRouterChat => br#"{"model":"a/b","messages":[],"provider":{"data_collection":"deny","zdr":true}}"#,
            OpenAiResponses => br#"{"model":"a/b","input":"x","store":false}"#,
            _ => b"{}",
        };
            if let Some(kind) = kind {
                assert_eq!(
                    surface.supported_controls().contains(&kind),
                    refusal.is_none()
                );
            }
            assert_support(surface.check_request(body, control), refusal);
        },
    );
    // The llmserde dev-dependency's all-providers unifies all Chat marker features.
    // Reduced-feature Chat test builds do not exist in this checkout. Responses
    // has its own feature. The cfgs on calls below also let
    // the published crate (which omits that dev-dependency) test its enabled codecs.
    // Counts and names are checked on every invocation, including packaged tests.
    let responses = inventory
        .remove("ResponseRequest")
        .expect("native Responses fixture");
    #[cfg(feature = "openai-responses")]
    check_refusals(
        &responses,
        "checked Responses body",
        |surface, _, control, refusal| {
            let native = llmserde_providers::responses::ResponseRequest::new("a/b", "x");
            assert_support(
                surface.with_response_controls(native.clone(), control),
                refusal,
            );
            assert_support(
                surface.checked_response_body(native, control, None),
                refusal,
            );
        },
    );
    #[cfg(not(feature = "openai-responses"))]
    drop(responses);

    macro_rules! check_markers {
        ($( $feature:literal => $module:ident::$marker:ident ),+ $(,)?) => {{
            let mut tested = [$(stringify!($marker)),+];
            tested.sort();
            let declared = provider_meta_markers();
            let fixture: Vec<_> = inventory.keys().copied().collect();
            let message = "add the marker to the unsupported-controls fixture and test";
            assert_eq!(declared.len(), tested.len(), "{message}");
            assert_eq!(declared.len(), fixture.len(), "{message}");
            assert_eq!(declared, tested, "{message}");
            assert_eq!(fixture, tested, "{message}");
            $(
                #[cfg(feature = $feature)]
                check_chat_codec::<providers::$module::$marker>(&inventory[stringify!($marker)]);
            )+
        }};
    }
    check_markers!(
        "anthropic" => anthropic::Anthropic,
        "google" => google::Google,
        "mistral" => mistral::Mistral,
        "openai" => openai::OpenAi,
        "openai" => llama_cpp::LlamaCpp,
        "openai" => vllm::Vllm,
        "ollama" => ollama::OllamaOpenAi,
        "ollama" => ollama::OllamaChat,
    );
}

fn check(surface: WireSurface, body: &Value) -> Result<(), ConvertError> {
    surface.check_request(&serde_json::to_vec(body).unwrap(), WireControls::default())
}

struct Overclaim;

impl IntoProviderRequest for Overclaim {
    type Native = llmserde_providers::types::ChatRequest;
    fn into_provider_request(request: &Self::Native) -> Result<Self::Native, ConvertError> {
        Ok(request.clone())
    }
}

impl ProviderMeta for Overclaim {
    fn serves_surface(_: WireSurface) -> bool {
        true
    }
    fn supported_controls(_: WireSurface) -> &'static [WireControl] {
        &[
            WireControl::Store,
            WireControl::DataCollection,
            WireControl::Zdr,
        ]
    }
    fn default_base_url() -> &'static str {
        ""
    }
    fn chat_completions_path() -> &'static str {
        ""
    }
}

#[test]
fn chat_builders_refuse_overclaimed_surfaces_and_controls() {
    let native = llmserde_providers::types::ChatRequest {
        model: "a/b".into(),
        ..Default::default()
    };
    for (surface, controls, feature) in [
        (Other, WireControls::default(), "checked Chat body"),
        (Other, store(false), "store"),
        (
            Other,
            collection(DataCollection::Deny),
            "provider.data_collection",
        ),
        (Other, zdr(true), "provider.zdr"),
        (
            OpenAiResponses,
            WireControls::default(),
            "checked Chat body",
        ),
        (OpenAiResponses, store(false), "checked Chat body"),
        (
            OpenAiChat,
            collection(DataCollection::Deny),
            "provider.data_collection",
        ),
        (OpenAiChat, zdr(true), "provider.zdr"),
        (OpenRouterChat, store(true), "store"),
    ] {
        assert_support(
            surface.with_chat_controls::<Overclaim>(&native, controls),
            Some(feature),
        );
        assert_support(
            surface.checked_chat_body::<Overclaim>(&native, controls, None),
            Some(feature),
        );
    }
}

#[test]
fn empty_requirements_accept_omission_and_every_typed_control_value() {
    for (surface, mut body) in [
        (OpenAiChat, json!({"model":"m","messages":[]})),
        (OpenAiResponses, json!({"model":"m","input":"x"})),
    ] {
        check(surface, &body).unwrap();
        for value in [true, false] {
            body["store"] = json!(value);
            check(surface, &body).unwrap();
        }
    }
    let mut body = json!({"model":"openai/gpt-4o","messages":[]});
    check(OpenRouterChat, &body).unwrap();
    for data_collection in [None, Some("allow"), Some("deny")] {
        for zdr_value in [None, Some(false), Some(true)] {
            let mut provider = json!({});
            if let Some(value) = data_collection {
                provider["data_collection"] = json!(value);
            }
            if let Some(value) = zdr_value {
                provider["zdr"] = json!(value);
            }
            body["provider"] = provider;
            check(OpenRouterChat, &body).unwrap();
            if let Some(value) = zdr_value {
                OpenRouterChat
                    .check_request(&serde_json::to_vec(&body).unwrap(), zdr(value))
                    .unwrap();
            }
        }
    }
}

fn assert_model_refusal(result: Result<(), ConvertError>, reason: &str, caller_text: &[&str]) {
    let error = assert_invalid(result, "model", reason);
    for diagnostic in [error.to_string(), format!("{error:?}")] {
        for text in caller_text {
            assert!(!diagnostic.contains(text));
        }
    }
}

#[test]
fn openrouter_accepts_only_plain_decoded_author_and_slug_even_when_pinned() {
    let required = WireControls::default();
    for model in [
        "openai/gpt-4o-mini",
        "anthropic/claude-3.5-haiku",
        "a.b-2/3_x.4-y",
        "a_b.c-d/0.1-2_3",
        "0/1",
        "openrouter-labs/auto",
        &format!("a/{}", "b".repeat(126)),
    ] {
        let body = serde_json::to_vec(&json!({"model":model,"messages":[]})).unwrap();
        OpenRouterChat.check_request(&body, required).unwrap();
        OpenRouterChat
            .check_request_for_model(&body, required, model)
            .unwrap();
    }
    for model in [
        "@preset/my-preset",
        "openai/gpt-4o@preset/my-preset",
        "OpenRouter/auto",
        "OPENROUTER/AUTO",
        " openrouter/auto",
        "\topenrouter/auto",
        "/openrouter/auto",
        " ",
        "~openai/gpt-4o",
        "openai/gpt-4o,anthropic/claude",
        "openai/gpt-4o\0",
        "openai/gpt-4o%3Aonline",
        "openai/gpt-4o：online",
        "openai/gpt-4o:online",
        "openai/gpt-4o:nitro",
        "openai/gpt-4o:floor",
        "openai/gpt-4o:free",
        "openai/gpt-4o:floor:online",
        "acme:MODEL_SENTINEL/changed",
        "openai/gpt-4o:",
        "openrouter/auto",
        "openrouter/other",
        "noslash",
        "a/",
        "/a",
        "a/b/c",
        "a//b",
        ".a/b",
        "a/-b",
        "_a/b",
        "a./b.",
        "openrouter./auto",
        "a/b.",
        "a-/b",
        "a_/b",
        "a/b-",
        "a/b_",
        "a/b..c",
        "a..b/c",
        "a/b--c",
        "a__b/c",
        "a/b._c",
        "a-.b/c",
        "a/Model",
    ] {
        let body = serde_json::to_vec(&json!({"model":model,"messages":[]})).unwrap();
        assert_model_refusal(
            OpenRouterChat.check_request(&body, required),
            "expected plain OpenRouter model",
            &["MODEL_SENTINEL"],
        );
        assert_model_refusal(
            OpenRouterChat.check_request_for_model(&body, required, model),
            "expected plain OpenRouter model",
            &["MODEL_SENTINEL"],
        );
    }
    for model in ["", &format!("a/{}", "b".repeat(127))] {
        let body = serde_json::to_vec(&json!({"model":model,"messages":[]})).unwrap();
        assert_model_refusal(
            OpenRouterChat.check_request(&body, required),
            "invalid model length",
            &[],
        );
        assert_model_refusal(
            OpenRouterChat.check_request_for_model(&body, required, model),
            "invalid model length",
            &[],
        );
    }
    assert_model_refusal(
        OpenRouterChat.check_request(
            br#"{"model":"openai/gpt-4o\u003aonline","messages":[]}"#,
            required,
        ),
        "expected plain OpenRouter model",
        &["openai/gpt-4o"],
    );
    OpenRouterChat
        .check_request_for_model(
            br#"{"model":"\u0061cme\/m-1","messages":[]}"#,
            required,
            "acme/m-1",
        )
        .unwrap();
}

#[test]
fn hosted_model_identifiers_accept_only_the_listed_visible_ascii_bytes() {
    let bounded = "a".repeat(128);
    let oversized = format!("{bounded}x");
    for (surface, mut body) in [
        (OpenAiChat, json!({"messages":[]})),
        (OpenAiResponses, json!({"input":"x"})),
    ] {
        for model in ["!", "~", "ft:gpt-4o:org:job:id", "openrouter/auto:tag", "M@preset/Mixed",
            "!$&'()*+,-./0123456789:;<=>@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_abcdefghijklmnopqrstuvwxyz`{|}~",
            bounded.as_str()] {
            body["model"] = json!(model);
            check(surface, &body).unwrap();
        }
        for model in ["", &oversized] {
            body["model"] = json!(model);
            assert_model_refusal(check(surface, &body), "invalid model length", &[]);
        }
        for model in [
            " ",
            "ab\tc",
            "a\nb",
            "m\0",
            "m\u{7f}",
            "x\u{a0}y",
            "x\u{009f}",
            "é",
            "a\u{200b}",
            "\u{202e}b",
            "a\u{feff}",
            "a\"b",
            "a\\b",
            "a?x=1",
            "a#b",
            "a%20b",
        ] {
            body["model"] = json!(model);
            assert_model_refusal(check(surface, &body), "invalid model character", &[]);
        }
    }
}

#[test]
fn exact_model_is_compared_on_every_surface_without_echoing_either_identifier() {
    let expected = "acme/expected-sentinel";
    for (surface, required, mut body) in [
        (
            OpenAiChat,
            store(true),
            json!({"model":expected,"messages":[],"store":true}),
        ),
        (
            OpenAiResponses,
            store(true),
            json!({"model":expected,"input":"x","store":true}),
        ),
        (
            OpenRouterChat,
            zdr(true),
            json!({"model":expected,"messages":[],"provider":{"zdr":true}}),
        ),
    ] {
        let bytes = serde_json::to_vec(&body).unwrap();
        surface
            .check_request_for_model(&bytes, required, expected)
            .unwrap();
        for other in ["", "acme/EXPECTED-SENTINEL"] {
            assert_model_refusal(
                surface.check_request_for_model(&bytes, required, other),
                "model differs",
                &[expected, "EXPECTED-SENTINEL"],
            );
        }
        body["model"] = json!("acme/actual-sentinel");
        let changed = serde_json::to_vec(&body).unwrap();
        surface.check_request(&changed, required).unwrap();
        assert_model_refusal(
            surface.check_request_for_model(&changed, required, expected),
            "model differs",
            &[expected, "acme/actual-sentinel"],
        );
        body["model"] = json!("");
        let empty = serde_json::to_vec(&body).unwrap();
        assert_model_refusal(
            surface.check_request_for_model(&empty, required, ""),
            "invalid model length",
            &[],
        );
    }
}

#[test]
fn data_collection_string_conversion_has_a_static_error() {
    assert_eq!(
        DataCollection::try_from("allow".to_owned()),
        Ok(DataCollection::Allow)
    );
    assert_eq!(
        DataCollection::try_from("deny".to_owned()),
        Ok(DataCollection::Deny)
    );
    let error = DataCollection::try_from("ENUM_SENTINEL_12345678".to_owned()).unwrap_err();
    assert_eq!(error, "unknown data_collection value");
    assert!(!format!("{error:?}").contains("ENUM_SENTINEL"));
}

#[cfg(feature = "openai")]
#[test]
fn a_flattened_message_collision_survives_native_chat_serialization() {
    use llmserde_providers::providers::openai::OpenAi;
    use llmserde_providers::types::{ChatRequest, Message};
    let mut message = Message::default();
    message.extra.insert("role".into(), json!("user"));
    let native = OpenAi::into_provider_request_owned(ChatRequest {
        model: "acme/model".into(),
        messages: vec![message],
        ..Default::default()
    })
    .unwrap();
    let bytes = serde_json::to_vec(&native).unwrap();
    assert_duplicate(OpenAiChat.check_request(&bytes, WireControls::default()));
}

#[cfg(feature = "openai-responses")]
#[test]
fn a_flattened_responses_text_collision_survives_native_serialization() {
    use llmserde_providers::responses::ResponseRequest;
    let mut request = ResponseRequest::new("m", "x").with_json_schema("out", json!({}), true);
    let original = serde_json::to_vec(&request).unwrap();
    OpenAiResponses
        .check_request(&original, WireControls::default())
        .unwrap();
    request
        .text
        .as_mut()
        .unwrap()
        .extra
        .insert("format".into(), json!({"type":"text"}));
    assert_duplicate(OpenAiResponses.check_request(
        &serde_json::to_vec(&request).unwrap(),
        WireControls::default(),
    ));
}

#[test]
fn all_present_controls_have_a_closed_type_even_when_unrequired() {
    for value in [Value::Null, json!(1), json!("false"), json!({}), json!([])] {
        assert_invalid(
            check(
                OpenAiChat,
                &json!({"model":"acme/model","messages":[],"store":value}),
            ),
            "store",
            "invalid field type",
        );
        assert_invalid(
            check(
                OpenAiResponses,
                &json!({"model":"m","input":"x","store":value}),
            ),
            "store",
            "invalid field type",
        );
        assert_invalid(
            check(
                OpenRouterChat,
                &json!({"model":"acme/model","messages":[],"provider":{"zdr":value}}),
            ),
            "provider.zdr",
            "invalid field type",
        );
        assert_invalid(
            check(
                OpenRouterChat,
                &json!({"model":"acme/model","messages":[],"provider":{"data_collection":value}}),
            ),
            "provider.data_collection",
            if value.is_string() {
                "unknown data_collection value"
            } else {
                "invalid field type"
            },
        );
    }
    for value in [Value::Null, json!(false), json!("deny"), json!([true])] {
        assert_invalid(
            check(
                OpenRouterChat,
                &json!({"model":"acme/model","messages":[],"provider":value}),
            ),
            "provider",
            "expected object",
        );
    }
    for value in [json!("DENY"), json!(true), json!({"deny":null})] {
        assert_invalid(
            check(
                OpenRouterChat,
                &json!({"model":"acme/model","messages":[],"provider":{"data_collection":value}}),
            ),
            "provider.data_collection",
            if value.is_string() {
                "unknown data_collection value"
            } else {
                "invalid field type"
            },
        );
    }
    assert_invalid(
        check(
            OpenAiChat,
            &json!({"model":"acme/model","messages":[],"temperature":{"$serde_json::private::Number":"1"}}),
        ),
        "temperature",
        "invalid field type",
    );
    assert_invalid(
        check(
            OpenAiChat,
            &json!({"model":"acme/model","messages":[],"provider":{}}),
        ),
        "body",
        "unrecognized member",
    );
    assert_invalid(
        check(
            OpenRouterChat,
            &json!({"model":"acme/model","messages":[],"store":true}),
        ),
        "body",
        "unrecognized member",
    );
    assert_invalid(
        check(
            OpenAiResponses,
            &json!({"model":"m","input":"x","provider":{"zdr":false}}),
        ),
        "body",
        "unrecognized member",
    );
}

#[test]
fn unreviewed_root_and_routing_members_are_closed() {
    for (surface, mut body) in [
        (OpenAiChat, json!({"model":"acme/model","messages":[]})),
        (OpenRouterChat, json!({"model":"acme/model","messages":[]})),
        (OpenAiResponses, json!({"model":"m","input":"x"})),
    ] {
        check(surface, &body).unwrap();
        for key in [
            "metadata",
            "user",
            "safety_identifier",
            "prompt_cache_key",
            "previous_response_id",
            "conversation",
            "background",
            "include",
            "web_search_options",
            "models",
            "route",
            "plugins",
            "preset",
            "unlisted",
        ] {
            body[key] = Value::Null;
            assert!(
                matches!(check(surface, &body), Err(ConvertError::InvalidField {field, reason}) if &*field == "body" && &*reason == "unrecognized member")
            );
            body.as_object_mut().unwrap().remove(key);
        }
    }
    for key in [
        "order",
        "allow_fallbacks",
        "require_parameters",
        "enforce_distillable_text",
        "only",
        "ignore",
        "quantizations",
        "sort",
        "preferred_min_throughput",
        "preferred_max_latency",
        "max_price",
        "unknown",
    ] {
        let provider = json!({key:null,"zdr":true});
        assert!(
            matches!(check(OpenRouterChat, &json!({"model":"acme/model","messages":[],"provider":provider})), Err(ConvertError::InvalidField {field, reason}) if &*field == "provider" && &*reason == "unrecognized member")
        );
    }
}

fn chat_example() -> Value {
    json!({
        "model":"acme/model","messages":[
            {"role":"user","content":[{"type":"text","text":"ask"}],"name":"participant"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"tool","content":"reply","tool_call_id":"1"}
        ],
        "tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"properties":{"store":{"type":"boolean"}}},"strict":true}}],
        "tool_choice":{"type":"function","function":{"name":"f"}},
        "response_format":{"type":"json_schema","json_schema":{"name":"result","schema":{"properties":{"provider":{"type":"string"}}},"strict":false}},
        "max_tokens":10,"temperature":0.5,"top_p":1,"stop":["end"],"stream":true
    })
}

#[test]
fn function_and_format_envelopes_are_closed_down_to_the_payload() {
    let mut body = chat_example();
    for surface in [OpenAiChat, OpenRouterChat] {
        check(surface, &body).unwrap();
        for (path, field) in [
            ("/messages/0", "messages[]"),
            ("/messages/0/content/0", "content[]"),
            ("/messages/1/tool_calls/0", "tool_calls[]"),
            ("/messages/1/tool_calls/0/function", "function"),
            ("/tools/0", "tools[]"),
            ("/tools/0/function", "function"),
            ("/tool_choice", "tool_choice"),
            ("/tool_choice/function", "function"),
            ("/response_format", "response_format"),
            ("/response_format/json_schema", "json_schema"),
        ] {
            body.pointer_mut(path).unwrap()["cache_control"] = json!(true);
            assert_invalid(check(surface, &body), field, "unrecognized member");
            body.pointer_mut(path)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove("cache_control");
        }
    }
    for (path, value, field, reason) in [
        (
            "/tools/0/type",
            json!("web_search"),
            "tools[]",
            "expected function tool",
        ),
        (
            "/messages/1/tool_calls/0/type",
            json!("web_search"),
            "tool_calls[]",
            "expected function tool",
        ),
        (
            "/tool_choice/type",
            json!("web_search"),
            "tool_choice",
            "expected function tool",
        ),
        (
            "/tool_choice",
            json!("other"),
            "tool_choice",
            "unknown mode",
        ),
        (
            "/response_format",
            json!({"type":"future"}),
            "response_format",
            "unknown format",
        ),
        (
            "/response_format",
            json!({"type":"text","store":false}),
            "response_format",
            "unrecognized member",
        ),
        (
            "/messages/0/content/0",
            json!({"image_url":{"url":"ref"},"type":"image_url"}),
            "content[]",
            "unrecognized member",
        ),
    ] {
        let mut changed = body.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert_invalid(check(OpenAiChat, &changed), field, reason);
    }
}

#[test]
fn chat_refuses_unknown_roles_and_null_content_outside_assistant_calls() {
    let call = json!({"id":"1","type":"function","function":{"name":"f","arguments":"{}"}});
    for surface in [OpenAiChat, OpenRouterChat] {
        for role in ["user", "system", "developer", "tool"] {
            let body = json!({"model":"acme/model","messages":[{"role":role,"content":null,"tool_calls":[call]}]});
            assert_invalid(
                check(surface, &body),
                "messages[].content",
                "unsupported content shape",
            );
        }
        let body = json!({"model":"acme/model","messages":[{"role":"assistant","content":null}]});
        assert_invalid(
            check(surface, &body),
            "messages[].content",
            "unsupported content shape",
        );
        let body = json!({"model":"acme/model","messages":[{"role":"unknown","content":"x"}]});
        assert_invalid(check(surface, &body), "messages[].role", "unknown role");
    }
}

fn responses_example() -> Value {
    json!({"model":"m","input":"text","instructions":"i","max_output_tokens":32,"stream":false,"temperature":0.5,"top_p":1,
        "text":{"format":{"type":"json_schema","name":"out","description":"d","schema":{"properties":{"zdr":{}}},"strict":true}}})
}

// Each edit starts with a complete envelope so that another missing or
// malformed member cannot mask the rule under test.
macro_rules! forbidden_chat_members {
    ($($test:ident: $parent:literal, $key:literal, $value:tt, $field:literal;)*) => {$(
        #[test]
        fn $test() {
            let mut body = chat_example();
            let object = body.pointer_mut($parent).unwrap().as_object_mut().unwrap();
            assert!(object.insert($key.into(), json!($value)).is_none());
            assert_invalid(check(OpenAiChat, &body), $field, "unrecognized member");
        }
    )*};
}

forbidden_chat_members! {
    choice_refuses_parameters: "/tool_choice/function", "parameters", {"properties":{}}, "function";
    call_refuses_parameters: "/messages/1/tool_calls/0/function", "parameters", {"properties":{}}, "function";
    choice_refuses_description: "/tool_choice/function", "description", "d", "function";
    call_refuses_description: "/messages/1/tool_calls/0/function", "description", "d", "function";
    choice_refuses_strict: "/tool_choice/function", "strict", true, "function";
    call_refuses_strict: "/messages/1/tool_calls/0/function", "strict", true, "function";
    choice_refuses_arguments: "/tool_choice/function", "arguments", "{}", "function";
    declaration_refuses_arguments: "/tools/0/function", "arguments", "{}", "function";
    choice_refuses_id: "/tool_choice", "id", "1", "tool_choice";
    declaration_refuses_id: "/tools/0", "id", "1", "tools[]";
    call_function_refuses_id: "/messages/1/tool_calls/0/function", "id", "1", "function";
}

fn example(surface: WireSurface) -> Value {
    match surface {
        OpenAiChat | OpenRouterChat => chat_example(),
        OpenAiResponses => responses_example(),
        _ => panic!("no request fixture on this surface"),
    }
}

macro_rules! required_members {
    ($($test:ident: $surface:ident, $path:literal, $field:literal;)*) => {$(
        #[test]
        fn $test() {
            let mut body = example($surface);
            let (parent, key) = $path.rsplit_once('/').unwrap();
            body.pointer_mut(parent).unwrap().as_object_mut().unwrap().remove(key).unwrap();
            assert_missing(check($surface, &body), $field);
        }
    )*};
}

required_members! {
    root_requires_model: OpenAiChat, "/model", "model";
    chat_requires_messages: OpenAiChat, "/messages", "messages";
    responses_requires_input: OpenAiResponses, "/input", "input";
    message_requires_role: OpenAiChat, "/messages/0/role", "role";
    message_requires_content: OpenAiChat, "/messages/0/content", "messages[].content";
    tool_requires_type: OpenAiChat, "/tools/0/type", "type";
    tool_requires_function: OpenAiChat, "/tools/0/function", "function";
    call_requires_id: OpenAiChat, "/messages/1/tool_calls/0/id", "id";
    function_requires_name: OpenAiChat, "/tool_choice/function/name", "name";
    declaration_requires_parameters: OpenAiChat, "/tools/0/function/parameters", "parameters";
    call_requires_arguments: OpenAiChat, "/messages/1/tool_calls/0/function/arguments", "arguments";
    part_requires_type: OpenAiChat, "/messages/0/content/0/type", "type";
    part_requires_text: OpenAiChat, "/messages/0/content/0/text", "text";
    format_requires_type: OpenAiChat, "/response_format/type", "type";
    chat_format_requires_json_schema: OpenAiChat, "/response_format/json_schema", "json_schema";
    chat_descriptor_requires_name: OpenAiChat, "/response_format/json_schema/name", "name";
    chat_descriptor_requires_schema: OpenAiChat, "/response_format/json_schema/schema", "schema";
    responses_format_requires_name: OpenAiResponses, "/text/format/name", "name";
    responses_format_requires_schema: OpenAiResponses, "/text/format/schema", "schema";
}

macro_rules! invalid_values {
    ($($test:ident: $surface:ident, $path:literal, $value:tt, $field:literal, $reason:literal;)*) => {$(
        #[test]
        fn $test() {
            let mut body = example($surface);
            *body.pointer_mut($path).unwrap() = json!($value);
            assert_invalid(check($surface, &body), $field, $reason);
        }
    )*};
}

invalid_values! {
    stream_refuses_object: OpenAiChat, "/stream", {}, "stream", "invalid field type";
    stream_refuses_string: OpenAiChat, "/stream", "true", "stream", "invalid field type";
    max_tokens_refuses_fraction: OpenAiChat, "/max_tokens", 1.5, "max_tokens", "invalid field type";
    max_output_tokens_refuses_fraction: OpenAiResponses, "/max_output_tokens", 1.5, "max_output_tokens", "invalid field type";
    temperature_refuses_string: OpenAiChat, "/temperature", "1", "temperature", "invalid field type";
    top_p_refuses_null: OpenAiChat, "/top_p", null, "top_p", "invalid field type";
    responses_text_format_refuses_name: OpenAiResponses, "/text/format", {"type":"text","name":"n"}, "text.format", "unrecognized member";
    responses_format_refuses_nested_descriptor: OpenAiResponses, "/text/format", {"type":"json_schema","json_schema":{"name":"n","schema":{}}}, "text.format", "unrecognized member";
    chat_format_refuses_flat_descriptor: OpenAiChat, "/response_format", {"type":"json_schema","name":"n","schema":{}}, "response_format", "unrecognized member";
    part_refuses_input_text: OpenAiChat, "/messages/0/content/0", {"type":"input_text","text":"x"}, "content[].type", "expected text part";
    part_refuses_image_url: OpenAiChat, "/messages/0/content/0", {"type":"image_url","text":"x"}, "content[].type", "expected text part";
}

#[test]
fn responses_only_accepts_inline_input_and_known_formats() {
    let body = responses_example();
    check(OpenAiResponses, &body).unwrap();
    for (path, value, field, reason) in [
        (
            "/input",
            json!([{"type":"item_reference","id":"r"}]),
            "input",
            "invalid field type",
        ),
        (
            "/input",
            json!({"role":"user"}),
            "input",
            "invalid field type",
        ),
        (
            "/text",
            json!({"format":{"type":"text"},"verbosity":"high"}),
            "text",
            "unrecognized member",
        ),
        (
            "/text/format",
            json!({"type":"future"}),
            "text.format",
            "unknown format",
        ),
        (
            "/text/format",
            json!({"type":"json_object","previous_response_id":"r"}),
            "text.format",
            "unrecognized member",
        ),
    ] {
        let mut changed = body.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert_invalid(check(OpenAiResponses, &changed), field, reason);
    }
    let mut hosted_tool = body;
    hosted_tool["tools"] = json!([{"type":"file_search"}]);
    assert_invalid(
        check(OpenAiResponses, &hosted_tool),
        "body",
        "unrecognized member",
    );
}

#[test]
fn duplicate_names_are_decoded_at_every_depth_including_schema_payloads() {
    for body in [
        r#"{"model":"acme/model","messages":[],"provider":{"data_collection":"deny","data_collection":"deny"}}"#,
        r#"{"model":"acme/model","messages":[],"provider":{"zdr":false,"\u007adr":true}}"#,
        r#"{"model":"acme/model","messages":[{"role":"user","content":"a","content":"b"}]}"#,
        r#"{"model":"acme/model","messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"items":[{"x":0,"x":0}]}}}}"#,
    ] {
        assert_duplicate(OpenRouterChat.check_request(body.as_bytes(), WireControls::default()));
    }
}

#[test]
fn errors_omit_caller_keys_values_and_body_from_display_and_debug() {
    let sentinel = "TEST_SENTINEL_7351";
    let key = format!("{sentinel}\n{}", "é".repeat(2048));
    for (body, field, reason) in [
        (json!({"model":"acme/model","messages":[{"role":"user","content":sentinel}],key.clone():sentinel}).to_string(), "body", "unrecognized member"),
        (json!({"model":"acme/model","messages":[],"provider":{key:sentinel}}).to_string(), "provider", "unrecognized member"),
        (json!({"model":"acme/model","messages":[],"provider":{"data_collection":sentinel}}).to_string(), "provider.data_collection", "unknown data_collection value"),
        (json!({"model":"acme/model","messages":[],"provider":{"data_collection":12345678}}).to_string(), "provider.data_collection", "invalid field type"),
        (format!(r#"{{"model":"acme/model","messages":[],"{sentinel}":1,"{sentinel}":2}}"#), "body", "unrecognized member"),
        (format!(r#"{{"model":"acme/model","messages":[{sentinel}]}}"#), "body", "invalid JSON"),
    ] {
        let error = assert_invalid(OpenRouterChat.check_request(body.as_bytes(), WireControls::default()), field, reason);
        for diagnostic in [error.to_string(), format!("{error:?}")] {
            assert!(!diagnostic.contains(sentinel));
            assert!(!diagnostic.contains("12345678"));
            assert!(diagnostic.len() < 128);
        }
    }
}

#[test]
fn checked_chat_serialization_errors_omit_serializer_content() {
    struct Broken;
    impl serde::Serialize for Broken {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("SERIALIZER_SENTINEL"))
        }
    }
    impl IntoProviderRequest for Broken {
        type Native = Self;
        fn into_provider_request(
            _: &llmserde_providers::types::ChatRequest,
        ) -> Result<Self, ConvertError> {
            Ok(Self)
        }
    }
    impl ProviderMeta for Broken {
        fn serves_surface(surface: WireSurface) -> bool {
            surface == OpenAiChat
        }
        fn default_base_url() -> &'static str {
            ""
        }
        fn chat_completions_path() -> &'static str {
            ""
        }
    }
    // This codec serves the surface with zero supported controls.
    assert_support(
        OpenAiChat.with_chat_controls::<Broken>(&Broken, store(false)),
        Some("store"),
    );
    let error = assert_invalid(
        OpenAiChat.checked_chat_body::<Broken>(&Broken, WireControls::default(), None),
        "body",
        "serialization failed",
    );
    for diagnostic in [error.to_string(), format!("{error:?}")] {
        assert!(!diagnostic.contains("SERIALIZER_SENTINEL"));
    }
}

#[test]
fn raw_value_key_survives_ordinary_value_decoding() {
    // This deliberately fails if feature unification enables serde_json/raw_value:
    // that feature reinterprets this ordinary object key in every Value decoder.
    let value: Value =
        serde_json::from_slice(br#"{"$serde_json::private::RawValue":"{\"store\":true}"}"#)
            .unwrap();
    assert_eq!(
        value["$serde_json::private::RawValue"].as_str(),
        Some(r#"{"store":true}"#),
        "serde_json/raw_value changes how Value decodes the private RawValue key"
    );
    assert_eq!(value.as_object().unwrap().len(), 1);
}

#[test]
fn private_key_spellings_follow_the_wire_envelope() {
    let required = WireControls::default();
    for key in [
        "$serde_json::private::RawValue",
        "$serde_json::private::Number",
    ] {
        for (surface, field, template) in [
            (
                OpenAiChat,
                "body",
                r#"{"model":"m","messages":[],"KEY":"1"}"#,
            ),
            (
                OpenAiResponses,
                "body",
                r#"{"model":"m","input":"x","KEY":"1"}"#,
            ),
            (
                OpenRouterChat,
                "body",
                r#"{"model":"a/b","messages":[],"KEY":"1"}"#,
            ),
            (
                OpenRouterChat,
                "provider",
                r#"{"model":"a/b","messages":[],"provider":{"KEY":"1"}}"#,
            ),
            (
                OpenRouterChat,
                "messages[]",
                r#"{"model":"a/b","messages":[{"role":"user","content":"x","KEY":"1"}]}"#,
            ),
        ] {
            let body = template.replace("KEY", key);
            assert!(matches!(surface.check_request(body.as_bytes(), required),
                Err(ConvertError::InvalidField {field: found, reason})
                    if &*found == field && &*reason == "unrecognized member"));
        }
        for (surface, field, template) in [
            (
                OpenRouterChat,
                "parameters",
                r#"{"model":"a/b","messages":[],"tools":[{"type":"function","function":{"name":"f","parameters":SCHEMA}}]}"#,
            ),
            (
                OpenAiChat,
                "schema",
                r#"{"model":"m","messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":SCHEMA}}}"#,
            ),
            (
                OpenAiResponses,
                "schema",
                r#"{"model":"m","input":"x","text":{"format":{"type":"json_schema","name":"n","schema":SCHEMA}}}"#,
            ),
        ] {
            for schema in [
                r#"{"KEY":"unparsed author text"}"#,
                r#"{"KEY":[{"KEY":true}]}"#,
                "false",
            ] {
                let body = template.replace("SCHEMA", &schema.replace("KEY", key));
                surface.check_request(body.as_bytes(), required).unwrap();
            }
            let duplicate = template.replace("SCHEMA", &r#"{"KEY":1,"KEY":2}"#.replace("KEY", key));
            assert_duplicate(surface.check_request(duplicate.as_bytes(), required));
            // A real number can be presented as a Serde map with arbitrary_precision.
            // The schema root requires a wire object or boolean.
            let number = template.replace("SCHEMA", "123456789012345678901234567890");
            assert_invalid(
                surface.check_request(number.as_bytes(), required),
                field,
                "expected schema object or boolean",
            );
        }
    }
}

#[test]
fn schema_number_syntax_follows_the_unified_json_reader() {
    // Cargo unifies serde_json features across dependencies. Its integer
    // constructor identifies the active range without parsing a JSON token.
    let arbitrary_precision = serde_json::Number::from_u128(u128::MAX).is_some();
    for (token, expected) in [
        ("0", true),
        ("-2.5e+3", true),
        ("1e308", true),
        ("1e999", arbitrary_precision),
        ("01", false),
        ("1.", false),
        ("1e+", false),
        ("+1", false),
        ("NaN", false),
    ] {
        let body = format!(
            r#"{{"model":"m","messages":[],"response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{{"const":{token}}}}}}}}}"#
        );
        assert_eq!(
            OpenAiChat
                .check_request(body.as_bytes(), WireControls::default())
                .is_ok(),
            expected,
            "{token}"
        );
    }
}

#[test]
fn byte_depth_value_and_syntax_limits_apply_to_the_wire() {
    let check_error = |body: &[u8], expected: &str| {
        assert!(
            matches!(OpenAiChat.check_request(body, WireControls::default()), Err(ConvertError::InvalidField {field, reason}) if &*field == "body" && &*reason == expected)
        );
    };
    let required = WireControls::default();
    let mut padded = br#"{"model":"acme/model","messages":[]}"#.to_vec();
    padded.resize(1024 * 1024, b' ');
    OpenAiChat.check_request(&padded, required).unwrap();
    padded.push(b' ');
    check_error(&padded, "byte limit exceeded");
    // Four enclosing objects plus the arrays. A numeric leaf costs no container
    // depth even when serde_json uses its arbitrary-precision representation.
    let schema_body = |n: usize| {
        format!(
            r#"{{"model":"acme/model","messages":[],"response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{{"a":{}1.25{}}}}}}}}}"#,
            "[".repeat(n),
            "]".repeat(n)
        )
    };
    OpenAiChat
        .check_request(schema_body(60).as_bytes(), required)
        .unwrap();
    check_error(schema_body(61).as_bytes(), "nesting limit exceeded");
    // Root, model, messages, stop, then one value per stop string.
    let mut stops = vec![""; 65_536 - 4];
    let stop_body = |values: &[&str]| {
        serde_json::to_vec(&json!({"model":"acme/model","messages":[],"stop":values})).unwrap()
    };
    OpenAiChat
        .check_request(&stop_body(&stops), required)
        .unwrap();
    stops.push("");
    check_error(&stop_body(&stops), "value limit exceeded");
    // Nine values including the schema's array, then one per number in it.
    let numeric_schema = |n: usize| {
        let values = vec!["1.25"; n].join(",");
        format!(
            r#"{{"model":"m","messages":[],"response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{{"enum":[{values}]}}}}}}}}"#
        )
    };
    OpenAiChat
        .check_request(numeric_schema(65_536 - 9).as_bytes(), required)
        .unwrap();
    check_error(
        numeric_schema(65_536 - 8).as_bytes(),
        "value limit exceeded",
    );
    for raw in [
        br#"{"model":"acme/model","messages":[]}{}"#.as_slice(),
        br#"{"model":"a/b","messages":[],}"#,
        br#"{"model":"a/b","messages":[] "stream":true}"#,
        br#"{"model":"a/b","messages":[],"stop":["\ud800"]}"#,
        b"{\"model\":\"a/b\",\"messages\":[],\"stop\":[\"\xff\"]}",
        b"{",
        b"\xff",
    ] {
        check_error(raw, "invalid JSON");
    }
}
