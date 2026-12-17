#![no_main]

use libfuzzer_sys::fuzz_target;
use llmserde_providers::wire_controls::{DataCollection, WireControls, WireSurface};

#[path = "wire_controls_check/oracle.rs"]
mod oracle;
use oracle::oracle;

fn probe(
    data: &[u8],
    surface: WireSurface,
    required: WireControls,
    store: Option<bool>,
    collection: Option<&str>,
    zdr: Option<bool>,
) {
    let pin = if surface == WireSurface::OpenRouterChat {
        "openai/gpt-4o"
    } else {
        "gpt-4o"
    };
    let checked = surface.check_request(data, required).is_ok();
    let pinned = surface.check_request_for_model(data, required, pin).is_ok();
    if checked || pinned {
        let model = oracle(data, surface, store, collection, zdr);
        assert!(checked);
        assert_eq!(pinned, model == pin);
        surface
            .check_request_for_model(data, required, &model)
            .unwrap();
        // Even when the corpus model equals the fixed pin, exercise a different valid pin.
        let other = if model == "a/b" { "c/d" } else { "a/b" };
        assert!(surface
            .check_request_for_model(data, required, other)
            .is_err());
    }
}

fuzz_target!(|data: &[u8]| {
    for surface in [WireSurface::OpenAiChat, WireSurface::OpenAiResponses] {
        for store in [None, Some(false), Some(true)] {
            let mut required = WireControls::default();
            if let Some(value) = store {
                required = required.with_store(value);
            }
            probe(data, surface, required, store, None, None);
        }
    }
    for collection in [
        None,
        Some((DataCollection::Allow, "allow")),
        Some((DataCollection::Deny, "deny")),
    ] {
        for zdr in [None, Some(false), Some(true)] {
            let mut required = WireControls::default();
            if let Some((value, _)) = collection {
                required = required.with_data_collection(value);
            }
            if let Some(value) = zdr {
                required = required.with_zdr(value);
            }
            probe(
                data,
                WireSurface::OpenRouterChat,
                required,
                None,
                collection.map(|(_, s)| s),
                zdr,
            );
        }
    }
});
