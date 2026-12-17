//! Closed envelopes. Each member is checked as it arrives. Conditions that
//! depend on siblings are checked when the object closes, in any key order.

use super::{
    invalid,
    json::{Reader, Result},
    missing, ConvertError, DataCollection, WireControls, WireSurface,
};

const MAX_MODEL_BYTES: usize = 128;

fn model(surface: WireSurface, value: &str, pin: Option<&str>) -> Result<()> {
    if value.is_empty() || value.len() > MAX_MODEL_BYTES {
        return Err(invalid("model", "invalid model length"));
    }
    if surface == WireSurface::OpenRouterChat {
        let valid = value.split_once('/').is_some_and(|(author, slug)| {
            author != "openrouter" && plain_segment(author) && plain_segment(slug)
        });
        if !valid {
            return Err(invalid("model", "expected plain OpenRouter model"));
        }
    } else if !value
        .bytes()
        .all(|b| b.is_ascii_graphic() && !matches!(b, b'"' | b'\\' | b'?' | b'#' | b'%'))
    {
        return Err(invalid("model", "invalid model character"));
    }
    if pin.is_some_and(|expected| expected != value) {
        return Err(invalid("model", "model differs"));
    }
    Ok(())
}

fn plain_segment(segment: &str) -> bool {
    segment.split(['.', '_', '-']).all(|word| {
        !word.is_empty()
            && word
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    })
}

fn unlisted(object: &'static str) -> ConvertError {
    invalid(object, "unrecognized member")
}

pub(super) fn request(
    surface: WireSurface,
    body: &[u8],
    required: WireControls,
    expected_model: Option<&str>,
) -> Result<()> {
    required.ensure_supported(surface.supported_controls())?;
    let chat = match surface {
        WireSurface::OpenAiChat | WireSurface::OpenRouterChat => true,
        WireSurface::OpenAiResponses => false,
        WireSurface::Other => {
            return Err(ConvertError::UnsupportedFeature {
                feature: "closed request check".into(),
            })
        }
    };
    let mut reader = Reader::new(body)?;
    let mut actual = WireControls::default();
    let fields = reader.object("body", |r, key| match key {
        "model" => model(surface, &r.string("model")?, expected_model),
        "temperature" => r.scalar::<f64>("temperature").map(drop),
        "top_p" => r.scalar::<f64>("top_p").map(drop),
        "stream" => r.scalar::<bool>("stream").map(drop),
        "store" if surface != WireSurface::OpenRouterChat => {
            actual.store = Some(r.scalar("store")?);
            Ok(())
        }
        "provider" if surface == WireSurface::OpenRouterChat => r
            .object("provider", |r, key| {
                match key {
                    "data_collection" => {
                        let value = DataCollection::try_from(
                            r.scalar::<String>("provider.data_collection")?,
                        )
                        .map_err(|reason| invalid("provider.data_collection", reason))?;
                        actual.provider.data_collection = Some(value);
                    }
                    "zdr" => actual.provider.zdr = Some(r.scalar("provider.zdr")?),
                    _ => return Err(unlisted("provider")),
                }
                Ok(())
            })
            .map(drop),
        _ if chat => chat_member(r, key),
        _ => response_member(r, key),
    })?;
    reader.finish()?;
    fields.require("model")?;
    fields.require(if chat { "messages" } else { "input" })?;
    require_control("store", required.store, actual.store)?;
    require_control(
        "provider.data_collection",
        required.provider.data_collection,
        actual.provider.data_collection,
    )?;
    require_control("provider.zdr", required.provider.zdr, actual.provider.zdr)
}

fn require_control<T: Eq>(
    path: &'static str,
    required: Option<T>,
    actual: Option<T>,
) -> Result<()> {
    match (required, actual) {
        (Some(_), None) => Err(missing(path)),
        (Some(wanted), Some(found)) if wanted != found => {
            Err(invalid(path, "control value differs"))
        }
        _ => Ok(()),
    }
}

fn chat_member(r: &mut Reader<'_>, key: &str) -> Result<()> {
    match key {
        "messages" => r.array("messages", message).map(drop),
        "max_tokens" => r.scalar::<u32>("max_tokens").map(drop),
        "stop" => r.array("stop", |r| r.string("stop").map(drop)).map(drop),
        "response_format" => output_format(r, Format::Chat),
        "tools" => r
            .array("tools", |r| function_tool(r, Tool::Declaration))
            .map(drop),
        "tool_choice" if r.value_start()? == b'"' => match r.string("tool_choice")?.as_ref() {
            "auto" | "none" | "required" => Ok(()),
            _ => Err(invalid("tool_choice", "unknown mode")),
        },
        "tool_choice" => function_tool(r, Tool::Choice),
        _ => Err(unlisted("body")),
    }
}

fn response_member(r: &mut Reader<'_>, key: &str) -> Result<()> {
    match key {
        "input" => r.string("input").map(drop),
        "instructions" => r.string("instructions").map(drop),
        "max_output_tokens" => r.scalar::<u32>("max_output_tokens").map(drop),
        "text" => r
            .object("text", |r, key| match key {
                "format" => output_format(r, Format::Responses),
                _ => Err(unlisted("text")),
            })
            .map(drop),
        _ => Err(unlisted("body")),
    }
}

fn message(r: &mut Reader<'_>) -> Result<()> {
    let mut assistant = false;
    let mut null_content = false;
    let mut calls = 0;
    let fields = r.object("messages[]", |r, key| match key {
        "role" => {
            assistant = match r.string("messages[].role")?.as_ref() {
                "assistant" => true,
                "system" | "developer" | "user" | "tool" => false,
                _ => return Err(invalid("messages[].role", "unknown role")),
            };
            Ok(())
        }
        "content" => match r.value_start()? {
            b'"' => r.string("messages[].content").map(drop),
            b'[' => r.array("messages[].content", text_part).map(drop),
            b'n' => {
                r.scalar::<()>("messages[].content")?;
                null_content = true;
                Ok(())
            }
            _ => Err(invalid("messages[].content", "unsupported content shape")),
        },
        "name" => r.string("name").map(drop),
        "tool_call_id" => r.string("tool_call_id").map(drop),
        "tool_calls" => {
            calls = r.array("tool_calls", |r| function_tool(r, Tool::Call))?;
            Ok(())
        }
        _ => Err(unlisted("messages[]")),
    })?;
    fields.require("role")?;
    fields
        .require("content")
        .map_err(|_| missing("messages[].content"))?;
    if null_content && !(assistant && calls > 0) {
        return Err(invalid("messages[].content", "unsupported content shape"));
    }
    Ok(())
}

fn text_part(r: &mut Reader<'_>) -> Result<()> {
    let fields = r.object("content[]", |r, key| match key {
        "type" if r.string("content[].type")? == "text" => Ok(()),
        "type" => Err(invalid("content[].type", "expected text part")),
        "text" => r.string("text").map(drop),
        _ => Err(unlisted("content[]")),
    })?;
    fields.require("type")?;
    fields.require("text")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Declaration,
    Call,
    Choice,
}

fn function_tool(r: &mut Reader<'_>, kind: Tool) -> Result<()> {
    let path = match kind {
        Tool::Declaration => "tools[]",
        Tool::Call => "tool_calls[]",
        Tool::Choice => "tool_choice",
    };
    let fields = r.object(path, |r, key| match key {
        "type" if r.string("type")? == "function" => Ok(()),
        "type" => Err(invalid(path, "expected function tool")),
        "id" if kind == Tool::Call => r.string("id").map(drop),
        "function" => function(r, kind),
        _ => Err(unlisted(path)),
    })?;
    fields.require("type")?;
    fields.require("function")?;
    if kind == Tool::Call {
        fields.require("id")?;
    }
    Ok(())
}

fn function(r: &mut Reader<'_>, kind: Tool) -> Result<()> {
    let fields = r.object("function", |r, key| match key {
        "name" => r.string("name").map(drop),
        "description" if kind == Tool::Declaration => r.string("description").map(drop),
        "strict" if kind == Tool::Declaration => r.scalar::<bool>("strict").map(drop),
        "parameters" if kind == Tool::Declaration => r.schema("parameters"),
        "arguments" if kind == Tool::Call => r.string("arguments").map(drop),
        _ => Err(unlisted("function")),
    })?;
    fields.require("name")?;
    match kind {
        Tool::Declaration => fields.require("parameters"),
        Tool::Call => fields.require("arguments"),
        Tool::Choice => Ok(()),
    }
}

fn descriptor_member(r: &mut Reader<'_>, key: &str, path: &'static str) -> Result<()> {
    match key {
        "name" => r.string("name").map(drop),
        "description" => r.string("description").map(drop),
        "strict" => r.scalar::<bool>("strict").map(drop),
        "schema" => r.schema("schema"),
        _ => Err(unlisted(path)),
    }
}

#[derive(PartialEq, Eq)]
enum Format {
    Chat,
    Responses,
}

fn output_format(r: &mut Reader<'_>, format: Format) -> Result<()> {
    let path = match format {
        Format::Chat => "response_format",
        Format::Responses => "text.format",
    };
    let mut json_schema = false;
    let fields = r.object(path, |r, key| match key {
        "type" => {
            json_schema = match r.string("type")?.as_ref() {
                "text" | "json_object" => false,
                "json_schema" => true,
                _ => return Err(invalid(path, "unknown format")),
            };
            Ok(())
        }
        "json_schema" if format == Format::Chat => {
            let descriptor = r.object("json_schema", |r, key| {
                descriptor_member(r, key, "json_schema")
            })?;
            descriptor.require("name")?;
            descriptor.require("schema")
        }
        _ if format == Format::Responses => descriptor_member(r, key, path),
        _ => Err(unlisted(path)),
    })?;
    fields.require("type")?;
    if json_schema {
        if format == Format::Chat {
            fields.require("json_schema")
        } else {
            fields.require("name")?;
            fields.require("schema")
        }
    } else if fields.len() == 1 {
        Ok(())
    } else {
        Err(unlisted(path))
    }
}
