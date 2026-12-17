use std::collections::BTreeMap;

use llmserde_providers::wire_controls::WireSurface;

// Scan the original bytes into a tree before inspecting the envelopes. Every
// object, including every object in a schema, goes through the same insertion
// check. Scalar tokens are decoded separately from the structural walk.
type Object<'a> = BTreeMap<String, Node<'a>>;

enum Node<'a> {
    Object(Object<'a>),
    Array(Vec<Node<'a>>),
    Scalar(&'a [u8]),
}

fn whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

fn trim(mut bytes: &[u8]) -> &[u8] {
    while bytes.first().copied().is_some_and(whitespace) {
        bytes = &bytes[1..];
    }
    bytes
}

fn eat(rest: &mut &[u8], delimiter: u8) -> bool {
    *rest = trim(rest);
    if rest.first() == Some(&delimiter) {
        *rest = &rest[1..];
        return true;
    }
    false
}

fn take_string<'a>(rest: &mut &'a [u8]) -> &'a [u8] {
    assert_eq!(rest.first(), Some(&b'"'));
    let mut bytes = rest.iter().enumerate().skip(1);
    while let Some((i, b)) = bytes.next() {
        match b {
            b'"' => {
                let (string, after) = rest.split_at(i + 1);
                *rest = after;
                return string;
            }
            b'\\' => {
                bytes.next().unwrap();
            }
            _ => {}
        }
    }
    panic!("unterminated string in accepted body")
}

impl<'a> Node<'a> {
    fn scan(rest: &mut &'a [u8], depth: usize, count: &mut usize) -> Self {
        *count += 1;
        assert!(*count <= 65_536, "value limit");
        *rest = trim(rest);
        if matches!(rest.first(), Some(b'[' | b'{')) {
            assert!(depth < 64, "container depth limit");
        }
        if eat(rest, b'{') {
            let mut members = Object::new();
            if !eat(rest, b'}') {
                loop {
                    let name = serde_json::from_slice::<String>(take_string(rest)).unwrap();
                    assert!(eat(rest, b':'));
                    assert!(
                        members
                            .insert(name, Self::scan(rest, depth + 1, count))
                            .is_none(),
                        "duplicate object member"
                    );
                    if eat(rest, b'}') {
                        break;
                    }
                    assert!(eat(rest, b','));
                    *rest = trim(rest);
                }
            }
            Self::Object(members)
        } else if eat(rest, b'[') {
            let mut items = Vec::new();
            if !eat(rest, b']') {
                loop {
                    items.push(Self::scan(rest, depth + 1, count));
                    if eat(rest, b']') {
                        break;
                    }
                    assert!(eat(rest, b','));
                }
            }
            Self::Array(items)
        } else if rest.starts_with(b"\"") {
            let token = take_string(rest);
            serde_json::from_slice::<String>(token).unwrap();
            Self::Scalar(token)
        } else {
            let n = rest
                .iter()
                .position(|&b| whitespace(b) || matches!(b, b',' | b']' | b'}'))
                .unwrap_or(rest.len());
            assert!(n > 0);
            let (scalar, after) = rest.split_at(n);
            *rest = after;
            if !matches!(scalar, b"null" | b"true" | b"false") {
                serde_json::from_slice::<serde_json::Number>(scalar).unwrap();
            }
            Self::Scalar(scalar)
        }
    }

    fn object(&self) -> &Object<'a> {
        match self {
            Self::Object(members) => members,
            _ => panic!("expected object"),
        }
    }

    fn listed(&self, keys: &[&str]) -> &Object<'a> {
        let members = self.object();
        assert!(
            members.keys().all(|k| keys.contains(&k.as_str())),
            "unlisted member"
        );
        members
    }

    fn array(&self) -> &[Node<'a>] {
        match self {
            Self::Array(items) => items,
            _ => panic!("expected array"),
        }
    }

    fn scalar(&self) -> &'a [u8] {
        match self {
            Self::Scalar(bytes) => bytes,
            _ => panic!("expected scalar"),
        }
    }

    fn string(&self) -> String {
        serde_json::from_slice(self.scalar()).unwrap()
    }

    fn boolean(&self) -> bool {
        match self.scalar() {
            b"true" => true,
            b"false" => false,
            _ => panic!("expected boolean"),
        }
    }

    fn schema(&self) {
        assert!(matches!(
            self,
            Node::Object(_) | Node::Scalar(b"true" | b"false")
        ));
    }
}

fn function_tool<'a, 'b>(tool: &'a Node<'b>, outer: &[&str], inner: &[&str]) -> &'a Object<'b> {
    let tool = tool.listed(outer);
    assert_eq!(tool["type"].string(), "function");
    let function = tool["function"].listed(inner);
    function["name"].string();
    if let Some(description) = function.get("description") {
        description.string();
    }
    if let Some(strict) = function.get("strict") {
        strict.boolean();
    }
    function
}

fn format_envelope(format: &Node<'_>, chat: bool) {
    match format.object()["type"].string().as_str() {
        "text" | "json_object" => {
            format.listed(&["type"]);
        }
        "json_schema" => {
            let descriptor = if chat {
                let wrapper = format.listed(&["type", "json_schema"]);
                wrapper["json_schema"].listed(&["name", "description", "strict", "schema"])
            } else {
                format.listed(&["type", "name", "description", "strict", "schema"])
            };
            descriptor["name"].string();
            descriptor["schema"].schema();
            if let Some(description) = descriptor.get("description") {
                description.string();
            }
            if let Some(strict) = descriptor.get("strict") {
                strict.boolean();
            }
        }
        _ => panic!("unknown format"),
    }
}

fn chat_envelopes(root: &Object<'_>) {
    for message in root["messages"].array() {
        let message = message.listed(&["role", "content", "name", "tool_calls", "tool_call_id"]);
        let role = message["role"].string();
        assert!(matches!(
            role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ));
        for key in ["name", "tool_call_id"] {
            if let Some(value) = message.get(key) {
                value.string();
            }
        }
        match &message["content"] {
            Node::Array(parts) => {
                for part in parts {
                    let part = part.listed(&["type", "text"]);
                    assert_eq!(part["type"].string(), "text");
                    part["text"].string();
                }
            }
            Node::Scalar(b"null") => {
                assert_eq!(role, "assistant");
                assert!(!message["tool_calls"].array().is_empty());
            }
            text => {
                text.string();
            }
        }
        if let Some(calls) = message.get("tool_calls") {
            for call in calls.array() {
                call.object()["id"].string();
                function_tool(call, &["type", "id", "function"], &["name", "arguments"])
                    ["arguments"]
                    .string();
            }
        }
    }
    if let Some(tools) = root.get("tools") {
        for tool in tools.array() {
            function_tool(
                tool,
                &["type", "function"],
                &["name", "description", "strict", "parameters"],
            )["parameters"]
                .schema();
        }
    }
    if let Some(choice) = root.get("tool_choice") {
        match choice {
            Node::Object(_) => {
                function_tool(choice, &["type", "function"], &["name"]);
            }
            _ => assert!(matches!(
                choice.string().as_str(),
                "auto" | "none" | "required"
            )),
        }
    }
    if let Some(format) = root.get("response_format") {
        format_envelope(format, true);
    }
}

fn plain_router_model(model: &str) -> bool {
    let Some((author, slug)) = model.split_once('/') else {
        return false;
    };
    author != "openrouter"
        && [author, slug].into_iter().all(|segment| {
            let mut needs_alnum = true;
            for b in segment.bytes() {
                match b {
                    b'a'..=b'z' | b'0'..=b'9' => needs_alnum = false,
                    b'.' | b'-' | b'_' if !needs_alnum => needs_alnum = true,
                    _ => return false,
                }
            }
            !needs_alnum
        })
}

pub fn oracle(
    data: &[u8],
    surface: WireSurface,
    store: Option<bool>,
    collection: Option<&str>,
    zdr: Option<bool>,
) -> String {
    let mut rest = data;
    assert!(data.len() <= 1024 * 1024, "byte limit");
    let tree = Node::scan(&mut rest, 0, &mut 0);
    assert!(trim(rest).is_empty());
    let root = tree.object();
    let chat = surface != WireSurface::OpenAiResponses;
    let router = surface == WireSurface::OpenRouterChat;
    assert!(root.keys().all(|key| match key.as_str() {
        "model" | "stream" | "temperature" | "top_p" => true,
        "messages" | "max_tokens" | "stop" | "response_format" | "tools" | "tool_choice" => chat,
        "input" | "instructions" | "max_output_tokens" | "text" => !chat,
        "provider" => router,
        "store" => !router,
        _ => false,
    }));
    for key in ["temperature", "top_p"] {
        if let Some(value) = root.get(key) {
            serde_json::from_slice::<f64>(value.scalar()).unwrap();
        }
    }
    for key in ["max_tokens", "max_output_tokens"] {
        if let Some(value) = root.get(key) {
            serde_json::from_slice::<u32>(value.scalar()).unwrap();
        }
    }
    if let Some(stream) = root.get("stream") {
        stream.boolean();
    }
    if let Some(stop) = root.get("stop") {
        for item in stop.array() {
            item.string();
        }
    }
    if let Some(instructions) = root.get("instructions") {
        instructions.string();
    }
    if chat {
        chat_envelopes(root);
    } else {
        root["input"].string();
        if let Some(text) = root.get("text") {
            if let Some(format) = text.listed(&["format"]).get("format") {
                format_envelope(format, false);
            }
        }
    }
    let model = root["model"].string();
    assert!((1..=128).contains(&model.len()));
    if router {
        assert!(plain_router_model(&model));
        if root.contains_key("provider") || collection.is_some() || zdr.is_some() {
            let provider = root["provider"].listed(&["data_collection", "zdr"]);
            let actual = provider.get("data_collection").map(Node::string);
            assert!(matches!(actual.as_deref(), None | Some("allow" | "deny")));
            if let Some(expected) = collection {
                assert_eq!(actual.as_deref(), Some(expected));
            }
            let actual = provider.get("zdr").map(Node::boolean);
            if let Some(expected) = zdr {
                assert_eq!(actual, Some(expected));
            }
        }
    } else {
        assert!(model
            .bytes()
            .all(|b| (b'!'..=b'~').contains(&b) && !b"\"\\?#%".contains(&b)));
        let actual = root.get("store").map(Node::boolean);
        if let Some(expected) = store {
            assert_eq!(actual, Some(expected));
        }
    }
    model
}
