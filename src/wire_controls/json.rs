//! A forward-only reader for the original JSON. Dispatch containers by their
//! wire delimiter: with arbitrary_precision, deserialize_any can present a
//! number to a Serde visitor as a map. Only real containers spend depth here.

use std::{borrow::Cow, collections::HashSet};

use serde::Deserialize;

use super::{invalid, missing, ConvertError};

pub(super) type Result<T> = std::result::Result<T, ConvertError>;

pub(super) const MAX_BYTES: usize = 1024 * 1024;
const MAX_DEPTH: usize = 64;
const MAX_VALUES: usize = 65_536;

fn syntax() -> ConvertError {
    invalid("body", "invalid JSON")
}

#[derive(Deserialize)]
#[serde(transparent)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

pub(super) struct Members<'a>(HashSet<Cow<'a, str>>);

impl Members<'_> {
    pub(super) fn require(&self, name: &'static str) -> Result<()> {
        if self.0.contains(name) {
            Ok(())
        } else {
            Err(missing(name))
        }
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

pub(super) struct Reader<'a> {
    rest: &'a [u8],
    depth: usize,
    remaining: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(body: &'a [u8]) -> Result<Self> {
        if body.len() > MAX_BYTES {
            return Err(invalid("body", "byte limit exceeded"));
        }
        Ok(Self {
            rest: body,
            depth: 0,
            remaining: MAX_VALUES,
        })
    }

    fn peek(&mut self) -> Option<u8> {
        while matches!(self.rest.first(), Some(b' ' | b'\r' | b'\t' | b'\n')) {
            self.rest = &self.rest[1..];
        }
        self.rest.first().copied()
    }

    pub(super) fn value_start(&mut self) -> Result<u8> {
        match self.peek() {
            Some(b @ (b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9')) => Ok(b),
            _ => Err(syntax()),
        }
    }

    pub(super) fn finish(mut self) -> Result<()> {
        if self.peek().is_none() {
            Ok(())
        } else {
            Err(syntax())
        }
    }

    fn count_value(&mut self) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or_else(|| invalid("body", "value limit exceeded"))?;
        Ok(())
    }

    // Use the typed Serde decoder for each scalar, including escape, UTF-8
    // and number validation. Object names use the same decoder without
    // counting as values. Never propagate its input-dependent errors.
    fn decode<T: Deserialize<'a>>(&mut self, field: &'static str) -> Result<T> {
        let mut stream = serde_json::Deserializer::from_slice(self.rest).into_iter::<T>();
        let value = stream.next().ok_or_else(syntax)?.map_err(|e| {
            if e.is_data() {
                invalid(field, "invalid field type")
            } else {
                syntax()
            }
        })?;
        self.rest = &self.rest[stream.byte_offset()..];
        Ok(value)
    }

    pub(super) fn scalar<T: Deserialize<'a>>(&mut self, field: &'static str) -> Result<T> {
        self.count_value()?;
        self.decode(field)
    }

    pub(super) fn string(&mut self, field: &'static str) -> Result<Cow<'a, str>> {
        self.scalar::<Text<'_>>(field).map(|s| s.0)
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.rest = &self.rest[1..];
            true
        } else {
            false
        }
    }

    fn container(
        &mut self,
        field: &'static str,
        open: u8,
        close: u8,
        mut item: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        if self.value_start()? != open {
            return Err(invalid(
                field,
                if open == b'{' {
                    "expected object"
                } else {
                    "expected array"
                },
            ));
        }
        self.count_value()?;
        if self.depth == MAX_DEPTH {
            return Err(invalid("body", "nesting limit exceeded"));
        }
        self.rest = &self.rest[1..];
        self.depth += 1;
        let mut count = 0;
        if !self.eat(close) {
            loop {
                item(self)?;
                count += 1;
                if self.eat(close) {
                    break;
                }
                if !self.eat(b',') {
                    return Err(syntax());
                }
            }
        }
        self.depth -= 1;
        Ok(count)
    }

    pub(super) fn array(
        &mut self,
        field: &'static str,
        element: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        self.container(field, b'[', b']', element)
    }

    pub(super) fn object(
        &mut self,
        field: &'static str,
        mut member: impl FnMut(&mut Self, &str) -> Result<()>,
    ) -> Result<Members<'a>> {
        let mut names = HashSet::new();
        self.container(field, b'{', b'}', |r| {
            if r.peek() != Some(b'"') {
                return Err(syntax());
            }
            let Text(name) = r.decode(field)?;
            if !r.eat(b':') {
                return Err(syntax());
            }
            if names.contains(&name) {
                return Err(invalid("body", "duplicate object member"));
            }
            member(r, &name)?;
            names.insert(name);
            Ok(())
        })?;
        Ok(Members(names))
    }

    pub(super) fn schema(&mut self, field: &'static str) -> Result<()> {
        match self.value_start()? {
            b'{' | b't' | b'f' => self.skip(),
            _ => Err(invalid(field, "expected schema object or boolean")),
        }
    }

    // Schema author keys are unrestricted. Walk the contents with the same
    // duplicate and budget checks, discarding each value as it is read.
    fn skip(&mut self) -> Result<()> {
        match self.value_start()? {
            b'{' => self.object("schema", |r, _| r.skip()).map(drop),
            b'[' => self.array("schema", Self::skip).map(drop),
            b'"' => self.string("schema").map(drop),
            b't' | b'f' => self.scalar::<bool>("schema").map(drop),
            b'n' => self.scalar::<()>("schema"),
            _ => self.scalar::<serde_json::Number>("schema").map(drop),
        }
    }
}
