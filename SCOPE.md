# What belongs in this crate

`llmserde-providers` is the wire layer: canonical chat types, provider
adapters, stream decoding, response accumulation. It is developed alongside a
proprietary agent runtime that consumes it. This document exists so that
relationship stays visible and stays one-directional.

---

## The rule

> **No type, field, or behaviour exists in this crate because one downstream
> consumer wants it.**
>
> It exists because a provider sends it, a caller must construct it to reach a
> provider, or it is the canonical shape several providers map onto. If the
> answer to "why is this here?" names a specific application, it belongs in
> that application.

Written down while it is still free to write down. The cost of a shared
substrate drifting is not paid on the day it drifts — it is paid a year later,
when the crate is full of shapes that only make sense to one program, and every
external contributor has to be told which parts to ignore.

### What it rules out, concretely

- A field on `ChatResponse` because a runtime wants to carry its own trace id
  through. That is the runtime's metadata; `extra` already exists for
  *provider* fields, and a consumer wanting to carry its own state should hold
  its own struct.
- A `#[non_exhaustive]` enum variant for a state that only a particular
  orchestrator distinguishes.
- A convenience method that encodes one application's retry, fallback, or
  approval policy. Policy is not a wire format.
- A feature flag named after a product rather than a provider or a capability.

### What it does *not* rule out

Being useful. If a canonical shape is right for the wire, the fact that a
particular consumer benefits most from it is irrelevant — the test is whether a
second, unrelated client would want it too. `reasoning_content` is on
`Message` because five vendors ship a reasoning channel, not because anything
downstream asked for one.

---

## Direction of dependency

```
llmserde-jsonschema  ←  llmserde-providers  ←  llmserde  ←  {typed, cli, bindings}
                                ↑
                        applications, including proprietary ones
```

Arrows point one way, always. `cargo-deny` enforces the half that can be
enforced: `deny.toml` bans the proprietary crates by name, so a dependency edge
pointing the wrong way is a build failure rather than something a reviewer has
to notice. Verified by adding one and watching `bans FAILED`.

The half that cannot be mechanised is the shape of the types, which is why the
rule above is written in prose and belongs in every review.

---

## Why the boundary is here and not somewhere else

The wire substrate is a public good. Every client that talks to several LLM
providers rediscovers the same six wire formats, the same delta-versus-snapshot
question, the same tool-call argument encoding mismatch, and the same silent
data loss when a vendor adds a field. One shared, well-tested implementation of
that is useful independently of any agent platform, including to competing
implementations. Its contract is protocol conversion, not application
orchestration. Using or contributing to it requires no proprietary component.

Above the wire, the choices stop being facts about vendors and start being
opinions about how agent programs should be written. Opinions are what a
product is. That is where the line is drawn, and it is not a grudging one: the
substrate is genuinely more valuable to its owner when other people depend on
it, because a corpus of conformance cases contributed by other implementations
is worth more than one written alone.

---

## For contributors

You do not need to know anything about the proprietary side to work here, and
nothing in this crate should require you to. If you hit something that only
makes sense in terms of an application you cannot see, that is a bug in this
crate's scope — please say so in the issue.

See also:

- [`conformance/README.md`](conformance/README.md) — the shared dataset, and
  how to replay it against an implementation that is not this one
- [`PROVIDER_MAINTENANCE.md`](PROVIDER_MAINTENANCE.md) — how vendor drift is
  tracked
- [`COMPATIBILITY.md`](COMPATIBILITY.md) — what each provider supports
