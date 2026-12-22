# Contributing to llmserde-providers

A useful first change is a small example of a request or response the adapter
handles incorrectly. Include the provider, endpoint, API version if known,
crate version and features. Show the expected fields alongside what you got.
Use synthetic data and leave out prompts, credentials and customer records.
Report suspected vulnerabilities [privately](SECURITY.md).

## Reproduce a decoding difference

With just this repository and Python 3.10 or later, run the reference decoder
from the repository root.

```sh
python3 conformance/examples/replay.py
python3 scripts/test_replay.py
```

Check the case statuses. The reference decoder covers a subset of protocols,
so a successful run can still report unsupported cases.

- **Rust adapter regression** — add a failing example to the relevant test in
  [tests/](tests/). [Vendor wire tests](tests/vendor_wire_contract_tests.rs)
  show how to derive expectations from a provider contract. Cite the source,
  check structured fields and include a control that should behave differently.
- **Language-independent case** — edit [conformance/](conformance/README.md)
  here. The [distribution](https://github.com/llmserde/llmserde-conformance)
  is generated. Follow the [index update instructions](PROVIDER_MAINTENANCE.md#the-corpus-is-a-published-artefact)
  and include the updated index with the case.
- **Vendor API change** — check the [maintenance guide](PROVIDER_MAINTENANCE.md#what-to-do-with-a-reported-field)
  before updating the comparison baseline.

## Run the Rust tests

Use Rust 1.88 or later. A source build needs two sibling repositories.
The test harness uses the core parser, and the optional schema feature uses
`llmserde-jsonschema`. Starting in an empty directory, clone all three.

```sh
git clone https://github.com/llmserde/llmserde-providers.git
git clone https://github.com/llmserde/llmserde.git
git clone https://github.com/llmserde/llmserde-jsonschema.git
cd llmserde-providers
cargo test --locked --all-features --test vendor_wire_contract_tests
```

For a broader check, run the following commands. CI pins sibling revisions
in [release/manifest.json](release/manifest.json) and also checks individual
[feature combinations](.github/workflows/ci.yml).

```sh
cargo test --locked --all-features
cargo clippy --locked --all-features --all-targets -- -D warnings
cargo fmt --all --check
cargo doc --locked --no-deps --all-features
```

## Review checklist

- Explain the behavior change and how to reproduce it. Link related pull
  requests if a change spans repositories.
- Keep provider behavior separate from application policy. Check [scope](SCOPE.md)
  before adding a type. Update [the type policy test](tests/type_policy.rs)
  for any new public type callers construct.
- Bound work on untrusted input. Parsing must handle malformed data without
  panicking. For performance fixes, test how the work scales with input size.
- Make approximations opt-in and observable in the result.

Contributions are dual-licensed under MIT OR Apache-2.0, matching the project.
