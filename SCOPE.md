# What belongs in this crate

`llmserde-providers` translates requests, responses and stream events between
provider wire formats and Rust types. A proprietary agent runtime also uses
the crate. The adapters, tests and conformance cases work independently of
that runtime.

## The rule

A new public type or field should represent something a provider sends, a
parameter a caller needs to construct a request, or a common representation
that several provider adapters can share. Include the relevant provider
contract or a reproducible example in the pull request.

| Example | Where it belongs |
| --- | --- |
| Reasoning text exposed by several providers | The shared `Message::reasoning_content` field, with each adapter handling its own wire spelling |
| A field a particular provider adds to a response | The native type or its `extra` map when available. Specify which conversions preserve it. |
| An application's trace ID, retry strategy or tool approval state | The application, alongside the request or response |

## Direction of dependency

Applications can depend on the adapters. [The cargo-deny rules](deny.toml)
ban dependencies on the proprietary runtime and related packages. Reviewers
also check that public types make sense to an independent client.

## For contributors

If a type seems to require private application context, please
[report it](https://github.com/llmserde/llmserde-providers/issues).
See [contributing](CONTRIBUTING.md) to run the tests, [provider maintenance](PROVIDER_MAINTENANCE.md)
to review vendor changes and [compatibility](COMPATIBILITY.md) for adapter coverage.
