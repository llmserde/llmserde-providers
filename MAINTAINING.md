# Maintaining the provider adapters

[Local tests](CONTRIBUTING.md) · [Provider checklist](PROVIDER_MAINTENANCE.md) · [Compatibility matrix](COMPATIBILITY.md)

## Reviewing a provider change

Check the vendor declaration and a representative payload independently.
Exercise both the native provider type and the conversion to shared types.
For a streaming change, also check how fragments combine and how the stream
ends. Document fields that cannot survive a conversion. Keep network I/O in
[the HTTP client](https://github.com/llmserde/llmserde-client).

The daily [canary](.github/workflows/vendor-canary.yml) reports upstream
declaration changes. For an added variant, check how unknown items are
handled. For a removed or changed field, check whether decoding requires it.
Record the upstream revision and the result in the tracking issue. A change
in a vendor declaration alone cannot tell us whether the live service changed.

## Conformance cases

Author cases in [conformance/](conformance/README.md). Run the offline checks
from the repository root.

```sh
python3 scripts/build-conformance-index.py --check
python3 conformance/examples/replay.py
python3 scripts/test_replay.py
```

The [distribution](https://github.com/llmserde/llmserde-conformance) is
generated. Rebuild it from the reviewed source through the release workflow.
Manual edits to the mirror would disappear on the next export.

## Release

Verify the pinned dependencies in [release/](release/README.md). Keep the
core dev-dependency versionless so Cargo omits it from the published manifest.
Check a clean consumer after publication. See the [family release order](https://github.com/llmserde/llmserde/blob/main/MAINTAINING.md#release).
