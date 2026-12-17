#!/usr/bin/env python3
"""Build isolated consumers, avoiding provider dev-dependency feature unification.

Pass extracted crate directories to verify distributed artifacts. Local patches
resolve unpublished schema dependencies; this is not a registry-install claim.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--providers', type=Path, required=True)
    parser.add_argument('--schema', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--toolchain', default='stable')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    profiles = ['default', 'none', 'openai', 'anthropic', 'google', 'mistral',
                'ollama', 'openai-responses', 'schema', 'all-providers']
    report = {'toolchain': args.toolchain, 'providers': str(args.providers.resolve()),
              'schema': str(args.schema.resolve()), 'warnings_denied': True, 'results': []}
    # Aggregate crate tests can unify provider features through dev-dependencies
    # and hide warnings that occur only in a real single-provider consumer.
    env = dict(os.environ)
    if env.get('CARGO_ENCODED_RUSTFLAGS'):
        env['CARGO_ENCODED_RUSTFLAGS'] += '\x1f-Dwarnings'
    else:
        env['RUSTFLAGS'] = (env.get('RUSTFLAGS', '') + ' -Dwarnings').strip()
    for profile in profiles:
        root = out / profile
        (root / 'src').mkdir(parents=True)
        features = [] if profile in ('default', 'none') else [profile]
        (root / 'Cargo.toml').write_text(
            '[package]\nname="feature-consumer"\nversion="0.0.0"\nedition="2021"\n'
            '[workspace]\n[dependencies.llmserde-providers]\n'
            f'path={json.dumps(str(args.providers.resolve()))}\n'
            f'default-features={str(profile == "default").lower()}\n'
            f'features={json.dumps(features)}\n[patch.crates-io.llmserde-jsonschema]\n'
            f'path={json.dumps(str(args.schema.resolve()))}\n')
        vllm_check = (
            'use llmserde_providers::{IntoProviderRequest, ProviderMeta}; '
            'use llmserde_providers::providers::vllm::Vllm; '
            'let request = llmserde_providers::types::ChatRequest::default(); '
            'let _native = Vllm::into_provider_request(&request).unwrap(); '
            'assert_eq!(Vllm::chat_completions_path(), "/chat/completions"); '
            if profile in ('default', 'openai', 'all-providers') else '')
        (root / 'src/main.rs').write_text(
            'fn main() { let accumulator = llmserde_providers::stream::StreamAccumulator::new(); '
            'let _response = accumulator.finish(); ' + vllm_check + '}\n')
        command = ['cargo', '+' + args.toolchain, 'run', '--manifest-path', str(root / 'Cargo.toml'),
                   '--target-dir', str(out / 'target')]
        if args.offline:
            command.append('--offline')
        with (root / 'build.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        entry = {'profile': profile, 'command': command, 'exit_code': result.returncode}
        report['results'].append(entry)
        (out / 'evidence.json').write_text(json.dumps(report, indent=2) + '\n')
        if result.returncode:
            raise SystemExit(f'{profile} failed: {root / "build.log"}')
        metadata = json.loads(subprocess.check_output(
            ['cargo', '+' + args.toolchain, 'metadata', '--format-version', '1', '--locked',
             '--offline', '--manifest-path', str(root / 'Cargo.toml')], stderr=subprocess.PIPE))
        package = next(p for p in metadata['packages'] if p['name'] == 'llmserde-providers')
        node = next(n for n in metadata['resolve']['nodes'] if n['id'] == package['id'])
        active = set(node['features'])
        provider_features = {'openai', 'anthropic', 'google', 'mistral', 'ollama', 'openai-responses'}
        expected = provider_features if profile == 'all-providers' else (
            {'openai'} if profile == 'default' else set(features) & provider_features)
        entry['resolved_features'] = sorted(active)
        names = {p['name'] for p in metadata['packages']}
        forbidden = names & {'reqwest', 'hyper', 'tokio', 'rustls', 'native-tls', 'openssl'}
        entry['http_tls_dependencies'] = sorted(forbidden)
        if forbidden:
            raise SystemExit(f'{profile}: provider conversion acquired transport dependencies {forbidden}')
        if active & provider_features != expected:
            raise SystemExit(f'{profile}: unexpected provider features {active}')
        (out / 'evidence.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'{profile}: PASS', flush=True)


if __name__ == '__main__':
    main()
