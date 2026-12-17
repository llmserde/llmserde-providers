#!/usr/bin/env python3
"""Produce a reproducible distribution from the canonical corpus; never publish."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
from render_distribution import readme

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9][A-Za-z0-9.+-]*', args.version):
        parser.error('version must be a safe package version')
    # Both suites under `conformance/` ship in this archive, so a stale index
    # for either one is a stale distribution.
    for suite in ('corpus', 'boundary'):
        subprocess.run(['python3', str(ROOT / 'scripts/build-conformance-index.py'),
                        '--suite', suite, '--check'], check=True)
    prefix = 'llmserde-conformance-' + args.version
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / (prefix + '.tar.gz')
    # Only committed corpus files: a Python run must not package __pycache__.
    files = subprocess.check_output(['git', 'ls-files', '-z', 'conformance'], cwd=ROOT).decode().split('\0')
    entries = [(ROOT / name, name.removeprefix('conformance/')) for name in files if name]
    entries += [(ROOT / name, name) for name in ('LICENSE-MIT', 'LICENSE-APACHE')]
    source = {
        'repository': 'https://github.com/llmserde/llmserde-providers',
        'source_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        'source_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain', '--', '.', ':(exclude)dist'], cwd=ROOT)),
        'package_version': args.version,
        'corpus_format_version': json.loads((ROOT / 'conformance/index.json').read_text())['format_version'],
        'index_sha256': hashlib.sha256((ROOT / 'conformance/index.json').read_bytes()).hexdigest(),
    }
    with archive.open('wb') as output, gzip.GzipFile(filename='', mode='wb', fileobj=output, mtime=0) as compressed, tarfile.open(fileobj=compressed, mode='w|') as tar:
        metadata = json.dumps(source, indent=2, sort_keys=True).encode() + b'\n'
        info = tarfile.TarInfo(prefix + '/SOURCE.json')
        info.size, info.mode, info.mtime = len(metadata), 0o644, 0
        tar.addfile(info, io.BytesIO(metadata))
        for path, relative in sorted(entries, key=lambda pair: pair[1]):
            data = readme(path.read_text(), source).encode() if relative == "README.md" else path.read_bytes()
            info = tarfile.TarInfo(prefix + '/' + relative)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix + '.sha256').write_text(digest + '  ' + archive.name + '\n')
    print(digest + '  ' + str(archive))


if __name__ == '__main__':
    main()
