#!/usr/bin/env python3
"""Validate the distributed report shape and its relation to a verified suite.

Standard-library checker for report.schema.json's closed report vocabulary.
This checks evidence declarations, not the honesty or correctness of an oracle.

`--suite boundary` validates a report from the sibling MCP-boundary suite
against that suite's own index and identity files. The report vocabulary is
shared, so the row checks are the same ones; what differs is which dataset the
report must name. A boundary report is therefore still refused by the default
corpus mode, and a corpus report is refused by `--suite boundary`, because
neither names the other's index.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import replay


# Where each suite's index lives, relative to the distribution root, and the
# identity files an execution companion for it must name. The boundary suite
# has its own index and its own case schema; naming the corpus's would claim a
# dataset the run never touched.
SUITE_INDEX = {'corpus': Path('index.json'), 'boundary': Path('boundary/index.json')}
EXECUTION_IDENTITY = {
    'corpus': {'index.json', 'case.schema.json', 'report.schema.json',
               'examples/replay.py', 'examples/validate_report.py'},
    'boundary': {'boundary/index.json', 'boundary/boundary.case.schema.json',
                 'boundary/README.md', 'report.schema.json', 'examples/replay.py'},
}


def load_report(text):
    return replay.load_json(text)


def suite_inventory(root, suite):
    """Reuse the replay's inventory, safe-path, hash and metadata checks.

    No decoder runs in either suite: the corpus gets an empty decoder table,
    and the boundary suite gets a decoder that decides nothing. What is being
    checked is which dataset exists on disk, never what anyone concluded from
    it.
    """
    if suite == 'boundary':
        def undecided(tool, proposal, response):
            raise NotImplementedError('inventory check decides no case')
        return replay.run_boundary(root / 'boundary', undecided, reporter='inventory-check@1')
    return replay.run(root, decoders={}, reporter='inventory-check@1')


def fields(value, required, allowed):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(allowed):
        raise ValueError('missing, unknown or non-object report fields')


def string(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('expected a nonempty string')


def validate(report, root, protocols=None, require_complete=False, suite='corpus'):
    if suite not in SUITE_INDEX:
        raise ValueError('unknown suite')
    # The boundary suite asserts decisions about tool calls, not wire
    # contracts, so there is no protocol to scope it by.
    if suite == 'boundary' and protocols is not None:
        raise ValueError('--protocol selects a wire contract; the boundary suite has none')
    # Reuse inventory, safe-path, hash and metadata checks without any decoder.
    inventory = suite_inventory(root, suite)
    fields(report, ['reporter', 'corpus', 'results'], ['reporter', 'corpus', 'results'])
    string(report['reporter'])
    corpus = report['corpus']
    fields(corpus, ['format_version', 'index_sha256'], ['format_version', 'index_sha256', 'release'])
    if type(corpus['format_version']) is not int or corpus['format_version'] < 1:
        raise ValueError('invalid format version')
    if corpus['format_version'] != inventory['corpus']['format_version'] or corpus['index_sha256'] != inventory['corpus']['index_sha256']:
        # Also what refuses a boundary report in corpus mode and a corpus
        # report under --suite boundary: neither names the other's index.
        raise ValueError('report names a different corpus')
    if 'release' in corpus:
        string(corpus['release'])
    index = replay.load_json(replay.read_bounded(root / SUITE_INDEX[suite]))
    known = {e['path'] for e in index['cases']}
    if suite == 'boundary':
        selected = known
    else:
        available = {e['protocol'] for e in index['cases']}
        if protocols is not None and (not protocols or set(protocols) - available):
            raise ValueError('empty or unknown selected protocol scope')
        selected = {e['path'] for e in index['cases'] if protocols is None or e['protocol'] in protocols}
    rows = report['results']
    if not isinstance(rows, list) or not rows:
        raise ValueError('empty or invalid results')
    seen = {}
    for row in rows:
        fields(row, ['case', 'status'], ['case', 'status', 'fidelity', 'detail', 'preservation'])
        string(row['case']); string(row['status'])
        if row['case'] not in known or row['case'] in seen:
            raise ValueError('unknown or duplicate case')
        status, fidelity = row['status'], row.get('fidelity')
        if status not in ('pass', 'fail', 'unsupported', 'not_run'):
            raise ValueError('invalid result status')
        if 'fidelity' in row and fidelity not in ('unknown', 'exact', 'canonicalized', 'lossy'):
            raise ValueError('invalid fidelity')
        if status == 'pass' and fidelity is None:
            raise ValueError('pass requires fidelity')
        if status != 'pass' or fidelity == 'lossy' or 'detail' in row:
            string(row.get('detail'))
        if fidelity == 'exact' or 'preservation' in row:
            proof = row.get('preservation')
            fields(proof, ['scope', 'equality', 'oracle'], ['scope', 'equality', 'oracle'])
            for value in proof.values():
                string(value)
        if row['case'] not in selected and status != 'not_run':
            raise ValueError('executed case outside declared scope')
        seen[row['case']] = row
    result = replay.completion_summary(report, index, protocols)
    if require_complete and not result['selected_scope_complete']:
        raise ValueError('selected suite is not completely passing')
    return result


def validate_execution(manifest, report_bytes, report, root, protocols=None, adapter=None, dependency_lock=None, suite='corpus'):
    """Verify supplied local evidence bytes; this never imports the adapter."""
    if not isinstance(manifest,dict): raise ValueError('invalid execution manifest: expected object')
    for key in ['configuration','environment','identity_sha256']:
        if not isinstance(manifest.get(key),dict): raise ValueError('invalid execution manifest object: ' + key)
    config = manifest['configuration']
    if (config.get('protocols') is not None and
        (not isinstance(config['protocols'],list) or any(not isinstance(p,str) for p in config['protocols']))):
        raise ValueError('invalid execution protocol selection')
    if type(config.get('require_complete')) is not bool or not isinstance(config.get('features'),str):
        raise ValueError('invalid execution configuration')
    for key in ['python','platform']:
        string(manifest['environment'].get(key))
    if type(manifest.get('manifest_version')) is not int or manifest['manifest_version'] != 1:
        raise ValueError('unsupported execution manifest version')
    if manifest.get('report_sha256') != hashlib.sha256(report_bytes).hexdigest():
        raise ValueError('execution report digest mismatch')
    if manifest.get('implementation') != report['reporter']:
        raise ValueError('execution implementation differs from reporter')
    if manifest.get('configuration', {}).get('protocols') != protocols:
        raise ValueError('execution scope differs; supply matching --protocol options')
    # A companion records which suite was replayed. Verifying it against the
    # suite being validated is what stops a corpus run standing in as evidence
    # for the boundary suite, or the reverse.
    if isinstance(config.get('suite'), str) and config['suite'] != suite:
        raise ValueError('execution names a different suite')
    required = EXECUTION_IDENTITY[suite]
    allowed = required | {'SOURCE.json'}
    identities = manifest.get('identity_sha256')
    if not isinstance(identities, dict) or not required <= identities.keys() or identities.keys() - allowed:
        raise ValueError('missing or unknown execution identity files')
    for name, digest in identities.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError('execution file digest mismatch: ' + name)
    if manifest.get('runner_sha256') != hashlib.sha256((root / 'examples/replay.py').read_bytes()).hexdigest():
        raise ValueError('runner differs from the supplied distribution')
    source = load_report(replay.read_bounded(root / 'SOURCE.json')) if (root / 'SOURCE.json').exists() else None
    if not replay.json_equal(manifest.get('source'), source):
        raise ValueError('source identity differs')
    adapter_digest = manifest.get('adapter_sha256')
    if adapter_digest is not None:
        if adapter is None or hashlib.sha256(adapter.read_bytes()).hexdigest() != adapter_digest:
            raise ValueError('supply the matching --adapter source for this execution')
    elif adapter is not None:
        raise ValueError('execution does not identify this adapter')
    lock_digest = manifest.get('dependency_lock_sha256')
    if lock_digest is not None:
        if dependency_lock is None or hashlib.sha256(dependency_lock.read_bytes()).hexdigest() != lock_digest:
            raise ValueError('supply the matching --dependency-lock file for this execution')
        distributions = manifest.get('environment', {}).get('distributions')
        if not isinstance(distributions, list) or not distributions:
            raise ValueError('dependency evidence needs installed distribution versions')
        for distribution in distributions:
            fields(distribution, ['name', 'version'], ['name', 'version'])
            string(distribution['name']); string(distribution['version'])
    elif dependency_lock is not None:
        raise ValueError('execution does not identify this dependency lock')
    return {'execution_identity_verified': True,
            'limit': 'Matching supplied bytes does not prove honest execution or semantic correctness.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--corpus', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--suite', choices=tuple(SUITE_INDEX), default='corpus',
                        help='the provider corpus, or the sibling MCP-boundary suite')
    parser.add_argument('--protocol', action='append')
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--execution', type=Path, help='verify execution companion against supplied files')
    parser.add_argument('--adapter', type=Path, help='adapter bytes to verify; never executed by this checker')
    parser.add_argument('--dependency-lock', type=Path, help='verify the recorded lock bytes, not the current validator environment')
    args = parser.parse_args()
    if args.suite == 'boundary' and args.protocol:
        parser.error('--protocol selects a wire contract; the boundary suite has none')
    try:
        report_bytes = replay.read_bounded(args.report)
        report = load_report(report_bytes)
        result = validate(report, args.corpus, args.protocol, args.require_complete, args.suite)
        if args.execution:
            result.update(validate_execution(load_report(replay.read_bounded(args.execution)), report_bytes, report, args.corpus, args.protocol, args.adapter, args.dependency_lock, args.suite))
        elif args.adapter or args.dependency_lock:
            raise ValueError('adapter/dependency verification requires --execution')
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('INVALID: ' + str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
