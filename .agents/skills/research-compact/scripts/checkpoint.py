#!/usr/bin/env python3
"""Save source fingerprints and a human-readable checkpoint; no LLM or network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('xb') as stream:
        stream.write(data)
    os.replace(temp, path)


def config_for(root):
    config = json.loads((root / 'RESEARCH_PROJECT.json').read_text())
    if not re.fullmatch(r'[a-z0-9-]+', config.get('project_id', '')):
        raise ValueError('Invalid project ID')
    state = (root / config['state_dir']).resolve()
    if not state.is_relative_to(root.parent) or state.is_relative_to(root):
        raise ValueError('State directory must be inside the project parent, outside the project')
    return config, state


def fingerprints(root, config):
    paths = set()
    for pattern in config['checkpoint_globs']:
        if Path(pattern).is_absolute() or '..' in Path(pattern).parts:
            raise ValueError('Checkpoint globs must stay within the project')
        for path in root.glob(pattern):
            if path.is_file():
                paths.add(path.relative_to(root).as_posix())
    ledger = root / 'work/claim-ledger.json'
    if ledger.exists():
        for claim in json.loads(ledger.read_text()).get('claims', []):
            for source in claim.get('sources', []):
                path = source.get('path', '')
                if path and not path.startswith(('https://', 'http://')):
                    paths.add(path)
    records = {}
    for rel in sorted(paths):
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Tracked path escapes the project: ' + rel)
        records[rel] = digest(path) if path.is_file() else None
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['save', 'verify'])
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    config, state = config_for(root)
    current, manifest = state / 'CURRENT.md', state / 'FILES.json'
    tracked = fingerprints(root, config)
    if args.action == 'save':
        if not args.summary:
            raise ValueError('save requires --summary')
        summary_path = (root / args.summary).resolve()
        if not summary_path.is_relative_to(root):
            raise ValueError('Summary path must stay within the project')
        summary = summary_path.read_bytes()
        identity = 'Project: ' + config['project_id']
        if identity not in summary.decode('utf-8').splitlines():
            raise ValueError('Summary must contain the exact identity line: ' + identity)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        if current.exists() or manifest.exists():
            history = state / 'history' / stamp
            for path in (current, manifest):
                if path.exists():
                    atomic(history / path.name, path.read_bytes())
        record = {'schema_version': 1, 'project_id': config['project_id'],
                  'saved_at': stamp, 'summary_sha256': hashlib.sha256(summary).hexdigest(),
                  'files': tracked}
        atomic(current, summary)
        atomic(manifest, (json.dumps(record, indent=2, ensure_ascii=False) + '\n').encode())
        missing = [p for p, h in tracked.items() if h is None]
        print(f'SAVED {config["project_id"]}: {len(tracked)} tracked files, {len(missing)} unavailable sources.')
        print('Checkpoint continuity does not establish scientific correctness.')
        return 0
    previous = json.loads(manifest.read_text())
    if previous['project_id'] != config['project_id']:
        raise ValueError('Checkpoint belongs to another project')
    changes = []
    if not current.is_file() or digest(current) != previous['summary_sha256']:
        changes.append('SUMMARY_CHANGED_OR_MISSING')
    old = previous['files']
    for rel in sorted(set(old) | set(tracked)):
        if rel not in tracked:
            changes.append('REMOVED ' + rel)
        elif rel not in old:
            changes.append('ADDED ' + rel)
        elif tracked[rel] is None:
            changes.append('MISSING ' + rel)
        elif tracked[rel] != old[rel]:
            changes.append('CHANGED ' + rel)
    print('\n'.join(changes) if changes else 'UNCHANGED: recorded files match the checkpoint.')
    print('Read original evidence for factual claims. Hashes do not verify source truth.')
    return 1 if changes else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('CHECKPOINT_INPUT_ERROR: ' + str(error), file=sys.stderr)
        sys.exit(2)
