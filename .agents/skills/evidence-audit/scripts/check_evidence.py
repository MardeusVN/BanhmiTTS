#!/usr/bin/env python3
"""Check claim traceability. Does not establish truth, citation support, or coverage."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

STATUSES = {'SUPPORTED', 'PARTIAL', 'UNSUPPORTED', 'CONTRADICTED', 'NOT_CHECKED', 'STALE'}
KINDS = {'result', 'method', 'literature', 'inference'}
SOURCE_KINDS = {'result', 'protocol', 'literature', 'author-note'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def local_file(root, rel):
    path = (root / rel).resolve()
    if Path(rel).is_absolute() or not path.is_relative_to(root):
        raise ValueError('Source or manuscript path escapes the project: ' + rel)
    return path


def audit(root):
    config = json.loads((root / 'RESEARCH_PROJECT.json').read_text())
    ledger = json.loads((root / 'work/claim-ledger.json').read_text())
    findings = []
    def issue(cid, text):
        findings.append(f'{cid}: {text}')
    if ledger.get('schema_version') != 1 or ledger.get('project_id') != config.get('project_id'):
        issue('LEDGER', 'SCHEMA_OR_PROJECT_MISMATCH')
    claims = ledger.get('claims')
    if not isinstance(claims, list):
        raise ValueError('claims must be an array')
    if not claims:
        issue('LEDGER', 'NO_CLAIMS_REVIEWED. An empty ledger cannot establish manuscript coverage.')
    ids = set()
    for item in claims:
        if not isinstance(item, dict):
            raise ValueError('Each claim must be an object')
        cid = item.get('id', '<missing-id>')
        if not isinstance(cid, str) or cid in ids or not cid.strip() or cid == '<missing-id>':
            issue(str(cid), 'MISSING_OR_DUPLICATE_ID')
        ids.add(str(cid))
        if not isinstance(item.get('statement'), str) or not item['statement'].strip():
            issue(cid, 'MISSING_STATEMENT')
        if item.get('kind') not in KINDS:
            issue(cid, 'INVALID_CLAIM_KIND')
        status = item.get('status')
        if status not in STATUSES:
            issue(cid, 'INVALID_STATUS')
        elif status != 'SUPPORTED':
            issue(cid, 'UNRESOLVED_STATUS ' + status)
        locations = item.get('manuscript_locations', [])
        if not isinstance(locations, list):
            raise ValueError('manuscript_locations must be an array')
        if not locations:
            issue(cid, 'NO_MANUSCRIPT_LOCATION')
        for location in locations:
            if not location.get('locator'):
                issue(cid, 'MISSING_MANUSCRIPT_LOCATOR')
            if not local_file(root, location.get('path', '')).is_file():
                issue(cid, 'MISSING_MANUSCRIPT_FILE')
        sources = item.get('sources', [])
        if not isinstance(sources, list):
            raise ValueError('sources must be an array')
        if not sources:
            issue(cid, 'NO_EVIDENCE_SOURCE')
        kinds = set()
        for source in sources:
            rel = source.get('path', '')
            kinds.add(source.get('kind'))
            if source.get('kind') not in SOURCE_KINDS:
                issue(cid, 'INVALID_SOURCE_KIND')
            if not rel or not source.get('locator'):
                issue(cid, 'MISSING_SOURCE_PATH_OR_LOCATOR')
            if rel.startswith(('https://', 'http://')):
                if not source.get('accessed_at'):
                    issue(cid, 'MISSING_ACCESS_DATE')
                continue  # Identity, passage support, and continuity require source review.
            path = local_file(root, rel)
            if not path.is_file():
                issue(cid, 'MISSING_SOURCE ' + rel)
                continue
            expected = source.get('sha256')
            if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
                issue(cid, 'MISSING_OR_INVALID_HASH ' + rel)
            elif sha(path) != expected:
                issue(cid, 'STALE_SOURCE ' + rel)
        if status == 'SUPPORTED':
            required = {'result': {'result', 'protocol'}, 'method': {'protocol'}, 'literature': {'literature'}}
            if item.get('kind') in required and not required[item['kind']].issubset(kinds):
                issue(cid, 'INSUFFICIENT_EVIDENCE_KINDS')
            if item.get('kind') == 'inference' and not (kinds - {'author-note'}):
                issue(cid, 'INFERENCE_HAS_NO_PRIMARY_PREMISES')
            review = item.get('verification') or {}
            if review.get('by') not in {'ai', 'human'} or not review.get('checked_at') or not review.get('rationale'):
                issue(cid, 'INCOMPLETE_RECORDED_REVIEW')
        if not isinstance(item.get('limitations'), str):
            issue(cid, 'MISSING_LIMITATIONS_FIELD')
    return len(claims), findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    count, findings = audit(args.project_root.resolve())
    print(f'Ledger claims: {count}. Traceability findings: {len(findings)}.')
    for finding in findings:
        print(finding)
    if not findings:
        print('TRACEABILITY_CHECKS_PASSED. Review scientific support and manuscript coverage separately.')
    print('This checker does not detect every hallucination or certify scientific validity.')
    return 1 if findings else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print('LEDGER_INPUT_ERROR: ' + str(error), file=sys.stderr)
        sys.exit(2)
