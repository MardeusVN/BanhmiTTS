"""Read-only verification of archived bytes, run coverage and WAV headers.

Writes a verification receipt beside this script, not into the sealed archive.
Does not run inference, scorers, export, quantization, or training.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import wave
from datetime import datetime, timezone

mirror = Path(__file__).resolve().parent
location = json.loads((mirror / 'ARCHIVE_LOCATION.json').read_text())
root = Path(location['archive_root_wsl'])
assert root.parent.resolve() == Path('/home/capstone/paper_evidence').resolve()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


print('Checking SHA256SUMS against every archived file.', flush=True)
checked = subprocess.run(['sha256sum', '--check', '--quiet', 'SHA256SUMS'], cwd=root, capture_output=True, text=True)
manifest = json.loads((root / 'FILE_MANIFEST.json').read_text())
catalog = json.loads((root / 'RESULT_CATALOG.json').read_text())
lookup = {e['source']: e for e in manifest['files']}
primary = [r for r in catalog if r['audio_archived_count'] > 0]
coverage = []
for result in primary:
    rs = json.loads((root / result['result_archived_path']).read_text())
    errors, checked_wavs = [], 0
    for row in rs:
        source = result['audio_directory_source'] + f"/sample_{row['idx']:04d}.wav"
        item = lookup.get(source)
        if not item:
            errors.append({'idx': row['idx'], 'error': 'WAV not archived', 'source': source})
            continue
        try:
            with wave.open(str(root / item['archived_relative_path']), 'rb') as wav:
                sr, frames = wav.getframerate(), wav.getnframes()
                if sr != 22050 or wav.getnchannels() != 1:
                    errors.append({'idx': row['idx'], 'error': 'Unexpected sample rate or channels'})
                if abs(frames / sr - row['audio_duration_s']) > 1 / sr:
                    errors.append({'idx': row['idx'], 'error': 'Duration differs from saved result'})
            checked_wavs += 1
        except Exception as exc:
            errors.append({'idx': row['idx'], 'error': str(exc)})
    coverage.append({'result': Path(result['result_source']).name, 'n': len(rs),
                     'wav_checked': checked_wavs, 'wav_errors': errors,
                     'scripts_present': bool(result['scripts_archived']),
                     'logs_present': bool(result['logs_archived']),
                     'manifest_text_order_matches': result['matching_manifest_text_and_order'],
                     'checkpoint_archived': bool(result['checkpoint_sha256_at_archive']),
                     'onnx_artifacts_archived': all(a['sha256_at_archive'] for a in result['onnx_artifacts']) if result['onnx_artifacts'] else None,
                     'source_limitations': result['notes']})

metadata = json.loads((root / 'CHECKPOINT_METADATA.json').read_text())
checkpoint_inspections_ok = len(metadata) == 4 and all(r['inspection'].get('returncode') == 0 for r in metadata)
mirror_files = ['ARCHIVE_SUMMARY.json', 'FILE_MANIFEST.json', 'RESULT_CATALOG.json', 'RESULT_SUMMARY.csv',
                'PROVENANCE_GAPS.json', 'ENVIRONMENT_AT_ARCHIVE.json', 'CHECKPOINT_METADATA.json', 'SHA256SUMS']
mirror_matches = {name: sha(root / name) == sha(mirror / name) for name in mirror_files}
verification = {
    'verified_utc': datetime.now(timezone.utc).isoformat(), 'archive_root_wsl': str(root),
    'sha256sums_sha256': sha(root / 'SHA256SUMS'),
    'anchor_matches_location': sha(root / 'SHA256SUMS') == location['archive_sha256sums_sha256'],
    'checksum_entries': len((root / 'SHA256SUMS').read_text().splitlines()),
    'sha256sum_exit_code': checked.returncode, 'sha256sum_stdout': checked.stdout, 'sha256sum_stderr': checked.stderr,
    'raw_files': len(manifest['files']), 'copy_failures': manifest['failures'],
    'primary_evaluation_sets': len(primary), 'primary_evaluation_rows': sum(r['n'] for r in coverage),
    'primary_waveform_checks': sum(r['wav_checked'] for r in coverage),
    'primary_coverage': coverage, 'checkpoint_metadata_inspections_ok': checkpoint_inspections_ok,
    'metadata_mirror_hash_matches': mirror_matches,
    'remaining_provenance_note': 'Byte preservation is verified. Historical run/export/calibration provenance remains limited as catalogued; checkpoint 836 is no longer present at the referenced path.',
}
verification['pass'] = (
    checked.returncode == 0 and not manifest['failures'] and len(primary) == 16
    and checkpoint_inspections_ok and verification['anchor_matches_location'] and all(mirror_matches.values())
    and all(not r['wav_errors'] and r['wav_checked'] == r['n'] and r['scripts_present'] and r['logs_present'] for r in coverage)
)
(mirror / 'FINAL_VERIFICATION.json').write_text(json.dumps(verification, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({k: v for k, v in verification.items() if k != 'primary_coverage'}, indent=2), flush=True)
if not verification['pass']:
    raise SystemExit(2)
