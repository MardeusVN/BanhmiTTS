"""Preserve Q01 evidence in a new WSL directory; never execute model/eval scripts.

Run --plan first. --archive copies and SHA-256-verifies every selected file.
Current source/environment snapshots do not establish historical run provenance.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone

WORKSPACE = Path('/mnt/c/Users/duyng/OneDrive/Documents/Repository/FPT-Graduation-Project')
MIRROR = WORKSPACE / 'BanhmiTTS/docs/evidence/q01_2026-10-04'
ARCHIVE_PARENT = Path('/home/capstone/paper_evidence')
CHECKPOINTS = {
    'baseline': '/home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt',
    'mrf': '/home/capstone/mrf_111_run_500ep/checkpoints/best-epoch=1386-val_loss_mel=18.7681.ckpt',
    'seq': '/home/capstone/seq111_final/checkpoints/best-epoch=1442-val_loss_mel=19.0136.ckpt',
    'piper': '/home/capstone/piper_original/lj-med_1000.ckpt',
}
WAV_DIRS = [
    'harvard_baseline', 'harvard_mrf', 'harvard_seq', 'harvard_piper',
    'eval_baseline_fp32_seeded_500', 'eval_mrf_fp32_seeded_500',
    'eval_mrf_final1500_500', 'eval_seq111_fp32_seeded_500',
    'eval_piper_original_500', 'eval_baseline_fp32_onnx_500',
    'eval_mrf_fp32_onnx_500', 'eval_baseline_ptq_onnx_500',
    'eval_mrf_ptq_onnx_500', 'eval_mrf_ptq_onnx_500_rerun',
    'eval_seq_final_fp32_onnx', 'eval_seq_final_int8_onnx',
]
RELEVANT = re.compile(r'harvard|seq|piper|baseline|mrf|ptq|testset|test_set|test_entries|test_sentences|canonical', re.I)
EXCLUDED = re.compile(r'qat|vocos|(?:^|_)f0(?:_|\.)', re.I)
META_SUFFIXES = {'.py', '.sh', '.json', '.jsonl', '.csv', '.log', '.txt', '.yaml', '.yml', '.html', '.onnx', '.wav'}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def command(args, timeout=60):
    try:
        run = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {'argv': args, 'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr}
    except Exception as exc:
        return {'argv': args, 'error': str(exc)}


def collect():
    selected, missing, excluded = {}, [], []

    def add(path, category, required=False):
        p = Path(path)
        if not p.exists():
            if required:
                missing.append({'source': str(p), 'category': category})
            return
        if p.is_file() and not p.is_symlink():
            selected.setdefault(str(p), {'source': str(p), 'category': category, 'bytes': p.stat().st_size})

    for label, ckpt in CHECKPOINTS.items():
        add(ckpt, 'selected_checkpoint', True)
        if label != 'piper':
            for p in Path(ckpt).parent.parent.rglob('*'):
                if p.is_file() and 'tfevents' in p.name:
                    excluded.append({'source': str(p), 'bytes': p.stat().st_size, 'reason': 'Large training event stream; raw evaluation logs and all hparams are preserved. Not required to close evidence-preservation Q01.'})
                elif p.is_file() and p.suffix in {'.yaml', '.yml', '.json', '.csv', '.log', '.txt'}:
                    add(p, 'training_metadata')
    for p in Path('/tmp').iterdir():
        if p.is_file() and RELEVANT.search(p.name) and not EXCLUDED.search(p.name) and p.suffix in META_SUFFIXES:
            add(p, 'temporary_evidence')
    for p in Path('/tmp/seq_final_onnx').rglob('*'):
        if p.is_file():
            add(p, 'seq_export', True)
    for label in ['fp32', 'int8']:
        add('/tmp/seq_final_onnx/seq_final_' + label + '.onnx', 'seq_export', True)
    for p in Path('/home/capstone/scripts').rglob('*'):
        if p.is_file() and p.suffix in META_SUFFIXES and (RELEVANT.search(str(p)) or p.name in ['eval_onnx_confirm.py', 'eval_onnx_ptq_500.py', 'eval_wer_cheap.py', 'export_fp32_onnx.py', 'export_and_quantize_onnx.py']):
            if not EXCLUDED.search(p.name):
                add(p, 'evaluation_and_export_script_or_log')
    sweep = Path('/home/capstone/quantized_models/ptq_sweep')
    for p in sweep.iterdir():
        if p.is_file() and ((p.name.startswith(('baseline_', 'mrf_')) and not EXCLUDED.search(p.name)) or p.name in ['sweep_results.json', 'confirm_results.json', 'sweep.log', 'confirm.log', 'final_all_shared500.log', 'shared500_eval.log']):
            add(p, 'historical_ptq_sweep')
    for name in WAV_DIRS:
        root = Path('/home/capstone/quantized_models') / name
        if not root.exists():
            missing.append({'source': str(root), 'category': 'evaluation_audio_directory'})
        for p in root.rglob('*'):
            if p.is_file() and p.suffix in {'.wav', '.json', '.csv', '.txt'}:
                add(p, 'evaluation_audio')
    data = Path('/home/capstone/BanhmiTTS/training_output/ljspeech/medium')
    for name in ['dataset.jsonl', 'canonical_split.json', 'config.json', '.spectrogram_lengths_cache.json']:
        add(data / name, 'dataset_metadata_snapshot', True)
    for repo, subdirs in [
        (Path('/home/capstone/BanhmiTTS'), ['banhmi_train', 'configs', 'test_function']),
        (WORKSPACE / 'BanhmiTTS', ['banhmi_train', 'configs']),
        (WORKSPACE / 'piper', ['src/python']),
    ]:
        for subdir in subdirs:
            for p in (repo / subdir).rglob('*'):
                if p.is_file() and p.suffix in {'.py', '.pyx', '.pxd', '.yaml', '.yml', '.toml', '.json', '.sh', '.txt', '.h', '.c', '.cpp'} and not any(x in p.parts for x in ['__pycache__', '.git', 'build']):
                    add(p, 'source_at_archive_time')
        for name in ['requirements.txt', 'requirements_dev.txt', 'pyproject.toml', 'setup.py', 'setup.cfg']:
            add(repo / name, 'source_at_archive_time')
    for name in ['MRF_vs_SEQ_comparison_Q2.md', 'Piper_VITS2_BanhmiTTS_differences.md', 'CHECKLIST_UU_TIEN_PAPER_Q2.md']:
        add(WORKSPACE / 'BanhmiTTS/docs' / name, 'report_snapshot_before_q01_update', True)
    for p in (WORKSPACE / 'BanhmiTTS/docs/figures').glob('*'):
        if p.name in ['baseline_checkpoint_inspection_2026-10-04.json', 'baseline_architecture_evidence.json', 'report_verification_evidence_2026-10-04.json', 'report_manifest_comparison_2026-10-04.json', 'Piper_VITS2_BanhmiTTS_review_2026-10-04.txt']:
            add(p, 'previous_audit')
    add(Path(__file__).resolve(), 'archiver_source', True)
    return sorted(selected.values(), key=lambda x: x['source']), missing, excluded


def copy_verified(item, root):
    source = Path(item['source'])
    before = source.stat()
    relative = Path('raw') / source.relative_to('/')
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with source.open('rb') as src, target.open('xb') as dst:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
            dst.write(block)
            h.update(block)
        dst.flush()
        os.fsync(dst.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('Source changed while copying: ' + str(source))
    expected = h.hexdigest()
    if digest(target) != expected:
        raise RuntimeError('Destination hash mismatch: ' + str(target))
    shutil.copystat(source, target)
    return {**item, 'archived_relative_path': str(relative), 'bytes': before.st_size,
            'source_mtime_utc': datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
            'sha256': expected, 'destination_sha256_verified': True,
            'source_stable_during_copy': True}


def literal_assignments(text):
    out = {}
    try:
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except Exception:
                    continue
                if isinstance(value, (str, int, float, bool)):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            out[target.id] = value
    except SyntaxError:
        pass
    return out


def make_catalog(root, entries):
    by_source = {e['source']: e for e in entries}

    def text(source):
        e = by_source.get(source)
        return (root / e['archived_relative_path']).read_text(errors='replace') if e else ''

    manifests = {}
    for source in ['/tmp/harvard_testset_720.json', '/tmp/eval_true_testset_500_baseline.json', '/tmp/eval_true_testset_500_mrf.json']:
        try:
            rs = json.loads(text(source))
            manifests[source] = [r['text'] for r in rs]
        except Exception:
            pass
    results = []
    for e in entries:
        name = Path(e['source']).name
        if not name.endswith('_results.json') or not e['source'].startswith('/tmp/'):
            continue
        try:
            data = json.loads(text(e['source']))
            if not isinstance(data, list) or not data or not isinstance(data[0], dict) or 'rtf' not in data[0]:
                continue
        except Exception:
            continue
        stem = name.removesuffix('_results.json')
        scripts = ['/home/capstone/scripts/' + stem + '.py', '/tmp/' + stem + '.py']
        logs = ['/home/capstone/scripts/' + stem + '.log', '/tmp/' + stem + '.log']
        checkpoint = None
        runtime = 'unknown'
        note = []
        if stem.startswith('harvard_'):
            model = stem.removeprefix('harvard_')
            checkpoint = CHECKPOINTS[model]
            runtime = 'PyTorch CPU, FP32 inference requested by script'
            scripts = ['/home/capstone/scripts/harvard/run_all.sh', '/home/capstone/scripts/harvard/synth_' + ('piper' if model == 'piper' else 'banhmi') + '.py', '/home/capstone/scripts/harvard/score.py']
            logs = ['/tmp/harvard_run_all.log']
            note.append('Checkpoint association is recorded in the archived runner and synthesis log/script; original run-time hashes were not recorded.')
        elif 'piper_original' in stem:
            runtime = 'PyTorch CPU'
            checkpoint = CHECKPOINTS['piper']
            scripts = ['/tmp/piper_infer_batch.py', '/tmp/score_piper_original.py']
            logs = ['/tmp/piper_infer_batch.log', '/tmp/score_piper_original.log']
        elif 'onnx' in stem:
            runtime = 'ONNX Runtime CPU'
            scripts = ['/home/capstone/scripts/eval_onnx_ptq_500.py']
            note.append('Original argv not recorded in an execution manifest; model path recovered from log when available. No command is invented.')
        else:
            for script in scripts:
                values = literal_assignments(text(script))
                if isinstance(values.get('CKPT'), str):
                    checkpoint = values['CKPT']
                    runtime = 'PyTorch CPU'
                    note.append('Checkpoint read from current archived evaluation script; this is not a historical source hash.')
        model_paths = []
        for log in logs:
            for line in text(log).splitlines():
                if 'Loaded ONNX model:' in line:
                    model_paths.append(line.split('Loaded ONNX model:', 1)[1].split(' (', 1)[0].strip())
        models = []
        for source in sorted(set(model_paths)):
            item = by_source.get(source)
            models.append({'source': source, 'sha256_at_archive': item['sha256'] if item else None,
                           'archived_relative_path': item['archived_relative_path'] if item else None})
        if 'seq_final' in stem:
            note.append('Log label epoch=1442 does not prove the ONNX was exported from that checkpoint. Export/quantization command and calibration provenance remain unresolved (Q05/Q06).')
        if 'mrf' in stem and 'onnx' in stem:
            note.append('Do not assign this historical MRF ONNX to checkpoint 1386; provenance remains unresolved (Q05).')
        if stem == 'eval_mrf_fp32_seeded_500':
            note.append('Archived script names checkpoint 836, not 1386. The separately archived final1500 run names 1386.')
        means = {}
        for key in ['rtf', 'utmosv2', 'wer']:
            values = [float(r[key]) for r in data if isinstance(r.get(key), (float, int)) and math.isfinite(r[key])]
            means[key] = {'mean': statistics.mean(values) if values else None, 'finite_n': len(values)}
        cp_entry = by_source.get(checkpoint)
        wav_name = stem
        if 'piper_original' in stem:
            wav_name = 'eval_piper_original_500'
        wav_source = '/home/capstone/quantized_models/' + wav_name
        wavs = [f for f in entries if f['source'].startswith(wav_source + '/') and f['source'].endswith('.wav')]
        results.append({
            'result_source': e['source'], 'result_archived_path': e['archived_relative_path'],
            'result_sha256': e['sha256'], 'result_mtime_utc_not_run_timestamp': e['source_mtime_utc'],
            'n': len(data), 'unique_idx': len(set(r.get('idx') for r in data)),
            'means_per_sentence': means, 'runtime_evidence': runtime,
            'matching_manifest_text_and_order': [p for p, texts in manifests.items() if texts == [r.get('text') for r in data]],
            'checkpoint_recorded_or_script_reference': checkpoint,
            'checkpoint_sha256_at_archive': cp_entry['sha256'] if cp_entry else None,
            'checkpoint_reference_available_now': Path(checkpoint).is_file() if checkpoint else None,
            'onnx_artifacts': models, 'scripts_archived': [s for s in scripts if s in by_source],
            'logs_archived': [s for s in logs if s in by_source],
            'audio_directory_source': wav_source, 'audio_archived_count': len(wavs),
            'original_launch_command': None,
            'command_evidence_note': 'Use archived runner/script and log. Exact shell invocation is unknown unless explicitly present in those sources.',
            'historical_commit_and_environment': 'Not established by the current snapshot.',
            'notes': note,
        })
    return results


def snapshot_environment(root):
    result = {'observed_at_utc': utc(), 'scope': 'CURRENT environment at archive time, not historical run environment',
              'platform': platform.platform(), 'python_archiver': sys.version,
              'thread_environment_current_only': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']},
              'hardware': {name: command(cmd) for name, cmd in {
                  'cpu': ['lscpu', '--json'], 'memory': ['free', '-b'], 'kernel': ['uname', '-a'],
                  'gpu': ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
              }.items()}, 'python_environments': {}, 'source_repositories': {}}
    for name, python in [('banhmi', '/home/capstone/env/bin/python'), ('piper', '/home/capstone/piper_env/bin/python')]:
        result['python_environments'][name] = command([python, '-c', 'import importlib.metadata as m,json,sys;print(json.dumps({"python":sys.version,"packages":sorted([{"name":d.metadata.get("Name"),"version":d.version} for d in m.distributions()],key=lambda x:(x["name"] or "").lower())}))'])
    for name, repo in [('wsl_banhmi', Path('/home/capstone/BanhmiTTS')), ('windows_banhmi', WORKSPACE / 'BanhmiTTS'), ('windows_piper', WORKSPACE / 'piper')]:
        prefix = ['git', '-c', 'safe.directory=' + str(repo), '-C', str(repo)]
        result['source_repositories'][name] = {
            'path': str(repo), 'head': command(prefix + ['rev-parse', 'HEAD']),
            'tracked_changes': command(prefix + ['status', '--short', '--untracked-files=no']),
            'note': 'Commit and working tree recorded now. The Linux Banhmi directory may have no Git repository. Raw source files were copied separately.'}
    write_json(root / 'ENVIRONMENT_AT_ARCHIVE.json', result)


def inspect_checkpoint_metadata(root, entries):
    records = []
    lookup = {e['source']: e for e in entries}
    code = ('import torch,pathlib,json,sys; '
            'torch.serialization.add_safe_globals([pathlib.PosixPath]); '
            'd=torch.load(sys.argv[1],map_location="cpu",weights_only=True,mmap=True); '
            'print(json.dumps({"epoch":d.get("epoch"),"global_step":d.get("global_step"),"hyper_parameters":d.get("hyper_parameters"),"lightning_version":d.get("pytorch-lightning_version")},default=str))')
    for label, source in CHECKPOINTS.items():
        item = lookup.get(source)
        if item:
            run = command(['/home/capstone/env/bin/python', '-c', code, str(root / item['archived_relative_path'])])
            records.append({'label': label, 'source': source, 'sha256': item['sha256'], 'method': 'weights_only=True, mmap=True; metadata only, no model construction', 'inspection': run})
    write_json(root / 'CHECKPOINT_METADATA.json', records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    if not (args.plan ^ args.archive):
        parser.error('Choose exactly one of --plan or --archive')
    candidates, missing, excluded = collect()
    categories = {}
    for item in candidates:
        c = categories.setdefault(item['category'], {'files': 0, 'bytes': 0})
        c['files'] += 1
        c['bytes'] += item['bytes']
    total_bytes = sum(i['bytes'] for i in candidates)
    plan = {'created_utc': utc(), 'files': len(candidates), 'bytes': total_bytes,
            'categories': categories, 'missing_required_sources': missing,
            'excluded_large_training_events': excluded, 'candidates': candidates}
    MIRROR.mkdir(parents=True, exist_ok=True)
    if args.plan:
        write_json(MIRROR / 'PLAN.json', plan)
        print(json.dumps({k: v for k, v in plan.items() if k not in ['candidates', 'excluded_large_training_events']}, indent=2), flush=True)
        return
    if missing:
        raise RuntimeError('Required source missing; inspect plan before archive: ' + repr(missing))
    if shutil.disk_usage('/home/capstone').free < total_bytes * 1.2 + 1024**3:
        raise RuntimeError('Insufficient free space')
    ARCHIVE_PARENT.mkdir(exist_ok=True)
    root = ARCHIVE_PARENT / ('q01_' + datetime.now(timezone.utc).strftime('%Y-%m-%dT%H%M%SZ'))
    if root.parent.resolve() != ARCHIVE_PARENT.resolve():
        raise RuntimeError('Invalid archive destination')
    root.mkdir(exist_ok=False)
    write_json(root / 'PLAN.json', plan)
    write_json(MIRROR / 'ARCHIVE_LOCATION.json', {'archive_root_wsl': str(root), 'started_utc': utc(), 'status': 'copying'})
    entries, failures, copied_bytes = [], [], 0
    print('ARCHIVE ' + str(root), flush=True)
    with (root / 'COPY_JOURNAL.jsonl').open('x', encoding='utf-8') as journal:
        for i, item in enumerate(candidates, 1):
            try:
                record = copy_verified(item, root)
                entries.append(record)
                copied_bytes += record['bytes']
                journal.write(json.dumps(record, ensure_ascii=False) + '\n')
                journal.flush()
            except Exception as exc:
                failures.append({'source': item['source'], 'error': str(exc)})
            if i % 500 == 0 or item['category'] == 'selected_checkpoint' or i == len(candidates):
                print(f'COPY {i}/{len(candidates)}; verified={len(entries)}; GiB={copied_bytes / 1024**3:.3f}; errors={len(failures)}', flush=True)
    write_json(root / 'FILE_MANIFEST.json', {'archive_root_wsl': str(root), 'created_utc': utc(), 'files': entries, 'failures': failures})
    catalog = make_catalog(root, entries)
    write_json(root / 'RESULT_CATALOG.json', catalog)
    output = io.StringIO(newline='')
    columns = ['result_source', 'result_sha256', 'result_mtime_utc_not_run_timestamp', 'n', 'rtf', 'utmosv2', 'wer', 'runtime_evidence', 'checkpoint_reference', 'audio_archived_count']
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for row in catalog:
        writer.writerow({**{k: row[k] for k in ['result_source', 'result_sha256', 'result_mtime_utc_not_run_timestamp', 'n', 'runtime_evidence', 'audio_archived_count']},
                         **{k: row['means_per_sentence'][k]['mean'] for k in ['rtf', 'utmosv2', 'wer']},
                         'checkpoint_reference': row['checkpoint_recorded_or_script_reference']})
    (root / 'RESULT_SUMMARY.csv').write_text(output.getvalue(), encoding='utf-8')
    print('Recording current environment and checkpoint metadata (no inference).', flush=True)
    snapshot_environment(root)
    inspect_checkpoint_metadata(root, entries)
    wavs = [e for e in entries if e['source'].endswith('.wav')]
    write_json(root / 'AUDIO_MANIFEST.json', {'note': 'Audio is also copied, not only referenced. Hash identifies current saved bytes; it does not prove those bytes were the original scorer input.', 'files': wavs})
    issues = [
        {'id': 'G01', 'next': 'Q05', 'issue': 'Historical MRF ONNX has not been matched to checkpoint 1386. Archiving preserves the actual bytes without assigning a checkpoint.'},
        {'id': 'G02', 'next': 'Q05/Q06', 'issue': 'SEQ export/quantization command and original calibration manifest not recovered. Evaluation log label epoch=1442 is not export provenance.'},
        {'id': 'G03', 'next': 'Q03/Q04', 'issue': 'Current canonical split and hashes do not establish every original training/resume split; baseline/MRF historical 500-sentence sets differ.'},
        {'id': 'G04', 'next': 'Q03/Q04/Q07', 'issue': 'Source/environment snapshot was taken at archive time. Historical commits, package versions, exact argv and thread/load conditions are not established merely by this snapshot.'},
        {'id': 'G05', 'next': 'Q03/Q09', 'issue': 'eval_mrf_fp32_seeded_500.py references checkpoint 836; eval_mrf_final1500_500.py references 1386. Do not merge those results under one epoch label.'},
        {'id': 'G06', 'next': 'Q06/Q08', 'issue': 'Historical calibration/test overlap and scorer selection issues remain; archive completion does not certify experimental validity.'},
        {'id': 'G07', 'next': 'Q01 scope', 'issue': 'Large TensorBoard event files and the full training audio/cache are not copied; their original paths/sizes are listed. Core selected checkpoints, evaluated audio, manifests, logs and source snapshots are copied.'},
        {'id': 'G08', 'next': 'Q01 scope', 'issue': 'Older exploratory result JSON files are retained as supplementary evidence. Some original checkpoints, exact commands or audio are not selected/available; RESULT_CATALOG records missing associations explicitly.'},
        {'id': 'G09', 'next': 'Q08', 'issue': 'Scorer checkpoint hashes at the original scoring time are not established. Current package versions and scoring scripts do not prove historical scoring-weight identity.'},
    ]
    write_json(root / 'PROVENANCE_GAPS.json', issues)
    summary = {'archive_root_wsl': str(root), 'finished_utc': utc(), 'status': 'verified_copy_complete' if not failures else 'incomplete',
               'copied_files': len(entries), 'copied_bytes': copied_bytes, 'checkpoint_files': sum(e['category'] == 'selected_checkpoint' for e in entries),
               'onnx_files': sum(e['source'].endswith('.onnx') for e in entries), 'wav_files': len(wavs), 'result_tables': len(catalog),
               'source_destination_sha256_matches': len(entries), 'failures': failures,
               'not_run': ['training', 'synthesis/inference', 'export', 'quantization', 'audio rescoring', 'benchmark'],
               'scope': 'Selected final checkpoints, Harvard and main Q2 evaluation evidence; supplementary historical result files marked separately by catalog coverage.'}
    write_json(root / 'ARCHIVE_SUMMARY.json', summary)
    (root / 'README.txt').write_text(
        'Q01 evidence archive\n' + json.dumps(summary, indent=2, ensure_ascii=False) + '\n\n'
        'raw/ mirrors original absolute source paths. Originals were not moved or edited.\n'
        'FILE_MANIFEST.json maps source paths to archived files and verified SHA-256 values.\n'
        'RESULT_CATALOG.json/RESULT_SUMMARY.csv map result rows to evidence and explicit provenance gaps.\n'
        'ENVIRONMENT_AT_ARCHIVE.json describes the CURRENT environment, not the historical run.\n'
        'CHECKPOINT_METADATA.json uses weights_only metadata inspection without model execution.\n'
        'PROVENANCE_GAPS.json contains unresolved scientific provenance; Q03-Q09 stay open.\n'
        'The scripts retain original absolute paths; to rerun later, configure paths explicitly. No rerun occurred here.\n'
        'SHA256SUMS covers every archived raw and generated file except SHA256SUMS itself.\n'
        'This archive is on the same WSL disk. It is persistent beyond /tmp cleanup, not an off-device backup.\n', encoding='utf-8')
    # Raw files have already been read back and verified. Hash generated indexes too.
    hashes = {e['archived_relative_path']: e['sha256'] for e in entries}
    for p in sorted(root.iterdir()):
        if p.is_file():
            hashes[p.name] = digest(p)
    (root / 'SHA256SUMS').write_text(''.join(f'{h}  {name}\n' for name, h in sorted(hashes.items())), encoding='utf-8')
    for name in ['ARCHIVE_SUMMARY.json', 'FILE_MANIFEST.json', 'RESULT_CATALOG.json', 'RESULT_SUMMARY.csv', 'PROVENANCE_GAPS.json', 'ENVIRONMENT_AT_ARCHIVE.json', 'CHECKPOINT_METADATA.json', 'SHA256SUMS']:
        shutil.copy2(root / name, MIRROR / name)
    write_json(MIRROR / 'ARCHIVE_LOCATION.json', {**summary, 'archive_sha256sums_sha256': digest(root / 'SHA256SUMS')})
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
