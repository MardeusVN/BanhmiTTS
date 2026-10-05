"""Freeze Q04 evidence/manifests from Q01; no model execution or split reconstruction.

Run under WSL using /home/capstone/env/bin/python. Only JiWER text scoring is
imported; no synthesis, ASR, UTMOS, checkpoint load, export or calibration runs.
Writes solely beside this script. Q01 and all original artifacts remain unchanged.
"""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import jiwer

OUT = Path(__file__).resolve().parent
Q01 = OUT.parent / 'q01_2026-10-04'
ROOT = Path(json.loads((Q01 / 'ARCHIVE_LOCATION.json').read_text())['archive_root_wsl'])
INDEX = {x['source']: x for x in json.loads((ROOT / 'FILE_MANIFEST.json').read_text())['files']}
SOURCES = {}
GENERATED = {}
SITE = Path('/home/capstone/env/lib/python3.10/site-packages')
TRANSFORM = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(),
                          jiwer.RemoveMultipleSpaces(), jiwer.Strip(),
                          jiwer.ReduceToListOfListOfWords()])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_bytes(name, data):
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    GENERATED[name] = {'sha256': digest(data), 'bytes': len(data)}


def write_json(name, data):
    write_bytes(name, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def write_jsonl(name, rows):
    write_bytes(name, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows).encode())
    GENERATED[name]['n'] = len(rows)


def read(source, copy_to=None):
    entry = INDEX[source]
    data = (ROOT / entry['archived_relative_path']).read_bytes()
    assert digest(data) == entry['sha256'], source
    SOURCES[source] = {k: entry[k] for k in ['source', 'archived_relative_path', 'sha256', 'bytes', 'source_mtime_utc']}
    if copy_to:
        write_bytes(copy_to, data)
    return data.decode('utf-8')


def norm(text):
    return ' '.join(TRANSFORM(text)[0])


def groups(rows, signature):
    result = {}
    for r in rows:
        result.setdefault(signature(r), []).append(r['id'])
    return [ids for ids in result.values() if len(ids) > 1]


def frozen(row, identifier, index):
    pids = row['phoneme_ids']
    assert pids and all(isinstance(x, int) and 0 <= x < 256 for x in pids)
    normalized = norm(row['text'])
    assert normalized, identifier
    return {'id': identifier, 'order': index, 'text': row['text'],
            'normalized_reference': normalized,
            'text_sha256': digest(row['text'].encode()),
            'phoneme_ids': pids,
            'phoneme_ids_sha256': digest(json.dumps(pids, separators=(',', ':')).encode()),
            **{k: row[k] for k in ['audio_path', 'audio_norm_path'] if k in row}}


def length_stats(rows):
    counts = [len(x['phoneme_ids']) for x in rows]
    return {'n': len(rows), 'min': min(counts), 'mean': sum(counts)/len(counts), 'max': max(counts)}


data_root = '/home/capstone/BanhmiTTS/training_output/ljspeech/medium/'
dataset = [json.loads(x) for x in read(data_root + 'dataset.jsonl').splitlines() if x.strip()]
split = json.loads(read(data_root + 'canonical_split.json', 'manifests/canonical_split.current.json'))
by_path = {r['audio_norm_path']: r for r in dataset}
assert len(by_path) == len(dataset) == 13100
partitions = {name: [frozen(by_path[path], Path(by_path[path]['audio_path']).stem, i)
                     for i, path in enumerate(split[name])] for name in ['train', 'val', 'test']}
assert all(len({r['id'] for r in rows}) == len(rows) for rows in partitions.values())
cross = {}
for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    cross[a + '/' + b] = {
        'audio_path': len(set(split[a]) & set(split[b])),
        'normalized_text': len({r['normalized_reference'] for r in partitions[a]} & {r['normalized_reference'] for r in partitions[b]}),
        'phoneme_ids': len({r['phoneme_ids_sha256'] for r in partitions[a]} & {r['phoneme_ids_sha256'] for r in partitions[b]}),
        'normalized_text_matches': [{'text': text,
             a: [r['id'] for r in partitions[a] if r['normalized_reference'] == text],
             b: [r['id'] for r in partitions[b] if r['normalized_reference'] == text]}
             for text in sorted({r['normalized_reference'] for r in partitions[a]} & {r['normalized_reference'] for r in partitions[b]})]}
write_jsonl('manifests/canonical_validation100.candidate.jsonl', partitions['val'])
write_jsonl('manifests/canonical_test500.current.jsonl', partitions['test'])

harvard_raw = json.loads(read('/tmp/harvard_testset_720.json', 'manifests/harvard720.original.json'))
harvard = [frozen(r, f"harvard-{r['idx']:04d}", i) for i, r in enumerate(harvard_raw)]
assert len(harvard) == 720 and [r['idx'] for r in harvard_raw] == list(range(720))
write_jsonl('manifests/harvard720.frozen.jsonl', harvard)
historical = {}
for name in ['baseline', 'mrf']:
    rows = json.loads(read('/tmp/eval_true_testset_500_' + name + '.json', 'manifests/lj500_' + name + '.original.json'))
    historical[name] = [frozen(r, Path(r['audio_path']).stem, i) for i, r in enumerate(rows)]
    write_jsonl('manifests/lj500_' + name + '.frozen.jsonl', historical[name])

# This future PTQ-selection subset does not retroactively change training validation.
validation_protected = partitions['train'] + partitions['test'] + historical['baseline'] + historical['mrf'] + harvard
vp_ids = {r['id'] for r in validation_protected}
vp_text = {r['normalized_reference'] for r in validation_protected}
vp_ph = {r['phoneme_ids_sha256'] for r in validation_protected}
validation, validation_excluded = [], []
for row in partitions['val']:
    reasons = []
    if row['id'] in vp_ids:
        reasons.append('ID in current train/evaluation manifests')
    if row['normalized_reference'] in vp_text:
        reasons.append('normalized text in current train/evaluation manifests')
    if row['phoneme_ids_sha256'] in vp_ph:
        reasons.append('phoneme IDs in current train/evaluation manifests')
    if reasons:
        validation_excluded.append({'id': row['id'], 'text': row['text'], 'reasons': reasons})
    else:
        validation.append({**row, 'canonical_validation_order': row['order'], 'order': len(validation)})
write_jsonl('manifests/ptq_selection.candidate.jsonl', validation)

# Future candidate only. No claim these are the historical train IDs of any checkpoint.
# Exclude all currently identified evaluation/validation IDs and duplicate content.
protected = partitions['val'] + partitions['test'] + historical['baseline'] + historical['mrf'] + harvard
protected_ids = {r['id'] for r in protected}
protected_text = {r['normalized_reference'] for r in protected}
protected_ph = {r['phoneme_ids_sha256'] for r in protected}
eligible = [r for r in partitions['train'] if r['id'] not in protected_ids
            and r['normalized_reference'] not in protected_text and r['phoneme_ids_sha256'] not in protected_ph]
eligible = sorted(eligible, key=lambda r: r['id'])
calibration = random.Random(42).sample(eligible, 60)
calibration = [{**r, 'order': i} for i, r in enumerate(calibration)]
write_jsonl('manifests/calibration60.candidate.jsonl', calibration)

catalog = json.loads((Q01 / 'RESULT_CATALOG.json').read_text())
result_audit = []
for entry in catalog:
    rows = json.loads(read(entry['result_source']))
    matches = [name for name, manifest in [('lj500_baseline', historical['baseline']), ('lj500_mrf', historical['mrf']), ('harvard720', harvard)]
               if [(r['idx'], r['text']) for r in rows] == [(r['order'], r['text']) for r in manifest]]
    errors, words, disagreements = 0, 0, []
    for r in rows:
        if 'asr_text' not in r:
            continue
        scored = jiwer.process_words(r['text'], r['asr_text'], reference_transform=TRANSFORM, hypothesis_transform=TRANSFORM)
        errors += scored.substitutions + scored.deletions + scored.insertions
        words += scored.hits + scored.substitutions + scored.deletions
        if abs(scored.wer - r['wer']) > 1e-12:
            disagreements.append(r['idx'])
    result_audit.append({'source': entry['result_source'], 'sha256': entry['result_sha256'], 'n': len(rows),
                         'ordered_idx_text_matches': matches, 'runtime': entry['runtime_evidence'],
                         'checkpoint_reference': entry['checkpoint_recorded_or_script_reference'],
                         'means_per_sentence_saved': entry['means_per_sentence'],
                         'wer_recalculation': {'source': 'Stored reference and ASR transcript; no ASR rerun.',
                                              'mismatch_ids': disagreements, 'total_word_errors': errors,
                                              'total_reference_words': words, 'corpus_wer': errors / words if words else None}})

script_sources = ['/home/capstone/scripts/harvard/' + x for x in ['build_harvard_testset.py', 'score.py', 'synth_banhmi.py', 'synth_piper.py', 'run_all.sh']]
script_sources += ['/home/capstone/scripts/' + x for x in ['eval_onnx_ptq_500.py', 'eval_wer_cheap.py', 'ptq_quantize.py', 'run_ptq_sweep.py']]
script_sources += ['/home/capstone/BanhmiTTS/banhmi_train/audio_utils.py', data_root + 'config.json']
for source in script_sources:
    read(source, 'archived_source/' + source.lstrip('/'))

# Snapshot scorer source and package identity as observed now, not as a historical assertion.
current_sources = []
for package in ['utmosv2', 'whisper', 'jiwer']:
    for source in sorted((SITE / package).rglob('*.py')):
        data = source.read_bytes()
        relative = 'current_scorer_source/' + source.relative_to(SITE).as_posix()
        write_bytes(relative, data)
        current_sources.append({'source': str(source), 'snapshot': relative, 'sha256': digest(data)})
versions = {}
for package in SITE.glob('*.dist-info'):
    if any(package.name.lower().startswith(k) for k in ['utmos', 'openai_whisper', 'jiwer', 'numpy-', 'torch-', 'torchaudio-', 'librosa-', 'soundfile-', 'onnxruntime-', 'timm-', 'transformers-']):
        meta = (package / 'METADATA').read_text()
        name = next(x[6:] for x in meta.splitlines() if x.startswith('Name: '))
        version = next(x[9:] for x in meta.splitlines() if x.startswith('Version: '))
        versions[name] = version
        write_bytes('current_scorer_source/metadata/' + package.name + '/METADATA', meta.encode())
weights = []
for path in [Path('/home/dev/.cache/whisper/small.pt'), Path('/home/dev/.cache/utmosv2/models/fusion_stage3/fold0_s42_best_model.pth')]:
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    weights.append({'source': str(path), 'bytes': before.st_size, 'sha256': h.hexdigest(),
                    'mtime_utc': datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
                    'scope': 'Observed current file only; not a historical scoring-time hash. Weights not copied or loaded.'})
write_json('CURRENT_SCORER_IDENTITY.json', {'observed_utc': datetime.now(timezone.utc).isoformat(),
           'python': sys.version, 'packages': versions, 'weights': weights, 'source_files': current_sources,
           'ffmpeg_version': subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, check=True).stdout,
           'limitation': 'No scorer execution/repeatability/ABI smoke test. Historical environments not established.'})

audit = {'created_utc': datetime.now(timezone.utc).isoformat(), 'method': __doc__,
         'canonical_counts': {k: len(v) for k,v in partitions.items()}, 'canonical_cross_partition_overlap': cross,
         'canonical_duplicate_groups': {k: {'normalized_text': groups(v, lambda r: r['normalized_reference']),
                                           'phoneme_ids': groups(v, lambda r: r['phoneme_ids_sha256'])} for k,v in partitions.items()},
         'harvard': {'n': 720, 'duplicates_normalized': groups(harvard, lambda r:r['normalized_reference']),
                     'duplicates_phoneme_ids': groups(harvard, lambda r:r['phoneme_ids_sha256']),
                     'normalized_text_overlap_ljspeech': len({norm(r['text']) for r in dataset} & {r['normalized_reference'] for r in harvard}),
                     'phoneme_id_overlap_ljspeech': len({tuple(r['phoneme_ids']) for r in dataset} & {tuple(r['phoneme_ids']) for r in harvard}),
                     'historical_selection_use': 'unknown; user requested reporting both datasets but did not confirm selection history'},
         'historical_500': {'baseline_mrf_id_intersection': len({r['id'] for r in historical['baseline']} & {r['id'] for r in historical['mrf']}),
                            'provenance': 'Reconstructed historical manifests, not proven training-time held-out splits.'},
         'calibration_candidate': {'eligible_count': len(eligible), 'n': 60, 'sampling': 'random.Random(42).sample(sorted eligible rows by utterance ID, 60)',
                                  'excluded': 'Current canonical val/test, both historical 500 manifests, Harvard; by ID, normalized text or phoneme-ID sequence.',
                                  'length_stats': length_stats(calibration),
                                  'ready_for_calibration': False, 'reason': 'Historical training membership not fully verified, especially MRF; candidate size not validated.'},
         'ptq_selection_candidate': {'n': len(validation), 'excluded_from_current_validation': validation_excluded,
                                     'ready_for_selection': False, 'reason': 'Current-manifest content checks do not establish historical training exclusion, especially MRF.'},
         'input_length_stats': {**{k:length_stats(v) for k,v in partitions.items()}, 'harvard720':length_stats(harvard)},
         'result_tables': result_audit, 'q01_sources_verified': SOURCES, 'generated_files': dict(GENERATED)}
write_json('Q04_DATA_AUDIT.json', audit)
with (OUT / 'RESULT_DATASET_MAP.csv').open('w', encoding='utf-8', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['result_source', 'n', 'ordered_manifest', 'runtime', 'checkpoint_reference', 'result_sha256', 'wer_recalculation_mismatches'])
    for r in result_audit:
        writer.writerow([r['source'], r['n'], ';'.join(r['ordered_idx_text_matches']), r['runtime'], r['checkpoint_reference'], r['sha256'], len(r['wer_recalculation']['mismatch_ids'])])
print(json.dumps({'canonical_overlap': cross, 'harvard': audit['harvard'], 'calibration': audit['calibration_candidate'], 'selection': audit['ptq_selection_candidate'],
                  'result_tables': len(result_audit), 'wer_mismatches': sum(len(r['wer_recalculation']['mismatch_ids']) for r in result_audit),
                  'sources_verified': len(SOURCES), 'weights': weights}, indent=2))
