"""Build versioned PTQ candidates from frozen Q01/Q03/Q04 evidence, without models.

Run with WSL /usr/bin/python3. Reconstructed splits remain reconstructed.
Original manifests, checkpoints, Q01 and protocol v0.1 are never modified.
"""
from datetime import datetime, timezone
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

OUT = Path(__file__).resolve().parent
EVIDENCE = OUT.parent
OLD = EVIDENCE / 'q04_2026-10-04'
ARCHIVE = Path(json.loads((EVIDENCE / 'q01_2026-10-04/ARCHIVE_LOCATION.json').read_text())['archive_root_wsl'])
SOURCE = '/home/capstone/BanhmiTTS/training_output/ljspeech/medium/dataset.jsonl'
entry = next(r for r in json.loads((ARCHIVE / 'FILE_MANIFEST.json').read_text())['files'] if r['source'] == SOURCE)
raw = (ARCHIVE / entry['archived_relative_path']).read_bytes()
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(raw) == entry['sha256']
dataset = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
canonical = json.loads((OLD / 'manifests/canonical_split.current.json').read_text())
mrf_file = EVIDENCE / 'q03_bosung_2026-10-04/MRF_SPLIT_RECONSTRUCTED_VALIDATED.json'
mrf = json.loads(mrf_file.read_text())['split']


def norm(text):
    # Same operations as frozen JiWER chain; validate against all old manifests.
    text = ''.join(c for c in text.lower() if not unicodedata.category(c).startswith('P'))
    text = re.sub(r'\s\s+', ' ', text).strip()
    return ' '.join(w for w in text.split(' ') if w)


def freeze(row, order):
    return {'id': Path(row['audio_path']).stem, 'order': order, 'text': row['text'],
            'normalized_reference': norm(row['text']), 'text_sha256': sha(row['text'].encode()),
            'phoneme_ids': row['phoneme_ids'],
            'phoneme_ids_sha256': sha(json.dumps(row['phoneme_ids'], separators=(',', ':')).encode()),
            'audio_path': row['audio_path'], 'audio_norm_path': row['audio_norm_path']}


rows = [freeze(r, i) for i, r in enumerate(dataset)]
by_path = {r['audio_norm_path']: r for r in rows}
by_id = {r['id']: r for r in rows}
assert len(by_path) == len(by_id) == len(rows) == 13100
parts = {name: {part: [by_path[p] for p in paths] for part, paths in split.items()}
         for name, split in [('canonical', canonical), ('mrf_reconstructed', mrf)]}
for split in [canonical, mrf]:
    assert sorted(map(len, split.values())) == [100, 500, 12500]
    assert len(set(sum(split.values(), []))) == sum(map(len, split.values())) == 13100
    assert set(sum(split.values(), [])) == set(by_path)

old_manifests = {}
for path in sorted((OLD / 'manifests').glob('*.jsonl')):
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for item in items:
        assert norm(item['text']) == item['normalized_reference']
        assert sha(json.dumps(item['phoneme_ids'], separators=(',', ':')).encode()) == item['phoneme_ids_sha256']
        if item['id'] in by_id:
            assert all(item[k] == by_id[item['id']][k] for k in ['text', 'phoneme_ids', 'audio_norm_path'])
    old_manifests[path.name] = items
tests = sum([old_manifests[n] for n in ['lj500_baseline.frozen.jsonl', 'lj500_mrf.frozen.jsonl', 'harvard720.frozen.jsonl']], [])


def keys(items):
    return {field: {r[field] for r in items} for field in ['id', 'normalized_reference', 'phoneme_ids_sha256']}


def overlaps(row, protected):
    return [field for field, values in protected.items() if row[field] in values]


def save_json(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_rows(name, items):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in items).encode()
    path.write_bytes(data)
    return {'path': name, 'sha256': sha(data), 'bytes': len(data), 'n': len(items)}


protected = keys(tests + parts['canonical']['val'] + parts['mrf_reconstructed']['val'])
common_train = set(canonical['train']) & set(mrf['train'])
eligible = sorted([by_path[p] for p in common_train if not overlaps(by_path[p], protected)], key=lambda r: r['id'])
calibration = [{**r, 'order': i} for i, r in enumerate(random.Random(42).sample(eligible, 60))]
calibration_record = save_rows('manifests/calibration60.common_train.candidate.jsonl', calibration)
selection, exclusions, selection_records = {}, {}, {}
for name, split_parts in parts.items():
    protected_sel = keys(split_parts['train'] + tests + calibration)
    chosen, excluded = [], []
    for i, r in enumerate(split_parts['val']):
        reasons = overlaps(r, protected_sel)
        if reasons:
            excluded.append({'id': r['id'], 'overlap_keys': reasons})
        else:
            chosen.append({**r, 'order': len(chosen), 'source_validation_order': i})
    selection[name], exclusions[name] = chosen, excluded
    selection_records[name] = save_rows(f'manifests/ptq_selection.{name}.candidate.jsonl', chosen)

membership_index = []
membership = {name: {r['id']: part for part, rr in pp.items() for r in rr} for name, pp in parts.items()}
for r in sorted(rows, key=lambda r: r['id']):
    membership_index.append({'id': r['id'], 'audio_norm_path': r['audio_norm_path'],
        'normalized_text_sha256': sha(r['normalized_reference'].encode()), 'phoneme_ids_sha256': r['phoneme_ids_sha256'],
        **{name: m[r['id']] for name, m in membership.items()}})
index_record = save_rows('DATASET_MEMBERSHIP_INDEX.jsonl', membership_index)


def membership_counts(items, name):
    return {part: sum(membership[name][r['id']] == part for r in items) for part in ['train', 'val', 'test']}


audit = {'created_utc': datetime.now(timezone.utc).isoformat(), 'method': __doc__,
    'q01_dataset': entry, 'canonical_split_sha256': sha((OLD / 'manifests/canonical_split.current.json').read_bytes()),
    'mrf_reconstruction_file_sha256': sha(mrf_file.read_bytes()), 'normalized_old_manifests_checked': sum(map(len,old_manifests.values())),
    'membership_index': index_record, 'common_train_count_before_content_exclusions': len(common_train),
    'eligible_common_train_after_exclusions': len(eligible), 'calibration_sampling': 'sorted utterance IDs, random.Random(42).sample(eligible,60)',
    'calibration': calibration_record, 'selection': selection_records, 'selection_exclusions': exclusions,
    'calibration_membership': {name: membership_counts(calibration, name) for name in parts},
    'selection_membership': {group: {name: membership_counts(items, name) for name in parts} for group,items in selection.items()},
    'raw_validation_intersection_ids': sorted({r['id'] for r in parts['canonical']['val']} & {r['id'] for r in parts['mrf_reconstructed']['val']}),
    'clean_selection_intersection_ids': sorted({r['id'] for r in selection['canonical']} & {r['id'] for r in selection['mrf_reconstructed']}),
    'calibration_overlap_old_v01_ids': len({r['id'] for r in calibration} & {r['id'] for r in old_manifests['calibration60.candidate.jsonl']}),
    'calibration_phoneme_length': {'min': min(len(r['phoneme_ids']) for r in calibration), 'mean': sum(len(r['phoneme_ids']) for r in calibration)/60, 'max': max(len(r['phoneme_ids']) for r in calibration)},
    'assumptions': ['Canonical represents baseline/SEQ historical partition; supported but not fully recorded per phase.',
                    'Reconstructed MRF partition represents MRF history; not a contemporaneous full manifest.'],
    'selection_scheme': 'Per-model validation, not a shared development set. Candidate design, not yet executed.',
    'ready_for_final_evaluation': False, 'new_model_experiments_executed': False}
save_json('CANDIDATE_AUDIT_v0.2.json', audit)

protocol = json.loads((OLD / 'PROTOCOL_Q04_v0.1.json').read_text())
protocol = copy.deepcopy(protocol)
# Paths inherited from v0.1 remain explicitly relative to that evidence folder.
def rebase(value):
    if isinstance(value, dict):
        for k,v in value.items():
            if k == 'path' and isinstance(v,str) and not v.startswith('/'):
                value[k] = '../q04_2026-10-04/' + v
            else:
                rebase(v)
    elif isinstance(value, list):
        for v in value: rebase(v)
rebase(protocol)
protocol.update(protocol_id='q04-v0.2', created_utc=audit['created_utc'],
    supersedes='q04-v0.1 candidate inputs only; historical protocol and manifests preserved',
    status='candidate_design_with_common_training_calibration_and_model_specific_validation')
protocol['inputs']['calibration'] = {**calibration_record, 'role':'candidate_common_train_for_three_BanhmiTTS_models', 'historical_training_membership_verified':False}
protocol['inputs'].pop('ptq_selection')
protocol['inputs']['ptq_selection_by_model'] = {
    'baseline': {**selection_records['canonical'], 'role':'candidate_model_validation'},
    'seq': {**selection_records['canonical'], 'role':'candidate_model_validation'},
    'mrf': {**selection_records['mrf_reconstructed'], 'role':'candidate_reconstructed_model_validation'}}
protocol['ptq_selection']['development_scheme'] = audit['selection_scheme']
protocol['ptq_selection']['same_selection_rule_for_all_models'] = True
protocol['ptq_selection']['shared_held_out_development_set_established'] = False
protocol['synthesis']['seed_formula'] = protocol['synthesis']['seed_formula'].replace('q04-v0.1','q04-v0.2')
protocol['data_provenance_assumptions'] = audit['assumptions']
protocol['unresolved_gates'][0]['detail'] = 'Candidates pass membership/content checks against canonical and corroborated MRF reconstruction. Historical completeness remains limited; per-model validation scheme must be disclosed, not called shared validation. Piper split remains unavailable.'
protocol['evidence'].append({'path':'CANDIDATE_AUDIT_v0.2.json','sha256':sha((OUT/'CANDIDATE_AUDIT_v0.2.json').read_bytes())})
save_json('PROTOCOL_Q04_v0.2.json', protocol)
template = json.loads((OLD / 'RUN_RECORD_TEMPLATE.json').read_text())
template['protocol'] = {'path':'PROTOCOL_Q04_v0.2.json','sha256':sha((OUT/'PROTOCOL_Q04_v0.2.json').read_bytes())}
template['selection_manifest_model_role'] = None
template['historical_provenance_assumptions_disclosed'] = False
save_json('RUN_RECORD_TEMPLATE_v0.2.json', template)
print(json.dumps({k:audit[k] for k in ['eligible_common_train_after_exclusions','calibration_membership','selection_membership','raw_validation_intersection_ids','clean_selection_intersection_ids','calibration_phoneme_length']},indent=2))
