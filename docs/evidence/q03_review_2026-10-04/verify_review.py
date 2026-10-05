"""Recheck supplied Q03 evidence and reviewed documents; never construct models."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent.parent
SUP = HERE.parent / 'q03_bosung_2026-10-04'
Q04 = HERE.parent / 'q04_2026-10-04'


def j(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


result = j(HERE / 'REVIEW_CHECKS.json')
checks = result['checks']
original_tb = j(SUP / 'TENSORBOARD_VAL_HEADS.json')
rechecked_tb = j(HERE / 'TENSORBOARD_VAL_HEADS_RECHECK.json')
checks['tensorboard_recheck_matches_all_14_files'] = original_tb == rechecked_tb and len(rechecked_tb) == 14
checks['nine_files_have_logged_audio'] = sum(bool(r['audio_events']) for r in rechecked_tb.values()) == 9
reconstruction = j(SUP / 'MRF_SPLIT_RECONSTRUCTED_VALIDATED.json')['split']
canonical = j(Q04 / 'manifests/canonical_split.current.json')
archive = Path(j(HERE.parent / 'q01_2026-10-04/ARCHIVE_LOCATION.json')['archive_root_wsl'])
index = {r['source']: r for r in j(archive / 'FILE_MANIFEST.json')['files']}
data_source = '/home/capstone/BanhmiTTS/training_output/ljspeech/medium/dataset.jsonl'
data_path = archive / index[data_source]['archived_relative_path']
checks['dataset_matches_Q01_hash'] = sha(data_path) == index[data_source]['sha256']
data = [json.loads(l) for l in data_path.read_text().splitlines() if l]
by_path = {r['audio_norm_path']: r for r in data}
by_text = {}
for row in data:
    by_text.setdefault(row['text'], []).append(Path(row['audio_path']).stem)
head_checks = []
for event_path, details in rechecked_tb.items():
    seqs = details['distinct_tag_sequences']
    if not seqs:
        continue
    model = 'mrf' if 'mrf_111' in event_path else 'seq' if 'seq111' in event_path else 'baseline'
    paths = reconstruction['val'] if model == 'mrf' else canonical['val']
    expected = [by_path[p]['text'] for p in paths[:5]]
    ids = [by_text[t] for t in seqs[0]['tags']]
    ok = len(seqs) == 1 and seqs[0]['tags'] == expected and all(len(v) == 1 for v in ids)
    checks['head:' + event_path] = ok
    head_checks.append({'event_file': event_path, 'model': model, 'ordered_unique_IDs': [x[0] for x in ids],
                        'matches_first_five_validation_texts': ok})
result['validation_head_checks'] = head_checks
result['q04_candidate_membership_in_reconstructed_mrf'] = {}
for filename, expected in [('calibration60.candidate.jsonl', {'train': 57, 'val': 3, 'test': 0}),
                           ('ptq_selection.candidate.jsonl', {'train': 96, 'val': 2, 'test': 0})]:
    file = Q04 / 'manifests' / filename
    rows = [json.loads(l) for l in file.read_text(encoding='utf-8').splitlines() if l]
    paths = {r['audio_norm_path'] for r in rows}
    counts = {k: len(paths & set(v)) for k,v in reconstruction.items()}
    checks['candidate_membership:' + filename] = counts == expected
    result['q04_candidate_membership_in_reconstructed_mrf'][filename] = {'sha256': sha(file), 'counts': counts}
links = 0
documents = [DOCS / n for n in ['Q03_CAU_HINH_VA_LICH_SU_HUAN_LUYEN.md',
                               'CHECKLIST_UU_TIEN_PAPER_Q2.md', 'Q04_PROTOCOL_DU_LIEU_VA_DANH_GIA.md']]
for path in documents:
    content = path.read_text(encoding='utf-8')
    checks['unicode:' + path.name] = '\ufffd' not in content
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', content):
        if target.startswith(('https://', 'http://')):
            continue
        file_part, _, anchor = target.partition('#')
        destination = (path.parent / file_part) if file_part else path
        checks['link:' + path.name + ':' + target] = destination.is_file()
        if anchor == 'q03-bo-sung':
            checks['anchor:' + path.name] = 'id="q03-bo-sung"' in destination.read_text(encoding='utf-8')
        links += 1
checks['Q03_partial_status'] = 'Q03 hoàn thành một phần, chưa đóng toàn bộ' in documents[0].read_text(encoding='utf-8')
checks['checklist_partial_status'] = 'Q03 và Q04 hoàn thành một phần' in documents[1].read_text(encoding='utf-8')
assert all(checks.values()), [k for k,v in checks.items() if not v]
result.update({'reviewed_utc': datetime.now(timezone.utc).isoformat(), 'checks_passed': len(checks),
               'local_links_checked': links, 'reviewed_document_hashes': {p.name: sha(p) for p in documents},
               'tensorboard_scope': 'Same streaming prefix parser re-executed; full payload/CRC not verified. No model reconstruction.',
               'scientific_status': 'Partially complete: strong partial corroboration; complete historical IDs/source and Piper history remain unresolved.'})
(HERE / 'REVIEW_CHECKS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'checks_passed': len(checks), 'links': links, 'TB_files': len(rechecked_tb),
                  'head_checks': len(head_checks), 'candidate_membership': result['q04_candidate_membership_in_reconstructed_mrf']}, indent=2))
