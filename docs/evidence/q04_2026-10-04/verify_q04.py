"""Validate Q04 artifacts offline. Passing does not close scientific provenance gates."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent.parent
checks = {}


def check(name, condition):
    checks[name] = bool(condition)
    assert condition, name


def read_json(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def rows(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding='utf-8').splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


audit = read_json('Q04_DATA_AUDIT.json')
protocol = read_json('PROTOCOL_Q04_v0.1.json')
check('27_result_tables', len(audit['result_tables']) == 27)
check('14380_stored_transcripts', sum(x['n'] for x in audit['result_tables']) == 14380)
check('stored_WER_reproduced', all(not r['wer_recalculation']['mismatch_ids'] for r in audit['result_tables']))
check('43_archived_sources', len(audit['q01_sources_verified']) == 43)
for name, expected in audit['generated_files'].items():
    check('hash:' + name, sha(HERE / name) == expected['sha256'])
for item in list(protocol['inputs'].values()) + protocol['evidence']:
    check('protocol_hash:' + item['path'], sha(HERE / item['path']) == item['sha256'])
manifests = {k: rows(v['path']) for k,v in protocol['inputs'].items()}
for label, data in manifests.items():
    check(label + '_count', len(data) == protocol['inputs'][label]['n'])
    check(label + '_unique_ids', len({r['id'] for r in data}) == len(data))
    check(label + '_order', [r['order'] for r in data] == list(range(len(data))))
    for row in data:
        check(label + ':' + row['id'] + ':text', hashlib.sha256(row['text'].encode()).hexdigest() == row['text_sha256'])
        encoded = json.dumps(row['phoneme_ids'], separators=(',', ':')).encode()
        check(label + ':' + row['id'] + ':phonemes', hashlib.sha256(encoded).hexdigest() == row['phoneme_ids_sha256'])
check('baseline_mrf_intersection_21', len({r['id'] for r in manifests['lj500_baseline']} & {r['id'] for r in manifests['lj500_mrf']}) == 21)
validation100 = rows('manifests/canonical_validation100.candidate.jsonl')
check('selection_excludes_two_records', {r['id'] for r in validation100} - {r['id'] for r in manifests['ptq_selection']} == {'LJ036-0001', 'LJ046-0154'})
protected = validation100 + manifests['lj500_baseline'] + manifests['lj500_mrf'] + manifests['harvard720']
for key in ['id', 'normalized_reference', 'phoneme_ids_sha256']:
    check('calibration_disjoint:' + key, not ({r[key] for r in manifests['calibration']} & {r[key] for r in protected}))
    check('calibration_unique:' + key, len({r[key] for r in manifests['calibration']}) == 60)
    evaluation = manifests['lj500_baseline'] + manifests['lj500_mrf'] + manifests['harvard720']
    check('selection_disjoint_evaluation:' + key, not ({r[key] for r in manifests['ptq_selection']} & {r[key] for r in evaluation}))
canonical = read_json('manifests/canonical_split.current.json')
check('calibration_current_train_membership', all(r['audio_norm_path'] in set(canonical['train']) for r in manifests['calibration']))
check('selection_current_val_membership', all(r['audio_norm_path'] in set(canonical['val']) for r in manifests['ptq_selection']))
check('harvard_no_exact_overlap', audit['harvard']['normalized_text_overlap_ljspeech'] == 0 and audit['harvard']['phoneme_id_overlap_ljspeech'] == 0)
check('train_val_content_overlap_disclosed', audit['canonical_cross_partition_overlap']['train/val']['normalized_text'] == 1)
check('readiness_not_overstated', protocol['ready_for_final_evaluation'] is False and not audit['calibration_candidate']['ready_for_calibration'] and not audit['ptq_selection_candidate']['ready_for_selection'])
check('five_unresolved_gates', len(protocol['unresolved_gates']) == 5 and all(not x['closed'] for x in protocol['unresolved_gates']))
check('run_template_references_protocol', read_json('RUN_RECORD_TEMPLATE.json')['protocol']['sha256'] == sha(HERE / 'PROTOCOL_Q04_v0.1.json'))
links = []
for file in [DOCS / 'Q04_PROTOCOL_DU_LIEU_VA_DANH_GIA.md', DOCS / 'CHECKLIST_UU_TIEN_PAPER_Q2.md']:
    content = file.read_text(encoding='utf-8')
    check(file.name + ':unicode', '\ufffd' not in content)
    for dest in re.findall(r'\[[^\]]+\]\(([^)]+)\)', content):
        if dest.startswith(('https://', 'http://', '#')):
            continue
        target = (file.parent / dest.split('#')[0]).resolve()
        check(file.name + ':link:' + dest, target.is_file())
        links.append(dest)
receipt = {'verified_utc': datetime.now(timezone.utc).isoformat(), 'checks_passed': len(checks),
           'local_links_checked': len(links), 'protocol_sha256': sha(HERE / 'PROTOCOL_Q04_v0.1.json'),
           'scientific_readiness': False, 'open_gate_ids': [x['id'] for x in protocol['unresolved_gates']],
           'scope': 'Offline metadata/content consistency only. No model/scorer execution and no new historical-provenance proof.'}
(HERE / 'Q04_VERIFICATION.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
