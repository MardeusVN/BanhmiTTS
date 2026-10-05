"""Independent offline membership/content/hash checks; no model execution."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

OUT = Path(__file__).resolve().parent
OLD = OUT.parent/'q04_2026-10-04'
DOCS = OUT.parent.parent
sha = lambda data: hashlib.sha256(data).hexdigest()
checks = []


def check(label, condition):
    checks.append({'check':label,'passed':bool(condition)})
    if not condition: raise AssertionError(label)


def jsonl(path):
    return [json.loads(line) for line in path.read_text('utf-8').splitlines() if line.strip()]


index = {r['id']:r for r in jsonl(OUT/'DATASET_MEMBERSHIP_INDEX.jsonl')}
check('13100 unique index IDs',len(index)==13100)
splits = {'canonical':json.loads((OLD/'manifests/canonical_split.current.json').read_text('utf-8')),
          'mrf_reconstructed':json.loads((OUT.parent/'q03_bosung_2026-10-04/MRF_SPLIT_RECONSTRUCTED_VALIDATED.json').read_text('utf-8'))['split']}
for name, split in splits.items():
    check(name+' complete disjoint 12500/100/500', {k:len(v) for k,v in split.items()}=={'train':12500,'val':100,'test':500}
          and len(set(sum(split.values(),[])))==13100)
    path_parts = {path:part for part, paths in split.items() for path in paths}
    check(name+' index agrees with original split',all(r[name]==path_parts[r['audio_norm_path']] for r in index.values()))

FIELDS = ['id','normalized_text_sha256','phoneme_ids_sha256']


def keysets(rows):
    return {k:{r[k] for r in rows} for k in FIELDS}


def signed(rows):
    return [{**r,'normalized_text_sha256':sha(r['normalized_reference'].encode())} for r in rows]


tests = signed(sum([jsonl(OLD/'manifests'/n) for n in ['lj500_baseline.frozen.jsonl','lj500_mrf.frozen.jsonl','harvard720.frozen.jsonl']],[]))
candidates = {
    'calibration':signed(jsonl(OUT/'manifests/calibration60.common_train.candidate.jsonl')),
    'canonical_selection':signed(jsonl(OUT/'manifests/ptq_selection.canonical.candidate.jsonl')),
    'mrf_selection':signed(jsonl(OUT/'manifests/ptq_selection.mrf_reconstructed.candidate.jsonl'))}
for name, rows in candidates.items():
    expected = {'calibration':60,'canonical_selection':98,'mrf_selection':94}[name]
    check(name+' count/order/unique IDs',len(rows)==expected and [r['order'] for r in rows]==list(range(expected)) and len({r['id'] for r in rows})==expected)
    check(name+' hashes consistent',all(sha(r['text'].encode())==r['text_sha256'] and sha(json.dumps(r['phoneme_ids'],separators=(',',':')).encode())==r['phoneme_ids_sha256'] for r in rows))
    check(name+' content/path match dataset index',all(all(r[k]==index[r['id']][k] for k in FIELDS+['audio_norm_path']) for r in rows))
    for field in FIELDS:
        check(name+' excludes all reported evaluation by '+field,not(keysets(rows)[field]&keysets(tests)[field]))

cal = candidates['calibration']
for name in splits:
    check('calibration train-only '+name,all(index[r['id']][name]=='train' for r in cal))
    nontrain = [r for r in index.values() if r[name]!='train']
    for field in FIELDS:
        check('calibration excludes '+name+' val/test '+field,not(keysets(cal)[field]&keysets(nontrain)[field]))
for group,name in [('canonical_selection','canonical'),('mrf_selection','mrf_reconstructed')]:
    items = candidates[group]
    check(group+' belongs to own validation',all(index[r['id']][name]=='val' for r in items))
    own_train = [r for r in index.values() if r[name]=='train']
    for field in FIELDS:
        check(group+' excludes own train '+field,not(keysets(items)[field]&keysets(own_train)[field]))
        check(group+' excludes calibration '+field,not(keysets(items)[field]&keysets(cal)[field]))
check('only 2 common validation IDs',len({r['id'] for r in candidates['canonical_selection']}&{r['id'] for r in candidates['mrf_selection']})==2)
check('canonical selection retains v01 IDs/order', [r['id'] for r in candidates['canonical_selection']]==[r['id'] for r in jsonl(OLD/'manifests/ptq_selection.candidate.jsonl')])

audit = json.loads((OUT/'CANDIDATE_AUDIT_v0.2.json').read_text('utf-8'))
for name, source in [('canonical','canonical_selection'),('mrf_reconstructed','mrf_selection')]:
    for target in splits:
        observed = Counter(index[r['id']][target] for r in candidates[source])
        check(f'audit selection membership {name}/{target}',{k:observed[k] for k in ['train','val','test']}==audit['selection_membership'][name][target])

def verify_references(value, prefix):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:
            path = OUT/value['path']
            check(prefix+' reference '+value['path'],path.is_file() and sha(path.read_bytes())==value['sha256'])
        for k,v in value.items(): verify_references(v,prefix+'/'+k)
    elif isinstance(value,list):
        for i,v in enumerate(value):verify_references(v,prefix+'/'+str(i))

protocol = json.loads((OUT/'PROTOCOL_Q04_v0.2.json').read_text('utf-8'))
verify_references(protocol,'protocol')
verify_references(audit,'audit')
verify_references(json.loads((OUT/'RUN_RECORD_TEMPLATE_v0.2.json').read_text('utf-8')),'run template')
check('not marked ready or executed', protocol['ready_for_final_evaluation'] is False and protocol['new_model_experiments_executed'] is False)
check('all five historical/method gates remain disclosed',len(protocol['unresolved_gates'])==5 and all(not r['closed'] for r in protocol['unresolved_gates']))
check('v02 RNG namespace', 'q04-v0.2|' in protocol['synthesis']['seed_formula'])
check('own validation manifests wired per model',protocol['inputs']['ptq_selection_by_model']['baseline']['path']==protocol['inputs']['ptq_selection_by_model']['seq']['path']!=protocol['inputs']['ptq_selection_by_model']['mrf']['path'])
old_audit = json.loads((OLD/'Q04_DATA_AUDIT.json').read_text('utf-8'))
for name, meta in old_audit['generated_files'].items():
    check('v01 preserved '+name,sha((OLD/name).read_bytes())==meta['sha256'])

summary = json.loads((OUT/'SOURCE_RECOVERY_SUMMARY.json').read_text('utf-8'))
check('source index hash matches summary',sha((OUT/'SOURCE_HISTORY_RECOVERY.json').read_bytes())==summary['source_index_sha256'])
check('successful source edits recovered',not summary['unrecovered_successful_edits'] and summary['recovered_post_edit_count']==152)
check('source syntax and replay checks passed',not summary['parse_errors'] and not summary['replay_disagreements'])
check('phase candidates not relabeled runtime identity',all(not p['linux_runtime_identity_verified'] for p in summary['phase_source_candidates'].values()))
links = 0
docs = ['Q03_CAU_HINH_VA_LICH_SU_HUAN_LUYEN.md','Q04_PROTOCOL_DU_LIEU_VA_DANH_GIA.md','CHECKLIST_UU_TIEN_PAPER_Q2.md']
doc_hashes = {}
for name in docs:
    path = DOCS/name
    text = path.read_text('utf-8')
    doc_hashes[name] = sha(path.read_bytes())
    for ref in re.findall(r'\]\(([^)]+)\)',text):
        if ref.startswith(('http://','https://','#')):continue
        dest = unquote(ref.split('#')[0])
        check(name+' link '+ref,(path.parent/dest).exists())
        links+=1

checksums = []
for path in sorted(OUT.rglob('*')):
    if not path.is_file() or path.name in ['SHA256SUMS','COMPLETION_VERIFICATION.json'] or '__pycache__' in path.parts:continue
    checksums.append(sha(path.read_bytes())+'  '+path.relative_to(OUT).as_posix())
(OUT/'SHA256SUMS').write_text('\n'.join(checksums)+'\n',encoding='utf-8')
result = {'verified_utc':datetime.now(timezone.utc).isoformat(),'method':__doc__,
          'passed':all(c['passed'] for c in checks),'checks':checks,'check_count':len(checks),'local_links_checked':links,
          'evidence_files_hashed':len(checksums),'document_hashes':doc_hashes,
          'limits':'Passing verifies stored candidates against observed/corroborated partitions, not all historical train-time provenance, runtime correctness, or final evaluation readiness.'}
(OUT/'COMPLETION_VERIFICATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:result[k] for k in ['passed','check_count','local_links_checked','evidence_files_hashed']},indent=2))
