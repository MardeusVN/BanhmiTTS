"""Read-only recheck confined to BanhmiTTS and explicitly related WSL artifacts.

No outside conversation history, no checkpoint deserialization/model execution.
Writes this report only in BanhmiTTS/docs/evidence.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

OUT = Path(__file__).resolve().parent
EVIDENCE = OUT.parent
LOCAL_PROJECT = EVIDENCE.parents[1]
CAPSTONE = Path('/home/capstone')
run_names = ['baseline_v2_noclip','baseline_default_run','baseline_default_debug_anomaly','baseline_run_full',
             'baseline_qat_flow_enc_p_dp','mrf_111_run_500ep','mrf_111_qat_flow_enc_p_dp',
             'mrf_111_1500_qat_flow_enc_p_dp','seq111_final','seq111_anomaly_debug','seq111_NaN_ep470_ARCHIVED',
             'mb_sequential_111_run_1500ep','mb_sequential_111_run_1500ep_PRENAN_BROKEN',
             'mb_sequential_111_run_1500ep_v2_NaN_ep47','piper_original']
roots = [LOCAL_PROJECT, CAPSTONE/'BanhmiTTS', CAPSTONE/'scripts', CAPSTONE/'quantized_models'] + [CAPSTONE/n for n in run_names]
prefixes = ('banhmi','baseline','mrf','seq111','seq_final','q03','harvard','piper','eval_baseline',
            'eval_mrf','eval_seq','eval_piper','eval_true_testset','check_split','compare_mrf_split','extract_canonical_split','build_mrf_testset')
tmp_items = [p for p in Path('/tmp').iterdir() if p.name.startswith(prefixes) and not p.is_symlink()]
roots += [p for p in tmp_items if p.is_dir()]
excluded = {'.git','__pycache__','node_modules','site-packages','.venv','venv','env','cache','wavs','audio','third_party'}
errors, inventory, logs = [], [], []
visited = set()


def utc(stamp): return datetime.fromtimestamp(stamp,timezone.utc).isoformat()


def file_hash(p):
    before = p.stat()
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    after = p.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),str(p)
    return {'path':str(p),'bytes':before.st_size,'mtime_utc':utc(before.st_mtime),'sha256':h.hexdigest()}


def inspect(p):
    if p.is_symlink() or str(p) in visited: return
    visited.add(str(p))
    name=p.name.lower()
    if p.suffix=='.ckpt' or any(k in name for k in ['manifest','split','sha256','checksum']) or name in ['dataset.jsonl','dataset.jsonl.bak']:
        st=p.stat(); inventory.append({'path':str(p),'bytes':st.st_size,'mtime_utc':utc(st.st_mtime)})
    # Only runtime log text, never audit reports, source scripts, or outside histories.
    if p.suffix != '.log' or p.stat().st_size>128*1024*1024: return
    content=p.read_text('utf-8',errors='replace')
    hits=[]
    for i,line in enumerate(content.splitlines(),1):
        if re.search(r'(?:sha[-_]?256|checksum|split.{0,50}hash|manifest.{0,50}hash)',line,re.I) or re.search(r'best-epoch=(?:89|870)(?:-|\b)',line):
            hits.append({'line':i,'text':line[:2000]})
    canonical_hits=[{'line':i,'text':line[:1200]} for i,line in enumerate(content.splitlines(),1) if 'Loaded canonical train/val/test split' in line]
    if hits or canonical_hits:
        logs.append({**file_hash(p),'hash_or_resume_matches':hits,'canonical_load_matches':canonical_hits})


for root in roots:
    if not root.exists(): continue
    for current,dirs,files in os.walk(root,followlinks=False,onerror=lambda e:errors.append(str(e))):
        dirs[:]=[n for n in dirs if n not in excluded and not (Path(current)/n).is_symlink()]
        for name in files:
            try: inspect(Path(current)/name)
            except OSError as e: errors.append(str(e))
for p in tmp_items:
    if p.is_file():
        try: inspect(p)
        except OSError as e: errors.append(str(e))

archive = Path(json.loads((EVIDENCE/'q01_2026-10-04/ARCHIVE_LOCATION.json').read_text())['archive_root_wsl'])
q01 = json.loads((EVIDENCE/'q01_2026-10-04/FILE_MANIFEST.json').read_text())['files']
q01_by_source={r['source']:r for r in q01}
data_root=CAPSTONE/'BanhmiTTS/training_output/ljspeech/medium'
important=[data_root/'dataset.jsonl',data_root/'dataset.jsonl.bak',data_root/'canonical_split.json',
           Path('/tmp/q03_mrf_split_reconstructed.json'),Path('/tmp/eval_true_testset_500_baseline.json'),
           Path('/tmp/eval_true_testset_500_mrf.json'),Path('/tmp/harvard_testset_720.json')]
for name in ['baseline_v2_noclip','mrf_111_run_500ep','seq111_final']:
    important += [p for p in (CAPSTONE/name/'checkpoints').glob('*.ckpt') if re.search(r'epoch=(1489|1386|1442|99)-',p.name) or p.name=='last.ckpt']
important.append(CAPSTONE/'piper_original/lj-med_1000.ckpt')
identities=[]
for p in important:
    if not p.is_file():continue
    record=file_hash(p)
    old=q01_by_source.get(str(p))
    if old:
        record['matches_q01_hash']=record['sha256']==old['sha256']
        record['q01_archive_path']=str(archive/old['archived_relative_path'])
    if p.suffix=='.json':
        obj=json.loads(p.read_text())
        split=obj.get('split',obj) if isinstance(obj,dict) else None
        if isinstance(split,dict) and all(isinstance(split.get(k),list) for k in ['train','val','test']):
            record['partition_counts']={k:len(split[k]) for k in ['train','val','test']}
        elif isinstance(obj,list):record['rows']=len(obj)
    identities.append(record)

current=[json.loads(line) for line in (data_root/'dataset.jsonl').read_text().splitlines() if line.strip()]
backup=[json.loads(line) for line in (data_root/'dataset.jsonl.bak').read_text().splitlines() if line.strip()]
compare={'current_count':len(current),'backup_count':len(backup),'same_row_count':len(current)==len(backup),
         'same_ordered_audio_paths':[r.get('audio_path') for r in current]==[r.get('audio_path') for r in backup],
         'changed_field_counts':{key:sum(a.get(key)!=b.get(key) for a,b in zip(current,backup)) for key in sorted(set().union(*(r.keys() for r in current+backup)))},
         'contains_explicit_split_fields':sorted(set().union(*(r.keys() for r in backup)) & {'train','val','test','split','partition','subset'})}
epochs89_870=[r for r in inventory if re.search(r'epoch[=_-](89|870)(?:-|\b)',Path(r['path']).name)]
result={'observed_utc':datetime.now(timezone.utc).isoformat(),'method':__doc__,'roots':[str(p) for p in roots],
        'tmp_name_prefix_filter':prefixes,'excluded_directory_names':sorted(excluded),'errors':errors,
        'file_names_examined':len(visited),'inventory':inventory,'current_identities':identities,
        'runtime_log_matches':logs,'dataset_backup_comparison':compare,'checkpoint_epoch_89_870_matches':epochs89_870,
        'q01_archive_scope':'Existing project evidence index consulted, no reread of outside conversation histories.',
        'limits':['Current hashes do not establish historical runtime identities.',
                  'A preprocessing dataset manifest does not identify training partitions unless it records them.',
                  'No claim of exhaustive search outside the named project-related roots.']}
(OUT/'SCOPE_RECHECK.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'file_names_examined':len(visited),'inventory_count':len(inventory),'identity_count':len(identities),
                  'dataset_backup_comparison':compare,'epoch89_870_files':epochs89_870,
                  'q01_mismatches':[r['path'] for r in identities if r.get('matches_q01_hash') is False],
                  'log_files_with_matches':len(logs),'errors':errors},indent=2))
