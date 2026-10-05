"""Freeze Q05 inputs and source in a new WSL directory. Never modify Q01."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
LOCATION=HERE/'ARCHIVE_LOCATION.json'
assert not LOCATION.exists(), 'Q05 already prepared; use the existing run, do not overwrite.'
sha=lambda data:hashlib.sha256(data).hexdigest()
q01=Path(json.loads((HERE.parent/'q01_2026-10-04/ARCHIVE_LOCATION.json').read_text())['archive_root_wsl'])
index=json.loads((q01/'FILE_MANIFEST.json').read_text())['files']
lookup={r['source']:r for r in index}
stamp=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
root=Path('/home/capstone/paper_evidence')/('q05_'+stamp)
root.mkdir(parents=True,exist_ok=False)
print('Preparing',root,flush=True)
sources=[]


def copy(source,dest,expected=None):
    data=source.read_bytes()
    if expected: assert sha(data)==expected,str(source)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(data)
    sources.append({'source':str(source),'snapshot':dest.relative_to(root).as_posix(),'sha256':sha(data),'bytes':len(data)})


for r in index:
    s=r['source']
    if '/home/capstone/BanhmiTTS/banhmi_train/' in s and s.endswith(('.py','.pyx','.c')):
        rel='banhmi_train/'+s.split('/banhmi_train/',1)[1]
        copy(q01/r['archived_relative_path'],root/'source/banhmi'/rel,r['sha256'])
    if '/piper_train/' in s and s.endswith(('.py','.pyx','.c')):
        rel='piper_train/'+s.split('/piper_train/',1)[1]
        copy(q01/r['archived_relative_path'],root/'source/piper'/rel,r['sha256'])
# Banhmi MAS extension is imported by the model but is not called by inference.
binary=Path('/home/capstone/BanhmiTTS/banhmi_train/vits/utils/monotonic_align/core.cpython-310-x86_64-linux-gnu.so')
copy(binary,root/'source/banhmi/banhmi_train/vits/utils/monotonic_align'/binary.name)
# Use the corrected local exporter in this snapshot; preserve its Q01 predecessor.
exporter=HERE.parents[2]/'banhmi_train/export_onnx.py'
old=root/'source/banhmi/banhmi_train/export_onnx.py'
copy(old,root/'source_reference/export_onnx_before_q05.py')
sources=[r for r in sources if r['snapshot']!='source/banhmi/banhmi_train/export_onnx.py']
copy(exporter,old)
copy(HERE/'run_q05_model.py',root/'scripts/run_q05_model.py')
manifest=HERE.parent/'q03_q04_completion_2026-10-04/manifests/calibration60.common_train.candidate.jsonl'
copy(manifest,root/'inputs/calibration60.candidate.jsonl')
rows=[json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
ordered=sorted(rows,key=lambda r:(len(r['phoneme_ids']),r['id']))
selected=[ordered[i] for i in [0,11,23,35,47,59]]
(root/'inputs/export_checks.json').write_text(json.dumps({'selection':'Six fixed length-stratified engineering inputs from candidate common training calibration; no evaluation scores used.',
    'source_manifest_sha256':sha(manifest.read_bytes()),'rows':selected,'not_quality_evaluation':True},ensure_ascii=False,indent=2)+'\n')
checkpoints={
 'baseline':'/home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt',
 'mrf':'/home/capstone/mrf_111_run_500ep/checkpoints/best-epoch=1386-val_loss_mel=18.7681.ckpt',
 'seq':'/home/capstone/seq111_final/checkpoints/best-epoch=1442-val_loss_mel=19.0136.ckpt',
 'piper':'/home/capstone/piper_original/lj-med_1000.ckpt'}
records={name:{'original_path':p,'snapshot_checkpoint':str(q01/lookup[p]['archived_relative_path']),'sha256':lookup[p]['sha256']} for name,p in checkpoints.items()}
historical={name:lookup[p] for name,p in {
 'baseline':'/home/capstone/quantized_models/ptq_sweep/baseline_fp32.onnx',
 'mrf':'/home/capstone/quantized_models/ptq_sweep/mrf_fp32.onnx',
 'seq':'/tmp/seq_final_onnx/seq_final_fp32.onnx'}.items()}
for r in historical.values():r['archived_path']=str(q01/r['archived_relative_path'])
config={'created_utc':datetime.now(timezone.utc).isoformat(),'root':str(root),'q01':str(q01),'checkpoints':records,'historical_fp32':historical,
        'scope':'New FP32 ONNX export and engineering validation; no training, PTQ, ASR, UTMOS or device benchmark.',
        'thresholds_declared_before_runs':{'nrmse_max':0.001,'max_abs_error_max':0.005,'same_shape_required':True,'finite_required':True},
        'source_policy':'Banhmi/Piper Python source frozen from Q01, except corrected exporter and named compiled MAS import dependency; not asserted to be historical training source.'}
(root/'RUN_CONFIG.json').write_text(json.dumps(config,indent=2)+'\n')
# Compile Piper's archived Cython extension into its isolated source tree.
original_mas=root/'source/piper/piper_train/vits/monotonic_align'
builddir=root/'build/piper_mas'
builddir.mkdir(parents=True)
for name in ['setup.py','core.pyx']:
    shutil.copyfile(original_mas/name,builddir/name)
with (root/'piper_extension_build.log').open('w') as log:
    proc=subprocess.run(['/home/capstone/env/bin/python','setup.py','build_ext','--inplace'],cwd=builddir,stdout=log,stderr=subprocess.STDOUT)
assert proc.returncode==0, 'See piper_extension_build.log'
compiled=list(builddir.glob('core*.so'))
assert len(compiled)==1
copy(compiled[0],original_mas/'monotonic_align'/compiled[0].name)
(root/'SOURCE_MANIFEST.json').write_text(json.dumps(sources,indent=2)+'\n')
location={'root_wsl':str(root),'created_utc':config['created_utc'],'status':'prepared','source_manifest_sha256':sha((root/'SOURCE_MANIFEST.json').read_bytes())}
LOCATION.write_text(json.dumps(location,indent=2)+'\n')
shutil.copyfile(root/'RUN_CONFIG.json',HERE/'RUN_CONFIG.json')
shutil.copyfile(root/'SOURCE_MANIFEST.json',HERE/'SOURCE_MANIFEST.json')
print(json.dumps(location,indent=2))
