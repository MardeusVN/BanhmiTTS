"""Independently check saved Q05 outputs and produce the FP32 handoff; no inference."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import onnx

HERE=Path(__file__).resolve().parent
location=json.loads((HERE/'ARCHIVE_LOCATION.json').read_text())
root=Path(location['root_wsl'])
checks=[]


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def check(name,value):
    checks.append({'check':name,'passed':bool(value)})
    assert value,name


artifacts=[];corrections=[]
for label in ['baseline','mrf','seq','piper']:
    folder=root/label;p=folder/'REPORT.json';r=json.loads(p.read_text())
    check(label+' passed',r['status']=='passed' and r['strict_load'])
    # Correct a metadata label, preserving the untouched runner output. The count
    # includes SDP training-only parameters, so it must not be called inference-only.
    if 'inference_parameters' in r:
        raw=folder/'REPORT.raw.json';check(label+' raw report not overwritten',not raw.exists())
        shutil.copyfile(p,raw)
        r['generator_parameters_excluding_posterior']=r.pop('inference_parameters')
        r['metadata_note']='Parameter-count label corrected after run; count includes SDP training-only parameters. Not an inference-only parameter count.'
        save(p,r)
        corrections.append({'model':label,'raw_report_sha256':sha(raw),'corrected_report_sha256':sha(p),
                            'change':'Rename inference_parameters to generator_parameters_excluding_posterior; no numerical result changed.'})
    check(label+' config hash',sha(root/'RUN_CONFIG.json')==r['run_config_sha256'])
    check(label+' source manifest hash',sha(root/'SOURCE_MANIFEST.json')==r['source_manifest_sha256'])
    check(label+' executed runner hash',sha(root/'scripts/run_q05_model.py')==r['runner_sha256'])
    check(label+' engineering input hash',sha(root/'inputs/export_checks.json')==r['engineering_inputs_sha256'])
    for graph_key in ['graph','validation_graph']:
        item=r[graph_key];check(label+' '+graph_key+' hash',sha(item['path'])==item['sha256'])
        graph=onnx.load(item['path']);onnx.checker.check_model(graph,full_check=True)
        check(label+' '+graph_key+' 3D output',len(graph.graph.output[0].type.tensor_type.shape.dim)==3)
        if graph_key=='graph':
            props={v.key:v.value for v in graph.metadata_props}
            check(label+' checkpoint embedded metadata',props['checkpoint_sha256']==r['checkpoint']['sha256'])
            check(label+' production noise retained',len([n for n in graph.graph.node if n.op_type.startswith('Random')])==2)
        else:check(label+' parity inputs',len(graph.graph.input)==5 and not any(n.op_type.startswith('Random') for n in graph.graph.node))
    check(label+' ten parity cases',len(r['parity_cases'])==10)
    for i,case in enumerate(r['parity_cases']):
        check(f'{label} case {i} archive hash',sha(case['arrays'])==case['arrays_sha256'])
        with np.load(case['arrays'],allow_pickle=False) as data:
            a,b=data['pytorch'],data['onnx'];delta=a.astype(np.float64)-b.astype(np.float64)
            rms=np.sqrt(np.mean(a.astype(np.float64)**2));rmse=np.sqrt(np.mean(delta**2))
            nrmse=float(rmse/max(rms,1e-12));maximum=float(np.max(np.abs(delta)))
            check(f'{label} case {i} nonzero captured noise',np.std(data['noise_duration'])>0 and np.std(data['noise_acoustic'])>0)
            check(f'{label} case {i} numerical limits',a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and nrmse<=0.001 and maximum<=0.005)
            check(f'{label} case {i} report reproducible',abs(nrmse-case['nrmse'])<1e-12 and abs(maximum-case['max_abs_error'])<1e-12)
    check(label+' 3 native random cases',len(r['native_random_smoke'])==3 and all(c['finite'] for c in r['native_random_smoke']))
    target=HERE/label;target.mkdir(exist_ok=True)
    for filename in ['REPORT.json','checkpoint_hparams.json']:
        shutil.copyfile(folder/filename,target/filename)
    shutil.copyfile(root/(label+'_export.log'),target/'export.log')
    artifacts.append({'model':label,'epoch_zero_based':r['epoch'],'sample_rate':22050,'precision':'FP32',
        'checkpoint':r['checkpoint'],**r['graph'],'size_mib':r['graph']['bytes']/1024**2,
        'report_path':str(p),'report_sha256':sha(p),'source_manifest_sha256':r['source_manifest_sha256'],
        'input_contract':{'input':'int64 [B,L]','input_lengths':'int64 [B]','scales':'float32 [noise_scale,length_scale,noise_scale_w]'},
        'output_contract':'float32 [B,1,N]','engineering_validation':'passed; 10 matched-noise and 3 native-random cases',
        'max_nrmse':max(c['nrmse'] for c in r['parity_cases']),
        'max_abs_error':max(c['max_abs_error'] for c in r['parity_cases']),
        'ort_rng_check':r['ort_rng_check'],'historical_named_weight_comparison':r.get('historical_named_weight_comparison'),
        'ptq_artifact_created':False,'quality_evaluation_complete':False,'edge_benchmark_complete':False})
for item in json.loads((root/'SOURCE_MANIFEST.json').read_text()):
    check('source '+item['snapshot'],sha(root/item['snapshot'])==item['sha256'])
save(root/'REPORT_METADATA_CORRECTIONS.json',corrections)
handoff={'created_utc':datetime.now(timezone.utc).isoformat(),'q05_status':'complete_for_identified_new_FP32_artifacts_and_engineering_validation',
    'root_wsl':str(root),'artifacts':artifacts,
    'scope_limits':['No new PTQ or quality scores; prior scores must not be assigned to these graph hashes.',
        'Engineering cases are six length-stratified candidate-training utterances plus seed/length/batch variants, not a quality test.',
        'Piper uses archived Piper implementation and original published checkpoint; no Banhmi backbone substitution.',
        'Source snapshots identify this export, not historical training runtime code.',
        'Validation graphs with external noise are diagnostic only; use *_fp32.onnx for deployment/PTQ.',
        'Legacy tracing warnings are retained in logs; parity covers the recorded inputs, not all possible inputs.',
        'Original MRF graph remains unattributed; named weights differ from checkpoint 1386.'],
    'next_steps':['Q06: quantize these identified FP32 artifacts with accepted calibration/selection protocol.',
                  'Q08: score the exact final artifacts; Q07: benchmark Intel N150 and Raspberry Pi 5.']}
save(root/'FP32_HANDOFF.json',handoff)
verification={'verified_utc':datetime.now(timezone.utc).isoformat(),'passed':True,'checks':checks,'check_count':len(checks),
              'parity_cases':40,'native_random_cases':12,'metadata_label_corrections':corrections}
save(root/'FINAL_VERIFICATION.json',verification)
for filename in ['FP32_HANDOFF.json','FINAL_VERIFICATION.json','LIVE_EXPORTER_FIX.json','REPORT_METADATA_CORRECTIONS.json']:
    shutil.copyfile(root/filename,HERE/filename)
shutil.copyfile(root/'inputs/export_checks.json',HERE/'EXPORT_CHECK_INPUTS.json')
shutil.copyfile(root/'piper_extension_build.log',HERE/'piper_extension_build.log')
shutil.copyfile(root/'scripts/run_q05_model.py',HERE/'run_q05_model.executed.py')
shutil.copyfile(Path(__file__),root/'scripts/finalize_q05.py')
entries=[]
for p in sorted(root.rglob('*')):
    if not p.is_file() or p.name in ['SHA256SUMS','FILE_MANIFEST.json'] or '__pycache__' in p.parts:continue
    entries.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
save(root/'FILE_MANIFEST.json',{'files':entries})
(root/'SHA256SUMS').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in entries))
shutil.copyfile(root/'FILE_MANIFEST.json',HERE/'FILE_MANIFEST.json')
shutil.copyfile(root/'SHA256SUMS',HERE/'SHA256SUMS')
location.update(status='complete',file_count=len(entries),bytes=sum(r['bytes'] for r in entries),
                file_manifest_sha256=sha(root/'FILE_MANIFEST.json'),sha256sums_sha256=sha(root/'SHA256SUMS'))
save(HERE/'ARCHIVE_LOCATION.json',location)
print(json.dumps({'location':location,'checks':len(checks),'artifacts':[{'model':r['model'],'MiB':r['size_mib'],'max_abs_error':r['max_abs_error'],'max_nrmse':r['max_nrmse']} for r in artifacts]},indent=2))
