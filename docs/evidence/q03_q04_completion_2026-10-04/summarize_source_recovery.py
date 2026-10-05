"""Summarize recovered source, independently verify text objects, inspect tar safely.

Only parses/hashes source text; does not import or execute recovered project code.
"""
import ast
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import tarfile

OUT = Path(__file__).resolve().parent
history = json.loads((OUT/'SOURCE_HISTORY_RECOVERY.json').read_text('utf-8'))
sha = lambda b: hashlib.sha256(b).hexdigest()
objects = {}
for edit in history['edits']:
    for key in ['pre_text','post_text']:
        obj = edit.get(key)
        if obj: objects[obj['path']] = obj
for item in history['backup_records']:
    if item.get('text'): objects[item['text']['path']] = item['text']
parse_errors = []
for name, obj in objects.items():
    data = (OUT/name).read_bytes()
    assert sha(data) == obj['sha256_utf8_text'] and len(data) == obj['bytes'], name
    try: ast.parse(data.decode('utf-8'))
    except SyntaxError as e: parse_errors.append({'path':name,'error':str(e)})

core = ['banhmi_train/train.py','banhmi_train/vits/training.py',
        'banhmi_train/vits/modules/synthesizer.py','banhmi_train/vits/modules/generator.py',
        'banhmi_train/vits/modules/duration_predictor.py','banhmi_train/vits/utils/flows.py']
phase_records = {}
for name, phase in history['phase_source_candidates'].items():
    sources = {file: state for file,state in phase['last_observed_editor_state'].items()
               if file.removeprefix('BanhmiTTS/') in core}
    phase_records[name] = {'launch_utc':phase['launch_time_utc'],'core_editor_candidates':sources,
                          'linux_runtime_identity_verified':False}

diff_records = []
for first, second, files in [
    ('baseline_v0','baseline_v2',['banhmi_train/vits/utils/flows.py','banhmi_train/vits/modules/synthesizer.py']),
    ('baseline_v2','mrf_v0',['banhmi_train/vits/training.py']),
    ('mrf_v0','seq_v0',['banhmi_train/vits/training.py'])]:
    for file in files:
        f = 'BanhmiTTS/' + file
        a,b = [history['phase_source_candidates'][p]['last_observed_editor_state'][f]['post_text'] for p in [first,second]]
        delta = ''.join(difflib.unified_diff((OUT/a['path']).read_text('utf-8').splitlines(True),
                    (OUT/b['path']).read_text('utf-8').splitlines(True),fromfile=first+'/'+file,tofile=second+'/'+file))
        dest = OUT/'source_diffs'/f'{first}_to_{second}_{Path(file).name}.diff'
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(delta,encoding='utf-8')
        diff_records.append({'path':dest.relative_to(OUT).as_posix(),'sha256':sha(dest.read_bytes())})

selected_ids = ['toolu_0185ipttmqixAokUB5hUa5XM','toolu_01RLaK8UMQ3QG6agkYYEFnAL',
                'toolu_01JQ1wXDmoQa5LoMqZ5HnQpF','toolu_01CzDrTdi2eDe4XQqkV2mY6m','toolu_01Q2ipkj8YSSEt6zMrKSuP93']
matched = [r for r in history['commands_with_results'] if r['tool_use_id'] in selected_ids]
assert len(matched) == len(selected_ids)

archives = []
search = json.loads((OUT/'WINDOWS_CHECKPOINT_SEARCH.json').read_text('utf-8'))
# Explicit named archive found in the bounded search; no extraction or execution.
archive = Path('C:/Users/duyng/AppData/Local/Temp/claude/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project/e735f766-5eed-4505-86cd-77ec3a53ef24/scratchpad/banhmi_head.tar')
if archive.is_file():
    entries = []
    with tarfile.open(archive,'r:*') as stream:
        for member in stream:
            item = {'name':member.name,'size':member.size,'mtime':member.mtime,'type':member.type.decode('ascii',errors='replace')}
            if member.isfile() and member.name.endswith(('.py','.yaml','.json')) and member.size < 2_000_000:
                data = stream.extractfile(member).read()
                item['sha256'] = sha(data)
                if member.name.endswith('.py'):
                    obj = OUT/'archive_source'/ (sha(data)+'.py')
                    obj.parent.mkdir(exist_ok=True)
                    obj.write_bytes(data)
                    item['saved_as'] = obj.relative_to(OUT).as_posix()
            entries.append(item)
    archives.append({'source':str(archive),'sha256':sha(archive.read_bytes()),'members':entries,
                     'run_time_identity_verified':False})

summary = {'created_utc':datetime.now(timezone.utc).isoformat(),'source_index_sha256':sha((OUT/'SOURCE_HISTORY_RECOVERY.json').read_bytes()),
    'session_count':len(history['sessions']),'scope':'Four top-level captured sessions only; no claim to cover all activity or subagent histories.',
    'edit_count':len(history['edits']),'recovered_post_edit_count':sum(bool(e['post_text']) for e in history['edits']),
    'missing_or_error_results':[{'tool_use_id':e['tool_use_id'],'timestamp':e['timestamp'],'file':e['project_file']} for e in history['edits'] if e['recovery_status']=='missing_or_error_result'],
    'unrecovered_successful_edits':history['unrecovered_edits'],'verified_text_objects':len(objects),'parse_errors':parse_errors,
    'replay_disagreements':[e['tool_use_id'] for e in history['edits'] if e.get('prior_replay_equals_next_original') is False or e.get('prior_replay_equals_call_backup') is False],
    'command_count':len(history['commands_with_results']),'matched_command_result_count':sum(bool(c.get('result')) for c in history['commands_with_results']),
    'selected_sync_outcomes':matched,'phase_source_candidates':phase_records,'diffs':diff_records,'archives':archives,
    'user_information':{'date_local':'2026-10-04','quote':'hầu như chắc đã được ghi đè vào last của nó rồi thì phải',
        'interpretation':'User considers overwriting likely; no confirmation that all copies are lost or that best-epoch files were overwritten.',
        'resume_hash_recovery_status':'Unavailable in checked locations; cannot derive historical bytes from current last.ckpt.'},
    'limits':history['limits']}
(OUT/'SOURCE_RECOVERY_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:summary[k] for k in ['session_count','edit_count','recovered_post_edit_count','verified_text_objects','parse_errors','replay_disagreements','command_count']},indent=2))
print('archive members:',[(a['source'],len(a['members']),[m['name'] for m in a['members'] if m['name'].endswith('.ckpt')]) for a in archives])
