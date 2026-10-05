"""Recover project source text and matched tool outcomes from existing local history.

Never executes recovered commands/code. Stores only project-related source and
records; does not copy entire conversations. Text hashes are UTF-8 hashes of
recovered text, not proof of original on-disk line endings or Linux run-time bytes.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

OUT = Path(__file__).resolve().parent
BASE = Path('C:/Users/duyng/.claude')
PROJECT = BASE / 'projects/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project'
RUN_NAMES = ('baseline_v2_noclip', 'mrf_111_run_500ep', 'seq111_final')
OBJECTS = OUT / 'recovered_source'
OBJECTS.mkdir(parents=True, exist_ok=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def relpath(value):
    value = str(value).replace('\\', '/')
    at = value.lower().find('banhmitts/banhmi_train/')
    return value[at:] if at >= 0 and value.endswith('.py') else None


def save_text(text):
    data = text.encode('utf-8')
    h = sha(data)
    path = OBJECTS / (h + '.py')
    if not path.exists():
        path.write_bytes(data)
    return {'sha256_utf8_text': h, 'path': path.relative_to(OUT).as_posix(), 'bytes': len(data)}


uses, results, backups, session_records, observations = {}, {}, [], [], []
for session in sorted(PROJECT.glob('*.jsonl')):
    raw = session.read_bytes()
    session_records.append({'path': str(session), 'bytes': len(raw), 'sha256_at_observation': sha(raw)})
    for ln, line in enumerate(raw.decode('utf-8', errors='replace').splitlines(), 1):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get('type') == 'file-history-snapshot':
            s = e.get('snapshot', {})
            entries = s.get('trackedFileBackups', {})
        elif e.get('type') == 'file-history-delta':
            entries = {e.get('trackingPath', ''): e.get('backup', {})}
        else:
            entries = {}
        for path, info in entries.items():
            rel = relpath(path)
            filename = info.get('backupFileName')
            if rel and filename:
                backup = BASE / 'file-history' / session.stem / filename
                key = (str(backup), rel)
                if any((b['source'], b['project_file']) == key for b in backups):
                    continue
                record = {'source': str(backup), 'project_file': rel, 'backup_metadata': info,
                          'session': session.name, 'line': ln, 'exists': backup.is_file()}
                if backup.is_file():
                    data = backup.read_bytes()
                    record['sha256_actual_backup_bytes'] = sha(data)
                    record['text'] = save_text(data.decode('utf-8'))
                backups.append(record)
        msg = e.get('message') or {}
        parts = msg.get('content') if isinstance(msg, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get('type') == 'tool_use':
                uses[part['id']] = {'timestamp': e.get('timestamp'), 'session': session.name, 'line': ln,
                                    'uuid': e.get('uuid'), 'name': part.get('name'), 'input': part.get('input', {})}
            elif part.get('type') == 'tool_result':
                results[part.get('tool_use_id')] = {'timestamp': e.get('timestamp'), 'session': session.name,
                    'line': ln, 'uuid': e.get('uuid'), 'is_error': bool(part.get('is_error', False)),
                    'content': part.get('content'), 'structured_result': e.get('toolUseResult')}

states, edits, commands, unhandled = {}, [], [], []
for tid, use in sorted(uses.items(), key=lambda pair: pair[1]['timestamp'] or ''):
    inp, name, ts = use['input'], use['name'], use['timestamp']
    result = results.get(tid)
    if not ts or not ('2026-07-01' <= ts < '2026-10-02'):
        continue
    if name in ('Edit', 'Write', 'MultiEdit'):
        rel = relpath(inp.get('file_path', ''))
        if not rel:
            continue
        rec = {'tool_use_id': tid, 'timestamp': ts, 'project_file': rel, 'tool': name,
               'session': use['session'], 'use_line': use['line'], 'input': inp,
               'result': result, 'pre_text': None, 'post_text': None}
        if not result or result['is_error']:
            rec['recovery_status'] = 'missing_or_error_result'
            edits.append(rec)
            continue
        structured = result.get('structured_result')
        original = structured.get('originalFile') if isinstance(structured, dict) else None
        key = rel.lower()
        source_kind = 'originalFile_from_tool_result'
        if not isinstance(original, str):
            nearby = [b for b in backups if b['exists'] and b['project_file'].lower() == key
                      and ts <= b['backup_metadata'].get('backupTime', '') <= (result.get('timestamp') or ts)]
            if len(nearby) == 1:
                original = (OUT / nearby[0]['text']['path']).read_text(encoding='utf-8')
                source_kind = 'file_history_backup_created_during_this_tool_call'
                rec['backup_source'] = nearby[0]['source']
                rec['backup_time'] = nearby[0]['backup_metadata']['backupTime']
                if key in states:
                    rec['prior_replay_equals_call_backup'] = states[key] == original
            else:
                original = states.get(key)
                source_kind = 'replay_from_prior_recovered_state'
        if name == 'Write':
            post = inp.get('content')
            source_kind = 'full_Write_input_with_non_error_result'
        elif isinstance(original, str):
            rec['pre_text'] = save_text(original)
            operations = inp.get('edits', []) if name == 'MultiEdit' else [inp]
            post = original
            for op in operations:
                old, new = op.get('old_string'), op.get('new_string')
                if not isinstance(old, str) or not old or old not in post:
                    post = None
                    break
                if not op.get('replace_all') and post.count(old) != 1:
                    post = None
                    break
                post = post.replace(old, new, -1 if op.get('replace_all') else 1)
        else:
            post = None
        if isinstance(post, str):
            rec['post_text'] = save_text(post)
            rec['recovery_status'] = source_kind
            if key in states and isinstance(structured, dict) and isinstance(structured.get('originalFile'), str):
                rec['prior_replay_equals_next_original'] = states[key] == structured['originalFile']
            states[key] = post
        else:
            rec['recovery_status'] = 'full_text_unavailable_or_patch_did_not_match'
            states.pop(key, None)
            unhandled.append({'tool_use_id': tid, 'timestamp': ts, 'project_file': rel})
        # Do not duplicate full original text in JSON; recoverable text lives in hash objects.
        if isinstance(structured, dict) and isinstance(structured.get('originalFile'), str):
            rec['result'] = {**result, 'structured_result': {k:v for k,v in structured.items() if k != 'originalFile'}}
        edits.append(rec)
    elif name in ('Bash', 'PowerShell'):
        command = inp.get('command', '')
        project_related = ('banhmi_train' in command or any(n in command for n in RUN_NAMES))
        interesting = re.search(r'\b(cp|rsync|tee|sed|mv|git|nohup|setsid)\b|python.*(?:write|train)|launch_|resume_|\.write_text\(|\.write_bytes\(', command)
        if project_related and interesting:
            commands.append({'tool_use_id': tid, **use, 'result': result})

phase_times = {
    'baseline_v0': '2026-08-26T17:44:31', 'baseline_v1': '2026-08-27T03:59:42',
    'baseline_v2': '2026-08-31T21:08:00', 'mrf_v0': '2026-09-10T18:42:04',
    'mrf_v1': '2026-09-12T21:03:19', 'mrf_v2': '2026-09-16T03:22:15',
    'seq_v0': '2026-09-23T16:56:02', 'seq_v1': '2026-09-28T12:44:07',
    'seq_v2': '2026-09-29T15:33:25',
}
phase_candidates = {}
for phase, stamp in phase_times.items():
    candidates = {}
    for edit in edits:
        if edit['timestamp'][:19] > stamp:
            continue
        candidates[edit['project_file']] = {'edit_timestamp': edit['timestamp'], 'tool_use_id': edit['tool_use_id'],
            'post_text': edit['post_text'], 'recovery_status': edit['recovery_status']}
    phase_candidates[phase] = {'launch_time_utc': stamp + 'Z', 'last_observed_editor_state': candidates,
                               'linux_runtime_identity_verified': False}

output = {'observed_utc': datetime.now(timezone.utc).isoformat(), 'method': __doc__,
          'sessions': session_records, 'backup_records': backups, 'edits': edits,
          'commands_with_results': commands, 'unrecovered_edits': unhandled,
          'phase_source_candidates': phase_candidates,
          'limits': ['Tool outcomes do not prove that every later Linux run used these bytes.',
                     'Commands are evidence only and were never executed by this recovery script.',
                     'No complete guarantee of changes outside captured sessions.',
                     'Replayed text hashes do not establish original file encoding/line endings.']}
(OUT / 'SOURCE_HISTORY_RECOVERY.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
summary = {'backups':len(backups),'existing_backups':sum(r['exists'] for r in backups),'edits':len(edits),
           'full_post_texts':sum(bool(r['post_text']) for r in edits),'unrecovered':len(unhandled),
           'commands_with_result':sum(r['result'] is not None for r in commands),'commands_total':len(commands),
           'replay_disagreements':[{'timestamp':r['timestamp'],'file':r['project_file']} for r in edits if r.get('prior_replay_equals_next_original') is False],
           'phase_recovered_file_counts': {p:sum(x['post_text'] is not None for x in v['last_observed_editor_state'].values()) for p,v in phase_candidates.items()}}
print(json.dumps(summary,indent=2))
