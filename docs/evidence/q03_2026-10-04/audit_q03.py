"""Q03: inspect archived config/checkpoint/log/split evidence without model execution."""
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PosixPath
import re
import sys

import torch
import yaml

OUT = Path(__file__).resolve().parent
Q01 = OUT.parent / 'q01_2026-10-04'
ROOT = Path(json.loads((Q01 / 'ARCHIVE_LOCATION.json').read_text())['archive_root_wsl'])
INDEX = {e['source']: e for e in json.loads((ROOT / 'FILE_MANIFEST.json').read_text())['files']}
USED = {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(source):
    info = INDEX[source]
    p = ROOT / info['archived_relative_path']
    data = p.read_bytes()
    assert sha(data) == info['sha256'], source
    USED[source] = {k: info[k] for k in ['source', 'archived_relative_path', 'sha256', 'source_mtime_utc', 'bytes']}
    return data.decode('utf-8', errors='replace')


def plain(x):
    if isinstance(x, torch.Tensor):
        return plain(x.item()) if x.numel() == 1 else {'shape': list(x.shape), 'dtype': str(x.dtype)}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x if x is None or isinstance(x, (int, float, str, bool)) else repr(x)


def convert_yaml(x):
    if isinstance(x, dict):
        return {k: convert_yaml(v) for k, v in x.items()}
    if isinstance(x, list):
        return [convert_yaml(v) for v in x]
    if x in ['null', '~', '']:
        return None
    if x in ['true', 'false']:
        return x == 'true'
    try:
        return ast.literal_eval(x)
    except Exception:
        return x


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


out = {'audit_utc': datetime.now(timezone.utc).isoformat(), 'archive_root_wsl': str(ROOT),
       'method': 'Restricted checkpoint metadata/state-schema inspection, archived source/log reads, and manifest set arithmetic. No model construction, inference, training, scoring, export or split reconstruction via model/RNG.',
       'checkpoints': {}, 'phases': {}, 'logs': {}, 'source_excerpts': {}}
prefixes = ['model_g.enc_p.', 'model_g.enc_q.', 'model_g.flow.', 'model_g.dp.', 'model_g.dec.',
            'model_d.', 'model_d_dur.', 'model_d_mrd.', 'model_g.f0_predictor.', 'model_g.emb_g.']
torch.serialization.add_safe_globals([PosixPath])
for rec in json.loads((Q01 / 'CHECKPOINT_METADATA.json').read_text()):
    label, source = rec['label'], rec['source']
    info = INDEX[source]
    USED[source] = {k: info[k] for k in ['source', 'archived_relative_path', 'sha256', 'source_mtime_utc', 'bytes']}
    ckpt = torch.load(ROOT / info['archived_relative_path'], map_location='cpu', weights_only=True, mmap=True)
    state = ckpt['state_dict']
    modules = {}
    for prefix in prefixes:
        schema = {k[len(prefix):]: list(v.shape) for k, v in state.items() if k.startswith(prefix)}
        modules[prefix] = {'entries': len(schema), 'state_elements_not_inference_parameter_count': sum(math.prod(v) for v in schema.values()),
                           'schema_sha256': sha(json.dumps(schema, sort_keys=True).encode()), 'schema': schema}
    decoder_dw = {k: list(v.shape) for k, v in state.items() if k.startswith('model_g.dec.mb_blocks.') and k.endswith('.dw.weight_v')}
    decoder_pw = {k: list(v.shape) for k, v in state.items() if k.startswith('model_g.dec.mb_blocks.') and k.endswith('.pw_expand.weight_v')}
    opt_groups = []
    for optimizer in ckpt.get('optimizer_states', []):
        opt_groups.append([{**{k: plain(v) for k, v in group.items() if k != 'params'}, 'parameter_entries': len(group.get('params', []))} for group in optimizer['param_groups']])
    out['checkpoints'][label] = {
        'source': source, 'sha256': info['sha256'], 'source_mtime_utc_not_training_timestamp': info['source_mtime_utc'],
        'epoch': ckpt.get('epoch'), 'global_step': ckpt.get('global_step'), 'lightning_version': ckpt.get('pytorch-lightning_version'),
        'hparams': plain(ckpt['hyper_parameters']), 'callbacks': plain(ckpt.get('callbacks', {})),
        'optimizer_groups': opt_groups, 'lr_schedulers': plain(ckpt.get('lr_schedulers', [])),
        'loops': plain(ckpt.get('loops', {})), 'modules': modules,
        'decoder_depthwise_shapes': decoder_dw, 'decoder_expansion_shapes': decoder_pw,
        'flow_attention_state_entries': [k for k in state if k.startswith('model_g.flow.') and '.attn.' in k],
        'decoder_snake_parameter_entries': [k for k in state if k.startswith('model_g.dec.') and k.endswith(('.alpha', '.beta'))],
    }
    print('CHECKPOINT', label, ckpt.get('epoch'), 'callbacks', list(ckpt.get('callbacks', {})), flush=True)
    del state, ckpt

for label, directory in [('baseline', 'baseline_v2_noclip'), ('mrf', 'mrf_111_run_500ep'), ('seq', 'seq111_final')]:
    phases = []
    for source in sorted(INDEX):
        if source.startswith('/home/capstone/' + directory + '/lightning_logs/') and source.endswith('/hparams.yaml'):
            phases.append({'source': source, 'hparams': convert_yaml(yaml.load(read(source), Loader=yaml.BaseLoader))})
    out['phases'][label] = phases

log_groups = {
    'baseline': ['/home/capstone/baseline_v2_noclip/train.log'],
    'mrf': ['/tmp/mrf_111_train.log', '/tmp/mrf_111_resume_1000.log', '/tmp/mrf_111_resume_1500.log'],
    'seq': ['/tmp/seq111_final.log', '/tmp/seq111_final_resume2.log', '/tmp/seq111_final_resume3.log'],
}
key_log = re.compile(r'Namespace\(|Applying overrides|Restoring states|Restored all|Loaded canonical|Starting with|Using bfloat16|LOCAL_RANK|stopped:|dirpath has changed|best_model_score|save_top_k|Train/val/test|train=|validation=|test=')
for label, paths in log_groups.items():
    out['logs'][label] = []
    for source in paths:
        lines = read(source).splitlines()
        hits = [{'logical_line': i, 'text': l} for i, l in enumerate(lines, 1) if key_log.search(l)]
        epoch_lines = [(i, line, int(m.group(1))) for i, line in enumerate(lines, 1) for m in [re.search(r'Epoch\s+(\d+)(?=[:, ])', line)] if m]
        epochs = [item[2] for item in epoch_lines]
        nonfinite = [{'logical_line': i, 'text': l[:1200]} for i, l in enumerate(lines, 1) if re.search(r'(?:loss[\w_]*|val_loss_mel)\s*[=:]\s*(?:nan|inf)', l, re.I)]
        skipped = [{'logical_line': i, 'text': l} for i, l in enumerate(lines, 1) if 'Discarded optimizer step' in l]
        out['logs'][label].append({'source': source, 'hits': hits,
                                  'observed_epoch_min': min(epochs) if epochs else None, 'observed_epoch_max': max(epochs) if epochs else None,
                                  'first_observed_epoch': epochs[0] if epochs else None, 'last_observed_epoch': epochs[-1] if epochs else None,
                                  'epoch_boundary_examples': [{'logical_line': i, 'text': line} for i, line, epoch in (epoch_lines[:2] + epoch_lines[-2:])],
                                  'nonfinite_loss_text_hits': len(nonfinite), 'nonfinite_examples': nonfinite[:3] + nonfinite[-3:],
                                  'discarded_optimizer_step_log_lines': skipped,
                                  'log_count_note': 'Log lines may duplicate across DDP ranks. Absence of a warning does not prove absence of a numerical issue.'})

core = '/home/capstone/BanhmiTTS/'
code_ranges = {
    core + 'banhmi_train/train.py': [(65, 105), (109, 155), (168, 215)],
    core + 'banhmi_train/vits/training.py': [(178, 220), (241, 300), (375, 409), (496, 588), (619, 658), (697, 728)],
    core + 'banhmi_train/vits/modules/generator.py': [(18, 166)],
    core + 'banhmi_train/vits/modules/flow_block.py': [(32, 145)],
    core + 'banhmi_train/vits/utils/normalization.py': [(1, 155)],
    core + 'banhmi_train/vits/utils/resblocks.py': [(107, 169)],
}
for source, ranges in code_ranges.items():
    lines = read(source).splitlines()
    out['source_excerpts'][source] = [{'line': i + 1, 'text': lines[i]} for a, b in ranges for i in range(a - 1, min(b, len(lines)))]
for source in sorted(INDEX):
    if source.endswith(('/configs/default.yaml', '/configs/banhmi_mrf.yaml', '/configs/banhmi_mb_sequential_111.yaml')) or (source.endswith('.sh') and any(k in source for k in ['launch_baseline_v2_noclip', 'resume_baseline_v2_withclip'])):
        out['source_excerpts'][source] = [{'line': i, 'text': l} for i, l in enumerate(read(source).splitlines(), 1)]
    if source.endswith(('/piper_train/vits/lightning.py', '/piper_train/vits/models.py', '/piper_train/__main__.py')):
        lines = read(source).splitlines()
        terms = re.compile(r'random_split|validation_split|max_phoneme_ids|seed_everything|ModelCheckpoint|monitor=|save_top_k|every_n_epochs|filename=|leaky_relu\(x\)|class Generator|AdamW|ExponentialLR')
        selected = set()
        for i, line in enumerate(lines):
            if terms.search(line):
                selected.update(range(max(0, i - 3), min(len(lines), i + 7)))
        out['source_excerpts'][source] = [{'line': i + 1, 'text': lines[i]} for i in sorted(selected)]

data_root = '/home/capstone/BanhmiTTS/training_output/ljspeech/medium/'
dataset = [json.loads(l) for l in read(data_root + 'dataset.jsonl').splitlines() if l.strip()]
split = json.loads(read(data_root + 'canonical_split.json'))
splits = {k: v for k, v in split.items() if k in ['train', 'val', 'test']}
all_paths = [r['audio_norm_path'] for r in dataset]
sets = {k: set(v) for k, v in splits.items()}
test_manifests = {}
for name in ['baseline', 'mrf']:
    source = '/tmp/eval_true_testset_500_' + name + '.json'
    data = json.loads(read(source))
    paths = [r['audio_norm_path'] for r in data]
    test_manifests[name] = {'source': source, 'count': len(data), 'unique_audio_paths': len(set(paths)),
                            'membership_in_current_canonical': {k: len(set(paths) & s) for k, s in sets.items()},
                            'same_path_order_as_current_canonical_test': paths == splits['test'],
                            'id_list': [Path(p).name for p in paths], 'paths': paths}
for source in ['/tmp/build_mrf_testset.py', '/tmp/compare_mrf_split.py', '/tmp/compare_mrf_split_v2.py', '/tmp/extract_canonical_split.py', '/home/capstone/scripts/check_split_baseline.py']:
    if source in INDEX:
        out['source_excerpts'][source] = [{'line': i, 'text': l} for i, l in enumerate(read(source).splitlines(), 1)]
out['split_audit'] = {
    'dataset_count': len(dataset), 'dataset_unique_audio_paths': len(set(all_paths)),
    'current_canonical_source': data_root + 'canonical_split.json',
    'canonical_metadata_non_list': {k: v for k, v in split.items() if not isinstance(v, list)},
    'partition_counts': {k: len(v) for k, v in splits.items()}, 'partition_unique_counts': {k: len(v) for k, v in sets.items()},
    'pairwise_intersections': {a + '/' + b: len(sets[a] & sets[b]) for a in sets for b in sets if a < b},
    'paths_missing_from_dataset': sorted(set.union(*sets.values()) - set(all_paths)),
    'dataset_paths_missing_from_split': sorted(set(all_paths) - set.union(*sets.values())),
    'test_manifests': test_manifests,
    'baseline_mrf_test_intersection': len(set(test_manifests['baseline']['paths']) & set(test_manifests['mrf']['paths'])),
    'limitation': 'Current canonical IDs and reconstruction scripts do not establish historical IDs or run-time hashes for earlier runs. No checkpoint/model was instantiated to regenerate a split.',
}
out['backbone_schema_comparison'] = {}
for prefix in ['model_g.enc_p.', 'model_g.enc_q.', 'model_g.flow.', 'model_g.dp.']:
    hashes = {m: out['checkpoints'][m]['modules'][prefix]['schema_sha256'] for m in ['baseline', 'mrf', 'seq', 'piper']}
    out['backbone_schema_comparison'][prefix] = {'hashes': hashes, 'three_banhmi_schemas_equal': len(set(hashes[m] for m in ['baseline', 'mrf', 'seq'])) == 1,
                                               'scope': 'State-key/shape equality only; not equality of weights or full execution/training semantics.'}
out['sources'] = USED
OUT.mkdir(parents=True, exist_ok=True)
write('Q03_EVIDENCE.json', out)
print(json.dumps({'phases': {k: len(v) for k, v in out['phases'].items()},
                  'schemas_equal': {k: v['three_banhmi_schemas_equal'] for k, v in out['backbone_schema_comparison'].items()},
                  'split_counts': out['split_audit']['partition_counts'],
                  'test_intersection': out['split_audit']['baseline_mrf_test_intersection'],
                  'verified_source_files': len(USED)}, indent=2), flush=True)
