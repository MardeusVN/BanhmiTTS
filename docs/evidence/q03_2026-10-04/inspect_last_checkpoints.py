"""Read current final rolling-checkpoint metadata; do not change Q01 archive."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PosixPath
import torch

OUT = Path(__file__).resolve().parent
torch.serialization.add_safe_globals([PosixPath])


def plain(x):
    if isinstance(x, torch.Tensor):
        return x.item() if x.numel() == 1 else {'shape': list(x.shape)}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    return x


results = []
for model, directory in [('baseline', 'baseline_v2_noclip'), ('mrf', 'mrf_111_run_500ep'), ('seq', 'seq111_final')]:
    path = Path('/home/capstone') / directory / 'checkpoints/last.ckpt'
    record = {'model': model, 'source': str(path), 'observed_utc': datetime.now(timezone.utc).isoformat()}
    if not path.is_file():
        record['exists'] = False
        results.append(record)
        continue
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    data = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    record.update({'exists': True, 'sha256': h.hexdigest(), 'bytes': before.st_size,
                   'mtime_utc': datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
                   'epoch': data.get('epoch'), 'global_step': data.get('global_step'),
                   'callbacks': plain(data.get('callbacks', {})), 'loops': plain(data.get('loops', {})),
                   'hparams': plain(data.get('hyper_parameters', {})),
                   'note': 'Current rolling last.ckpt, inspected only. This does not identify the bytes of last.ckpt used in earlier resumes.'})
    results.append(record)
    print(model, record['epoch'], record['global_step'],
          [(x.get('best_model_path'),x.get('best_model_score')) for x in record['callbacks'].values()], flush=True)
    del data
(OUT / 'FINAL_RUN_CALLBACKS.json').write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
