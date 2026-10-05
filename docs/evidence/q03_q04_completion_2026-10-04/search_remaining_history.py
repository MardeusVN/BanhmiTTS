"""Read-only bounded search for surviving historical checkpoints/source archives."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

OUT = Path(__file__).resolve().parent
roots = ['/home/capstone', '/home/dev', '/tmp']
excluded = {'.cache', '.git', 'node_modules', 'site-packages', '__pycache__', 'env', '.venv', 'venv',
            'miniconda3', 'anaconda3', 'miniforge3', '.vscode-server', '.local', 'cache', 'paper_evidence'}
matches, errors, pruned = [], [], []
count = 0
for root in roots:
    for current, dirs, files in os.walk(root, followlinks=False, onerror=lambda e: errors.append(str(e))):
        keep = []
        for name in dirs:
            p = Path(current) / name
            if name in excluded or p.is_symlink():
                pruned.append(str(p))
            else:
                keep.append(name)
        dirs[:] = keep
        for name in files:
            count += 1
            if name == 'last.ckpt' or re.search(r'(?:epoch[=_-]?|ep[=_-]?)(?:89|870)(?:\D|$)', name, re.I):
                p = Path(current) / name
                try:
                    st = p.stat()
                    matches.append({'path':str(p),'bytes':st.st_size,'mtime_utc':datetime.fromtimestamp(st.st_mtime,timezone.utc).isoformat(),
                        'historical_content_identity_established':False})
                except OSError as e: errors.append(str(e))
result = {'observed_utc':datetime.now(timezone.utc).isoformat(),'method':__doc__,'roots':roots,'filenames_examined':count,
          'excluded_directory_names':sorted(excluded),'pruned_paths':pruned,'matches':matches,'errors':errors,
          'limits':'Filename scan of named roots, no symlink traversal, cloud/other machines not searched; current last.ckpt does not identify earlier contents.'}
(OUT/'WSL_CHECKPOINT_SEARCH.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'filenames_examined':count,'matches':matches,'errors':errors},indent=2))
