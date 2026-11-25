#!/usr/bin/env bash
# SHA-256 of every file under /data/<study>/runs and /data/<study>/wandb (owner §1: delete Volume checkpoints only
# after the laptop copies are hash-verified). Compared on the laptop by reports/build/backup.py verify.
#EXP gpu=none cpu=8 mem=8G time=01:30:00 env=base attempts=2 after=s02-hx-rescue

# HYPOTHESIS: not an experiment; each hash must equal ~/qis-checkpoints/s02/manifest-runs.jsonl.

phase hash "test -f $MX_RESULTS/volume_sha256.json" "
    python3 - <<PY
import hashlib, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(os.environ['PROJ_DATA']) / os.environ['MX_STUDY']
fs = sorted(p for sub in ('runs', 'wandb') for p in (R / sub).rglob('*') if p.is_file())
def h(p):
    s = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            s.update(b)
    return str(p.relative_to(R)), p.stat().st_size, s.hexdigest()
with ThreadPoolExecutor(8) as ex:
    out = {k: {'size': n, 'sha256': d} for k, n, d in ex.map(h, fs)}
json.dump(out, open(os.environ['MX_RESULTS'] + '/volume_sha256.json', 'w'), indent=1)
print(len(out), 'files', round(sum(v['size'] for v in out.values()) / 1e9, 2), 'GB')
PY
"
