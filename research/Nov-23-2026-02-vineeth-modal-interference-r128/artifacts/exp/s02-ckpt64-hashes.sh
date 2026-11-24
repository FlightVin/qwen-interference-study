#!/usr/bin/env bash
# SHA-256 of every file uploaded to /data/<study>/ckpt64/ (owner §1: verify the hash of every checkpoint after upload).
#EXP gpu=none cpu=8 mem=8G time=01:00:00 env=base attempts=2

# HYPOTHESIS: not an experiment; each hash must equal the laptop manifest ~/qis-checkpoints/s01/manifest-ckpt.jsonl
# (ckpt.pt) and the local SHA-256 of the small files (compared on the laptop).

phase hash "test -f $MX_RESULTS/ckpt64_sha256.json" "
    python3 - <<PY
import hashlib, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(os.environ['PROJ_DATA']) / os.environ['MX_STUDY'] / 'ckpt64'
fs = sorted(p for p in R.rglob('*') if p.is_file())
def h(p):
    s = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            s.update(b)
    return str(p.relative_to(R)), p.stat().st_size, s.hexdigest()
with ThreadPoolExecutor(6) as ex:
    out = {k: {'size': n, 'sha256': d} for k, n, d in ex.map(h, fs)}
json.dump(out, open(os.environ['MX_RESULTS'] + '/ckpt64_sha256.json', 'w'), indent=1)
print(len(out), 'files')
PY
"
