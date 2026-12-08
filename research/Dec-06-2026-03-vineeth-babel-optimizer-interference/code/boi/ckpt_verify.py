"""Read-only integrity check of rolling checkpoints after the 8 Dec Babel NFS incident.

For each run folder given, it verifies the committed checkpoint `ckpt/`:
  1. meta.json parses; its round and step t are reported.
  2. every *.pt file is a complete zip archive whose records all pass their CRC-32 (zipfile.testzip reads every byte);
  3. the saved weights reproduce the logged global weight norm at step t (steps.jsonl `w_norm`, computed after the
     update with fp64 accumulation) -- this also rules out an older complete file version replacing the committed one;
  4. informational: if the run logged the Adam second-moment sum (`v_sum` != 0) at step t, the sum of the saved
     optimizer `v` buffers is reported beside it (v_sum covers only tensors with H/R diagnostics, so it is not a gate).
It writes one JSON line per run and modifies nothing.
"""
import argparse
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import torch

_CH = 1 << 24


def sq(x) -> float:
    f = x.reshape(-1)
    return sum(float((f[a:a + _CH].double() ** 2).sum()) for a in range(0, f.numel(), _CH))


def tot(x) -> float:
    f = x.reshape(-1)
    return sum(float(f[a:a + _CH].double().sum()) for a in range(0, f.numel(), _CH))


def step_record(run: Path, t: int):
    rec = None
    p = run / "steps.jsonl"
    if not p.exists():
        return None
    with open(p) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("t") == t:
                rec = d
    return rec


def verify(run: Path) -> dict:
    out = {"run": run.name, "ok": False}
    d = run / "ckpt"
    try:
        meta = json.loads((d / "meta.json").read_text())
    except Exception as e:
        out["error"] = f"meta: {e!r}"
        return out
    out.update(round=meta.get("round"), t=meta.get("t"))
    files = sorted(p.name for p in d.glob("*.pt"))
    out["files"] = files
    crc = {}
    for f in files:
        t0 = time.time()
        try:
            with zipfile.ZipFile(d / f) as z:
                bad = z.testzip()
            crc[f] = "ok" if bad is None else f"BAD:{bad}"
        except Exception as e:
            crc[f] = f"ERR:{e!r}"
        crc[f + "_s"] = round(time.time() - t0)
    out["crc"] = crc
    crc_ok = all(v == "ok" for k, v in crc.items() if not k.endswith("_s"))
    rec = step_record(run, meta.get("t"))
    out["step_logged"] = rec is not None
    w_ok = None
    if crc_ok and rec is not None:
        w = torch.load(d / "weights.pt", map_location="cpu")
        wn = math.sqrt(sum(sq(v) for v in w.values()))
        del w
        out["w_norm_saved"], out["w_norm_logged"] = wn, rec.get("w_norm")
        if rec.get("w_norm"):
            out["w_rel_err"] = abs(wn - rec["w_norm"]) / rec["w_norm"]
            w_ok = out["w_rel_err"] < 1e-9
    out["w_ok"] = w_ok
    v_ok = None
    if crc_ok and rec is not None and rec.get("v_sum") and (d / "opt.pt").exists():
        o = torch.load(d / "opt.pt", map_location="cpu")
        vs = sum(tot(st["v"]) for st in o.values() if "v" in st)
        del o
        out["v_sum_saved"], out["v_sum_logged"] = vs, rec["v_sum"]
        out["v_rel_err"] = abs(vs - rec["v_sum"]) / abs(rec["v_sum"])
        v_ok = out["v_rel_err"] < 1e-6
    out["v_ok"] = v_ok
    out["ok"] = bool(crc_ok and w_ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w") as fh:
        for r in a.runs:
            res = verify(Path(a.runs_dir) / r)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    sys.exit(main())
