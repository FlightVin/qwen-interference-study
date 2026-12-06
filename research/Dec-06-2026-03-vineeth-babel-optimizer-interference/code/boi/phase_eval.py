"""Round-0 evaluation of the original weights, shared by every run of a phase (GPU).

Same sets, prompts, seeds (purpose 'eval') and draws as the in-run evaluations of boi.run, so baseline and
checkpoint numbers are paired by draw. Also evaluates the common panel (baseline side of the panel comparison).

python -m boi.phase_eval --phase A --out $PROJ_DATA/phaseA/eval_baseline.json
"""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

from boi.common import PHASES, PROJ_DATA, load_json, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    from boi.engine import Engine
    from boi.run import evaluate
    ph = PHASES[a.phase]
    sel = PROJ_DATA / f"phase{a.phase}" / "selected"
    sets = {n: load_json(sel / f"{n}.json")["items"] for n in ("math_heldout", "puzzle_heldout", "math_panel", "puzzle_panel")}
    eng = Engine(ph)
    pool = ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn"))
    t0 = time.time()
    ev = evaluate(eng, pool, a.phase, sets, ph.thinking)
    res = {"round": 0, "t": 0, "sets": ev, "seconds": time.time() - t0, "effective": eng.effective_config()}
    save_json(a.out, res)
    if a.results:
        save_json(f"{a.results}/eval_baseline.json", res)
    print({k: v["pass1"] for k, v in ev.items()})


if __name__ == "__main__":
    main()
