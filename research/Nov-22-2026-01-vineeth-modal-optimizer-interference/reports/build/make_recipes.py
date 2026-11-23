"""Write the training recipes artifacts/exp/s01-<arm>-s<seed>.sh (PROJECT.md section 7, "Rules for submitting").
Usage: python3 reports/build/make_recipes.py --time HH:MM:SS [--time12 HH:MM:SS] arm:seed [arm:seed ...]"""

import argparse
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "artifacts" / "exp"
CORE = {"h", "u", "usep"}
NEEDS = {"hyoked": "h-s{seed}-x64,u-s{seed}-x64", "hyoked2": "hyoked-s{seed}"}   # D20: hyoked runs 64 rounds
ROUNDS64 = {"hyoked", "hyoked2"}

HEAD = """#!/usr/bin/env bash
# Training run s01-{arm}-s{seed} (PROJECT.md section 6, arm `{arm}`).
#EXP gpu=A100-80GB cpu=8 mem=64G time={time} env=grpo_wb secrets=wandb attempts=8{after}

# HYPOTHESIS: see FAMILIES.md ({family}). The run follows section 4 except what section 6 lists for `{arm}`.

export PYTHONPATH="$PWD/src"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-{arm}-s{seed}"
"""

YOKE = """
phase yoke 'test -f $PROJ_DATA/$MX_STUDY/yoke/s01-{arm}-s{seed}.json' '
    mkdir -p $PROJ_DATA/$MX_STUDY/yoke
    python src/scripts/yoke.py --seed {seed} --out $PROJ_DATA/$MX_STUDY/yoke/s01-{arm}-s{seed}.json {correct}
    cp $PROJ_DATA/$MX_STUDY/yoke/s01-{arm}-s{seed}.json $MX_RESULTS/yoke.json
'
"""

TRAIN = """
phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm {arm} --seed {seed} {extra}
    python - <<PY
import json, os
rs = [json.loads(l)["round"] for l in open(os.environ["RUN"] + "/rounds.jsonl") if l.strip()]
assert rs == list(range(1, max(rs) + 1)), "rounds.jsonl does not hold each round exactly once"
print("rounds.jsonl: rounds 1 ..", max(rs), "exactly once")
PY
    cp $RUN/ckpt_log.jsonl $MX_RESULTS/ 2>/dev/null || true
    touch $MX_RUNDIR/train.ok
'
"""

CLEAN = """
phase cleanup 'test -f $MX_RUNDIR/clean.ok' '
    rm -f $RUN/ckpt.pt; echo "full checkpoint deleted (non-core arm, PROJECT.md section 9)"; touch $MX_RUNDIR/clean.ok
'
"""

FAM = {"h": "F-core", "u": "F-core", "usep": "F-core", "hyoked": "F-yoked", "hyoked2": "F-yoked", "uh": "F-hardpz",
       "uhsep": "F-hardpz", "phard": "F-hardpz", "peasy": "F-ref", "ub2": "F-memory", "hb2": "F-memory",
       "hevent": "F-event", "unoclip": "F-mech", "ualt": "F-mech", "hlr05": "F-dose", "hlr2": "F-dose"}


X64 = """#!/usr/bin/env bash
# Extension of s01-{arm}-s{seed} from round 48 to round 64 (owner, 2026-11-22; DECISIONS D19).
#EXP gpu=A100-80GB cpu=8 mem=64G time={time} env=grpo_wb secrets=wandb attempts=8 after=s01-{arm}-s{seed}

# HYPOTHESIS: the same run continued unchanged; success in rounds 49-64 is the second window of the success tests.

export PYTHONPATH="$PWD/src"
export RUN="$PROJ_DATA/$MX_STUDY/runs/s01-{arm}-s{seed}"

phase check 'test -f $MX_RUNDIR/check.ok' '
    test -f $RUN/ckpt.pt || {{ echo "no kept checkpoint in $RUN"; exit 1; }}
    python - <<PY
import os, torch
m = torch.load(os.environ["RUN"] + "/ckpt.pt", map_location="cpu", weights_only=False, mmap=True)["meta"]
print("kept checkpoint:", m)
assert m["round"] >= 48, m
PY
    touch $MX_RUNDIR/check.ok
'

phase train 'test -f $MX_RUNDIR/train.ok' '
    python src/scripts/train.py --arm {arm} --seed {seed} --rounds 64
    python - <<PY
import json, os
rs = [json.loads(l)["round"] for l in open(os.environ["RUN"] + "/rounds.jsonl") if l.strip()]
assert rs == list(range(1, 65)), "rounds.jsonl does not hold rounds 1-64 exactly once"
print("rounds.jsonl: rounds 1 .. 64 exactly once")
PY
    cp $RUN/eval_r*.json $RUN/ckpt_log.jsonl $MX_RESULTS/
    touch $MX_RUNDIR/train.ok
'
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--time12", default=None)
    ap.add_argument("--time64", default="01:30:00")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for spec in a.runs:
        if spec.endswith(":x64"):
            arm, seed, _ = spec.split(":")
            p = EXP / f"s01-{arm}-s{seed}-x64.sh"
            p.write_text(X64.format(arm=arm, seed=seed, time=a.time64))
            print("wrote", p.name)
            continue
        arm, seed = spec.split(":")
        short = arm in ("unoclip", "ualt")
        after = ""
        if arm in NEEDS:
            after = " after=" + ",".join("s01-" + x.format(seed=seed) for x in NEEDS[arm].split(","))
        txt = HEAD.format(arm=arm, seed=seed, time=(a.time12 if short and a.time12 else a.time), after=after, family=FAM[arm])
        extra = ""
        if arm.startswith("hyoked"):
            txt += YOKE.format(arm=arm, seed=seed, correct=("--correct" if arm == "hyoked2" else "") + " --rounds 64")
            extra = f"--rounds 64 --lr-mult-file $PROJ_DATA/$MX_STUDY/yoke/s01-{arm}-s{seed}.json"
        txt += TRAIN.format(arm=arm, seed=seed, extra=extra)
        if arm not in CORE and not short:
            txt += CLEAN
        if short:
            txt += CLEAN
        p = EXP / f"s01-{arm}-s{seed}.sh"
        p.write_text(txt)
        print("wrote", p.name)


if __name__ == "__main__":
    main()
