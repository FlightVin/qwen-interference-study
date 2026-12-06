#!/usr/bin/env python3
"""Write experiment recipes (artifacts/exp/<expid>.sh) from one template, so sharded and per-run recipes differ
only in their arguments. Usage:

  bin/mkrecipe.py screen --phase A --task math --roles train,heldout --nshards 8 [--part general] [--hours 8]
  bin/mkrecipe.py pilot  --phase A --task puzzle --roles dev --draws 16 --purpose levelpilot [--levels ...]
  bin/mkrecipe.py run    --phase A --rule adam --lr 2e-6 --cond HR --seed 0 [--tag main] [--rounds 64]
  bin/mkrecipe.py job    --name boi-A-select --gpus 0 --cmd 'python -m boi.select --phase A --results $AE_RESULTS'
"""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "artifacts" / "exp"
EXCLUDE = "babel-m5-32"   # bad nodes (cluster/CARD.md "Bad nodes")
ENV = ". research/Dec-06-2026-03-vineeth-babel-optimizer-interference/bin/boi-env.sh"


def write(expid, header, hyp, body):
    p = EXP / f"{expid}.sh"
    p.write_text(f"#!/usr/bin/env bash\n#EXP {header} exclude={EXCLUDE}\n# HYPOTHESIS: {hyp}\n{ENV}\n{body}\n")
    print(p.relative_to(ROOT))


def screen(a):
    for s in range(a.nshards):
        out = f"\\$PROJ_DATA/phase{a.phase}/screen/{a.task}"
        lv = f" --levels '{a.levels}'" if a.levels else ""
        wv = f" --wave {a.wave}" if a.wave else ""
        if a.wave:
            out = f"\\$PROJ_DATA/phase{a.phase}/screen/{a.task}/wave{a.wave}"
        if a.cand_file:
            out = f"\\$PROJ_DATA/phase{a.phase}/screen/{a.task}/{a.cand_file}"
            wv += f" --cand-file {a.cand_file}"
        body = (f'phase screen "test -f {out}/shard{s:03d}.done" "\n'
                f"  mkdir -p {out} && cd \\$STUDY_CODE && \\$PY -m boi.screen --phase {a.phase} --task {a.task} "
                f"--roles {a.roles} --mode screen --shard {s} --nshards {a.nshards} --out {out}{lv}{wv}\n"
                f'"\nphase summary "test -s \\$AE_RESULTS/summary.json" "\n'
                f"  cd \\$STUDY_CODE && \\$PY -m boi.summarize --dir {out} --shard {s} --out \\$AE_RESULTS/summary.json\n\"")
        tag = ('-w' + a.wave) if a.wave else (('-' + a.cand_file.split('_')[-1]) if a.cand_file else '')
        write(f"boi-{a.phase}-{a.task[:2]}scr{tag}-{s:02d}", f"gpus=1 cpus=10 time={a.hours:02d}:00:00 part={a.part} mem=96G",
              f"none -- phase {a.phase} {a.task} screening shard {s}/{a.nshards} (64 draws, stop at 6th success)", body)


def pilot(a):
    out = f"\\$PROJ_DATA/phase{a.phase}/pilot/{a.purpose}-{a.task}"
    lv = f" --levels '{a.levels}'" if a.levels else ""
    mt = f" --max-tokens {a.max_tokens}" if a.max_tokens else ""
    body = (f'phase pilot "test -f {out}/shard000.done" "\n'
            f"  mkdir -p {out} && cd \\$STUDY_CODE && \\$PY -m boi.screen --phase {a.phase} --task {a.task} --roles {a.roles} "
            f"--mode pilot --draws {a.draws} --purpose {a.purpose} --out {out}{lv}{mt}\n"
            f'"\nphase summary "test -s \\$AE_RESULTS/summary.json" "\n'
            f"  cd \\$STUDY_CODE && \\$PY -m boi.summarize --dir {out} --shard 0 --out \\$AE_RESULTS/summary.json --by-level\n\"")
    write(f"boi-{a.phase}-pilot-{a.purpose}-{a.task}", f"gpus=1 cpus=10 time={a.hours:02d}:00:00 part={a.part} mem=96G",
          f"none -- {a.purpose} pilot on development items ({a.task}, {a.draws} draws)", body)


def run(a):
    rid = f"{a.phase}-{a.rule}-{a.cond}-s{a.seed}" + (f"-{a.tag}" if a.tag else "")
    rd = f"\\$PROJ_DATA/phase{a.phase}/{'runs' if not a.tag.startswith('pilot') else 'pilots'}"
    extra = f" --opt-json '{a.opt_json}'" if a.opt_json else ""
    body = (f'phase train "test -f {rd}/{rid}/DONE.json" "\n'
            f"  cd \\$STUDY_CODE && rc=0; \\$PY -m boi.run --phase {a.phase} --rule {a.rule} --lr {a.lr} --cond {a.cond} "
            f"--seed {a.seed} --run-id {rid} --runs-dir {rd} --rounds {a.rounds} --ckpt-every {a.ckpt_every} "
            f"--resident {a.resident} --eval {a.eval}{extra} || rc=\\$?\n"
            f"  if [ \\$rc -eq 143 ]; then scontrol requeue \\$SLURM_JOB_ID; sleep 900; fi\n"
            f"  exit \\$rc\n"
            f'"\nphase distill "test -s \\$AE_RESULTS/rounds.jsonl" "\n'
            f"  cd \\$STUDY_CODE && \\$PY -m boi.distill --run {rd}/{rid} --out \\$AE_RESULTS\n\"")
    gt = f" constraint={a.constraint}" if a.constraint else ""
    write(f"boi-{rid}", f"gpus=1 cpus=10 time={a.hours:02d}:00:00 part={a.part} mem={a.mem}{gt}",
          f"{a.tag or 'primary'} run {rid}: {a.rule} lr={a.lr} cond={a.cond} seed={a.seed}", body)


def job(a):
    body = f'phase main "test -s \\$AE_RESULTS/{a.done}" "\n  cd \\$STUDY_CODE && {a.cmd}\n"'
    write(a.name, f"gpus={a.gpus} cpus={a.cpus} time={a.hours:02d}:00:00 part={a.part} mem={a.mem}", a.hyp, body)


ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="kind", required=True)
for name in ("screen", "pilot", "run", "job"):
    p = sp.add_parser(name)
    p.add_argument("--phase", default="A")
    p.add_argument("--part", default="general")
    p.add_argument("--hours", type=int, default=8)
    p.add_argument("--mem", default="96G")
    if name in ("screen", "pilot"):
        p.add_argument("--task", required=True)
        p.add_argument("--roles", required=True)
        p.add_argument("--levels", default=None)
    if name == "screen":
        p.add_argument("--nshards", type=int, required=True)
        p.add_argument("--wave", default=None)
        p.add_argument("--cand-file", default=None)
    if name == "pilot":
        p.add_argument("--draws", type=int, required=True)
        p.add_argument("--purpose", required=True)
        p.add_argument("--max-tokens", type=int, default=None)
    if name == "run":
        for k, t, d in (("rule", str, None), ("lr", str, None), ("cond", str, None), ("seed", int, None)):
            p.add_argument(f"--{k}", type=t, required=True)
        p.add_argument("--tag", default="")
        p.add_argument("--rounds", type=int, default=64)
        p.add_argument("--ckpt-every", type=int, default=4)
        p.add_argument("--resident", type=int, default=0)
        p.add_argument("--eval", type=int, default=1)
        p.add_argument("--opt-json", default="")
        p.add_argument("--constraint", default="L40S")   # one GPU type per phase: vLLM samples depend on kernels
    if name == "job":
        p.add_argument("--name", required=True)
        p.add_argument("--gpus", type=int, default=0)
        p.add_argument("--cpus", type=int, default=8)
        p.add_argument("--cmd", required=True)
        p.add_argument("--done", default="done.json")
        p.add_argument("--hyp", default="none -- utility job")
a = ap.parse_args()
{"screen": screen, "pilot": pilot, "run": run, "job": job}[a.kind](a)
