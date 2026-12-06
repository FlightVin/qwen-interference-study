# DECISIONS — dated decisions with their reasons

## 2026-12-06 — storage deletion target is absent; nothing deleted
The mandate authorises one deletion of `/data/user_data/arnav/deep_rl_project/data`. Job `boi-storage-inspect`
(11418627, node babel-n5-24, as `vineethb`) found that `/data/user_data/arnav` does not exist on the verified
autofs mount `/data/user_data` (`/etc/auto.usrdata_lookup`). `getent passwd arnav` returns no account. The closest
account is `arnavgoe`; that is a different path, so it is out of scope and untouched. Recorded as "already absent on
the verified mount". No deletion was run; the deletion will not be retried or widened.
Follow-up (job `boi-storage-inspect2`, 11418692): the phase-2 data tree that older records place at
`/data/user_data/vineethb/arnav/deep_rl_project` is also absent on the verified NFS mount
(`nas5:/srv/nfs/data/user_data/vineethb`, 500 GB, 183 GB used before this study). Its small dataset files survive
on the laptop (`../babel-export/data/final/`, SHA-256 matching study 01 records); the ids and roles this study needs
are copied to `data/historical/historical.json`. **Storage operation status: complete — target already absent;
0 bytes reclaimed.**

## 2026-12-06 — harness and compute choices
- Use the Slurm harness only; spend no Modal credits (mandate §1, §3).
- `AE_BRANCH=babel-optimizer-interference`; the study registers on `main` through `research/README.md` only.
- Pools: measured choice per experiment; both `general/normal` (8 GPU) and `preempt/preempt_qos` (24 GPU).

## 2026-12-06 — optimizer settings and LR calibration protocol (fixed before any pilot)
Fixed settings (all weight decay 0, fp32 state, global clip 1.0 before the rule, constant LR):
- SGD: momentum 0.9, dampening 0, Nesterov off (PyTorch semantics).
- Adam: AdamW betas (0.9, 0.999), eps 1e-8; reference LR 2e-6 (kept if stable).
- SOAP: reference implementation (Vyas et al.), betas (0.9, 0.999) to match Adam, shampoo beta 0.95 (paper's
  LM setting), preconditioner refresh every 10 steps by one QR power iteration, max_precond_dim 10000 (the
  151,936-row embedding side uses the identity), 1-D tensors unpreconditioned; first call initialises the basis
  and does not move (reference behaviour).
- Muon: momentum 0.95, Nesterov, 5 Newton–Schulz steps in fp32, update scale 0.2·sqrt(max(rows, cols))
  (Moonshot RMS matching, so the LR is on Adam's scale); 2-D hidden matrices only; the tied embedding/LM head
  and all 1-D tensors use AdamW (Adam settings, same LR).
Calibration (training split, H+R, pilot seed 100, 16 rounds = 64 steps, separate `pilots/` directory):
- Grids: Adam {1e-6, 2e-6, 4e-6}; SOAP {1e-6, 2e-6, 4e-6}; Muon {1e-6, 2e-6, 4e-6}; SGD {c/3, c, 3c}, with c
  the LR at which SGD's median relative step ‖u‖/‖θ‖ matches the Adam 2e-6 pilot's.
- Stable = finite throughout; max per-step relative step ≤ 10× the Adam reference median; median k3 KL at step
  position 4 ≤ 4× the Adam reference; math and puzzle training success in rounds 13–16 not below rounds 1–4 by
  more than 10 points.
- Choose per optimizer the stable LR whose median relative step over the 64 steps is closest (log scale) to the
  Adam 2e-6 reference. Adam keeps 2e-6 if stable. A seed-101 repeat is run only if two LRs tie within 10%.
- Learning (training success) is reported for every grid point but is not the selection criterion, so that the
  comparison across optimizers is at matched movement rather than tuned for the outcome.

## 2026-12-06 — role rebuild before screening (v0 superseded)
The first role build resolved cross-pool duplicate puzzles with a fixed "held-out wins" rule. Caesar-cipher
plaintexts repeat across generator seeds, so the training pool kept only 19 Caesar items (held-out 187). No
screening had read the roles (math screens were held). Fix: split cross-pool duplicate clusters 50/50 by a seeded
hash of the cluster key. Rebuilt with `boi-roles-rebuild` (job 11419000); math.jsonl is byte-identical
(SHA-256 123c8a2d…); puzzle pools now train 1950 / held-out 1971 (Caesar 97/109). v0 kept at
`candidates.v0-superseded/`. The running dev-item level pilot is unaffected (dev roles unchanged).
