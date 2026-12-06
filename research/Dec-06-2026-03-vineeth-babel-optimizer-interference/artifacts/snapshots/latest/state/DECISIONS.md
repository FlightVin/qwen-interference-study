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
