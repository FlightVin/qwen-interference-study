# Phase B checkpoint storage within 500 GB (owner A5: no more space) — design draft, 2026-12-13

## Facts
- Shared study volume (NFS, nas5): 500 GB; 471 GB free on 13 Dec 15:03Z (check28: no checkpoints left; Phase A logs 0.4 GB,
  cache 19 GB). Phase A checkpoints failed three times under concurrent large NFS writes.
- Phase B checkpoint sizes (same model and code as Phase A; fp32 weights + stores): Adam H 21, HR 42, HRsep 43 GB;
  Muon H 15, HR 24, HRsep 28 GB; SOAP H 55, HR 62, HRsep 126 GB. 19 runs ≈ 850 GB (SOAP ≈ 490 GB). An atomic
  write needs a second copy beside the first.
- L40S GPU node (probe, babel-u5-24, 13 Dec): local NVMe `/scratch` 6.5 TB (5.8 TB free); `/tmp` is on the same disk;
  2,045 entries from other users dating back to August → node-local files survive job end. Write 1.9 GB/s (126 GB ≈ 70 s).
  `/slurm_job_tmp` (500 GB) is a separate partition, probably per job.
- RTX PRO 6000 node (probe, babel-l5-28, 13 Dec 18:00Z): same layout — `/scratch` 6.5 TB (5.5 TB free), `/tmp` on it,
  947 entries from other users. Phase B stays on L40S (as Phase A); RTX nodes would work the same way.
- Jobs can move: a requeue (walltime chain, preemption, crash) starts on any node. Preemption gives ≈ 2 min notice
  (child killed ≈ 1 s after TERM), too short to copy a large checkpoint to NFS.
- The harness cannot pin a job to one node (no nodelist key).
- Non-negotiable: resume only from full fp32 checkpoints; never reset optimizer state.

## Design: local-first checkpoints, NFS only where needed
1. Every checkpoint is written first to node-local disk (`/scratch/$USER/boi/<run_id>/ckpt`, same atomic
   tmp → rename as now). Fast, and no NFS load in the training loop.
2. NFS copy policy per run:
   - `every` (Adam H, H repeat, HR; Muon H, HR: 7 runs ≈ 225 GB): after each local save, a background thread copies
     the checkpoint to the NFS run folder (atomic tmp → rename, under the storage guard). The next local save waits
     for the copy. Same protection as Phase A, but training does not stall on NFS.
   - `handover` (all SOAP runs and the Adam/Muon separate-state runs: 12 runs ≈ 630 GB): no standing NFS copy. A copy
     goes to NFS only at a planned stop (below) and is deleted after the run has written its next local checkpoint on
     the new node. With ≈ 225 GB standing, ≈ 200 GB stays free for handovers (one SOAP separate-state copy is 126 GB);
     a shared reservation file on NFS stops two runs from claiming the same space.
3. Planned stop before walltime: at each round boundary the run compares the time left in the job with
   (longest round so far × 1.5 + copy time + margin). If it is short, it saves (local + NFS copy), exits 143, and the
   recipe requeues it. No rounds are lost at a walltime boundary.
4. Resume: candidates are the local checkpoint on this node and the NFS copy; take the higher round (tie → local);
   verify meta and all files; record the source in run_start. Logs are truncated to that round as now.
5. Completion: delete the local and NFS checkpoints. A start on a new node deletes stale local copies of the same run
   on that node. Nodes the run left keep an orphan copy until a final cleanup; their names are logged on NFS.

## Residual risk
- SOAP run interrupted without notice (node failure, crash, preemption) after it moved: it falls back to its last NFS
  handover copy if one exists, else to its local copy if it restarts on the same node, else to round 0. Put SOAP on
  `general` (no preemption) to keep this rare; Adam/Muon may use `preempt` with NFS copies.
- NFS space for SOAP handovers is transient (minutes to hours per 46 h job) and goes through the same guard; if there
  is no room, the run writes local only and requeues (falls back as above).

## Tests before freeze
- CPU/GPU test: save local → copy NFS → resume from NFS on another node gives identical state (CRC and next-round
  metrics), as in the Phase A resume test.
- Planned-stop test with a short time limit (2–4 rounds).
