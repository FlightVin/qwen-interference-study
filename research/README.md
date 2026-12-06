# Research records

One folder per study. A study is one research question with its own mandate, budget, records and reports.

```
research/<ID>/
  README.md        what the study is, its status, where to start reading
  CLAUDE.md        tells an agent started in this folder which study it runs
  artifacts/       working records: PROJECT, STATE, CHECKLIST, DECISIONS, FINDINGS, FAMILIES,
                   IMPLEMENTATION-LOG, project-instructions, study.toml, LEDGER.jsonl,
                   exp/ (recipes), results/ (harvested), log/, audits/
  reports/         report.md, handover.md, figures/, tables/, build/
```

The ID is `<Mon-DD-YYYY>-<NN>-<owner>-modal-<label>`: the creation date, a running number, the owner, the compute
environment and a label. `bin/mx new <label>` creates the folder from `harness/templates/study/`.

Rules:
- Records of a study stay in its folder. Nothing else in the repository holds research state.
- A frozen study is never edited. A follow-up is a new study that links to the old one.
- Large data stays on Modal Volumes. Only small distillates are committed here.

| Folder | Study | Status |
|---|---|---|
| [`Nov-21-2026-00-vineeth-modal-example-selftest/`](Nov-21-2026-00-vineeth-modal-example-selftest/) | reference example: the self-tests of the Modal harness, run as a complete small study | frozen; read its [`reports/report.md`](Nov-21-2026-00-vineeth-modal-example-selftest/reports/report.md) |
| [`Nov-22-2026-01-vineeth-modal-optimizer-interference/`](Nov-22-2026-01-vineeth-modal-optimizer-interference/) | how a shared Adam state makes one task slow another without gradient conflict, and the optimizer change that removes it | frozen 2026-11-23 (Modal data wiped on the owner's approval; local backup in `~/qis-checkpoints/s01/`); read [`reports/report-final.md`](Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/report-final.md) (the full report, including the follow-up; `report.md` is the longer working version) and [`reports/handover.md`](Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/handover.md) |
| [`Nov-23-2026-02-vineeth-modal-interference-r128/`](Nov-23-2026-02-vineeth-modal-interference-r128/) | follow-up of study 01: 301 held-out problems, extension to round 128, rescue of a shared-state run | frozen 2026-11-24 (checkpoints on the laptop, `~/qis-checkpoints/s02/`); results in study 01's `reports/report-final.md`, Appendix A; read [`reports/handover.md`](Nov-23-2026-02-vineeth-modal-interference-r128/reports/handover.md) |
| [`Dec-06-2026-03-vineeth-babel-optimizer-interference/`](Dec-06-2026-03-vineeth-babel-optimizer-interference/) | four optimizers (momentum SGD, Adam, SOAP, Muon) × hard math with or without hard puzzles × Qwen3-1.7B/4B × thinking off/on, on CMU Babel (Slurm harness, no Modal) | active since 2026-12-06 on branch `babel-optimizer-interference`; start at its `CLAUDE.md` and `artifacts/OWNER-INSTRUCTIONS.md` |
