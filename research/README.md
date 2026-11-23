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
| [`Nov-22-2026-01-vineeth-modal-optimizer-interference/`](Nov-22-2026-01-vineeth-modal-optimizer-interference/) | how a shared Adam state makes one task slow another without gradient conflict, and the optimizer change that removes it | results complete, report and handover written (not yet frozen; awaiting the owner's approval of the Modal cleanup); read [`reports/report.md`](Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/report.md) and [`reports/handover.md`](Nov-22-2026-01-vineeth-modal-optimizer-interference/reports/handover.md) |
