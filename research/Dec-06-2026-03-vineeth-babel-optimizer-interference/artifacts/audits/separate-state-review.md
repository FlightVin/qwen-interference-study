# Independent review — separate optimizer states and independent clipping (owner amendment 1)

Reviewer: an independent subagent given the amendment text and the code (diff d6518cd..8ea2ea3), not the author's
conclusions. Date: 2026-12-07 ~13:20Z. Verdict: no blocking defect; the live update follows the amendment.

## Verified correct (reviewer)
- Both gradients at the same weights; each clipped with its own global fp64 norm, g/max(1,||g||); each through its own
  state; one combined update θ -= u_H + u_R per tensor; no combined clip, no averaging or halving.
- Both states advance every step (explicit zeros for a silent task) on one clock; SOAP's set-up call is skipped in both.
- Separation for every rule: SGD b; Adam m, v; SOAP m, v, GG, Q, init (1-D too); Muon b and the AdamW fallback m, v
  for embedding/LM head and 1-D tensors.
- No mutable buffer shared between S_H, S_R and the shadows (resident or host-pinned); SOAP reassignments are written
  back; all fp32; shadows read only g_H, g_R and cannot alter the trajectory.
- Shadow inputs SS c(g_H+g_R), SI c_H g_H + c_R g_R, PS c per state, PI live; effects and the 2×2 interaction correct;
  attribution momentum consistent with the shared code incl. SOAP's first call; checkpoints save optR, cf, t, EMAs;
  H and HR paths unchanged.

## Findings and dispositions
| # | Finding | Severity | Disposition (commit 3c10438) |
|---|---|---|---|
| 1 | Momentum carry U(0) not recorded for HRsep (mandate: math contribution after removing carry) | should-fix | Fixed: on replay steps each task's carry from a cloned pre-step state; logs carry, φ = u − carry, g·carry, g·φ, cross terms. Test `test_carry_records`. |
| 2 | SOAP HRsep ~119 GB host state, ~126 GB checkpoint; first write sized at 70 GB | should-fix | Fixed: first-write plan sized from the actual stores (`store_gb`). Host request set from GPU-canary MaxRSS; storage scheduling in DECISIONS. 4B (phases C/D) needs a separate plan. |
| 3 | SOAP eigenbasis refresh never exercised by tests | should-fix (test) | Fixed: `soap_freq=2` in `test_shadows_equal_independent_replay` and `test_soap_refresh_resume_and_streaming`. |
| 4 | CPU "streaming" test did not stream (`.to("cpu")` returns the stored tensor) | should-fix (test) | Fixed in code: `Store.get` copies on every device (`copy=True`; unchanged on GPU, where a host→device move always copies), so CPU tests exercise copy-out/copy-back. |
| 5 | SS/SI/PS shadows not checked against an independent replay | should-fix (test) | Fixed: `test_shadows_equal_independent_replay` (all rules, recorded stream, persistent histories, cumulative sums). |
| 6 | Muon math-part attribution covers different tensors in SS/SI vs PS/PI | minor | Fixed: coverage counters `*_H_n`; analysis compares like with like. |
| 7 | Independent clip g/max(1,‖g‖) vs the H run's min(1, 1/(‖g‖+1e-6)) | minor | Kept (amendment's exact formula); relative difference ≤ 1e-6 when clipping binds. Disclosed in the report. |
| 8 | `pilot_summary` KeyError on HRsep steps | minor | Fixed. |
| 9 | Added memory never logged (audit before the first step) | minor | Fixed: `store_gb` per round in HRsep runs. |
| 10 | GPU transient: transforms kept alive; full clone for the displacement check | minor | Fixed: transforms released; displacement check chunked (4M elements), elementwise identical to `p.sub_(u)`. |
| 11 | Shadow coverage excludes embedding and final norm; L13/L27 not middle/last at 36 layers | minor | Fixed: first, middle and last decoder layer + final norm, by depth. Embedding excluded (host and GPU cost); coverage logged. |
| 12 | Muon: Newton–Schulz rescales a silent task's decaying momentum to near full norm; SOAP placeholder basis if silent at set-up | observation | Analysis item: report Muon's silent-step updates explicitly (carry records); same SOAP behaviour as shared runs. |
