# Field inventory of exported steps.jsonl (valid steps only)

Status per condition over all valid steps of runs with that condition. `present, a-b of N` gives the smallest and largest non-null count among the planned keys; `(none for X)` lists optimizers whose runs have no non-null value. Cosines are null by design when a task gradient is zero. Per-layer detail (`layers`) is removed by the export (boi.export), so per-layer diagnostics are absent here. Policy drift and entropy are inside the `math`/`puzzle` step records (k3_sum, ratio_max, ratio_min, logratio_abs_sum, ratio_gt2, clip_frac_ratio, clip_active, ent_sum).

| planned diagnostic | H | HR | HRsep |
|---|---|---|---|
| gradient norms of g_H, g_R | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| dot product and signed cosine of g_H, g_R | not planned | present, 1536-2796 of 2796 steps non-null | present, 347-536 of 536 steps non-null |
| absolute overlap, negative-coordinate fraction | not planned | present, 1536-1536 of 2796 steps non-null | present, 347-347 of 536 steps non-null |
| cross term 2 g_H.g_R | not planned | present, 2796-2796 of 2796 steps non-null | ABSENT (valid runs so far: adam, soap) |
| norm share and energy share | not planned | present, 2649-2649 of 2796 steps non-null | present, 519-519 of 536 steps non-null |
| geometry per layer (L00..Lnn, embed, norm) | ABSENT (valid runs so far: sgd, soap, muon) | ABSENT (valid runs so far: sgd, adam, soap, muon) | ABSENT (valid runs so far: adam, soap) |
| within-task cancellation g1.g2 | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| pre-clip norm, joint clip coefficient, post-clip norm, clipped flag | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | not planned |
| math-alone clip coefficient (local comparison) | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| separate clip coefficients c_H, c_R, counterfactual shared coefficient | not planned | not planned | present, 536-536 of 536 steps non-null |
| clipped task norms and shares after clipping | not planned | not planned | present, 519-536 of 536 steps non-null |
| optimizer-corrected cosine (frozen pre-step transform) | not planned | present, 1533-1533 of 2796 steps non-null | present, 345-345 of 536 steps non-null |
| cosine of attributable updates u_H, u_R | not planned | present, 2790-2790 of 2796 steps non-null | present, 533-533 of 536 steps non-null |
| update norm, relative motion | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| attributable update norms of u_H, u_R | not planned | present, 2794-2794 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| g.u cross terms | present, 2176-2176 of 2176 steps non-null | present, 2794-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| update energy by rule group | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| momentum share and momentum cosine (SGD, Muon) | not planned | present, 1466-1468 of 2796 steps non-null (none for adam, soap) | ABSENT (valid runs so far: adam, soap) |
| finite-change check (replay steps) | present, 356-356 of 2176 steps non-null | present, 469-469 of 2796 steps non-null | present, 107-107 of 536 steps non-null |
| nonlinear attribution U(0), U(H), U(R), U(HR) (replay steps) | present, 544-544 of 2176 steps non-null | present, 699-699 of 2796 steps non-null | present, 134-134 of 536 steps non-null |
| Adam second-moment sums v_H, v_R, s_coord | not planned | present, 1336-1336 of 2796 steps non-null (none for sgd, soap) | present, 534-536 of 536 steps non-null |
| v = v_H + v_R + 2 v_X check on the tensor subset | not planned | present, 1336-1336 of 2796 steps non-null (none for sgd, soap) | ABSENT (valid runs so far: adam, soap) |
| scalar EMA energy share | not planned | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| per-layer share s | not planned | ABSENT (valid runs so far: sgd, adam, soap, muon) | ABSENT (valid runs so far: adam, soap) |
| per-task state norms (m, v) | not planned | not planned | present, 536-536 of 536 steps non-null |
| first-moment cosine m_H, m_R | not planned | not planned | present, 533-533 of 536 steps non-null |
| signed cross projections | not planned | not planned | present, 418-448 of 536 steps non-null |
| displacement residual of dtheta vs u_H + u_R | not planned | not planned | present, 534-534 of 536 steps non-null |
| counterfactual replay SS/SI/PS/PI | not planned | not planned | present, 536-536 of 536 steps non-null |
| policy drift per step (k3, abs log ratio, ratio > 2, rho outside 1 +- 0.2, clip active) | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |
| answer entropy in signal groups | present, 2176-2176 of 2176 steps non-null | present, 2796-2796 of 2796 steps non-null | present, 536-536 of 536 steps non-null |

## Notes

- Muon mixed runs: attr_coverage (fraction of weights with an attributed u_H) ranges 0.181-0.181; u_H for Muon is attributed only on the AdamW fallback tensors, so math update norm ratios are not computed for Muon. The Muon analogue is the momentum share mom_share_H (matrices).
- s_coord / v sums are logged for Adam and Muon (fallback tensors) in HR, and Adam in HRsep; not for SGD or SOAP. The square-root test is pre-registered for Adam only.
- Square-root test (Adam, ratio vs sqrt(s)): needs a valid Adam math-only run; see mechanism.md for whether it could be computed with this export.
- Optimizer-corrected cosine (pre_cos) for Muon covers only the AdamW fallback tensors (embedding/LM head, 1-D): the trainer applies no frozen pre-step transform to Muon matrices, so they contribute nothing to it. For SGD the transform is the identity, so pre_cos equals cos_HR.
- HRsep: cross_term is not logged, but dot_HR is (cross term = 2 dot_HR). Momentum share is planned for SGD and Muon only; an ABSENT entry lists the optimizers that have valid runs in that condition.
- HRsep runs log no joint clip_coef/clipped (null by design); they log clip_coef_H/R and the counterfactual shared coefficient.
