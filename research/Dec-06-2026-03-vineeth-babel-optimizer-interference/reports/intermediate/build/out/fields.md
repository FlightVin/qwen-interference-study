# Field inventory of exported steps.jsonl (valid steps only)

Status per condition over all valid steps of runs with that condition. `present, a-b of N` gives the smallest and largest non-null count among the planned keys; `(none for X)` lists optimizers whose runs have no non-null value. Cosines are null by design when a task gradient is zero. Per-layer detail (`layers`) is removed by the export (boi.export), so per-layer diagnostics are absent here. Policy drift and entropy are inside the `math`/`puzzle` step records (k3_sum, ratio_max, ratio_min, logratio_abs_sum, ratio_gt2, clip_frac_ratio, clip_active, ent_sum).

| planned diagnostic | H | HR | HRsep |
|---|---|---|---|
| gradient norms of g_H, g_R | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| dot product and signed cosine of g_H, g_R | not planned | present, 2066-3904 of 3904 steps non-null | present, 1434-3072 of 3072 steps non-null |
| absolute overlap, negative-coordinate fraction | not planned | present, 2066-2066 of 3904 steps non-null | present, 1434-1434 of 3072 steps non-null |
| cross term 2 g_H.g_R | not planned | present, 3904-3904 of 3904 steps non-null | ABSENT (valid runs so far: adam, soap, muon) |
| norm share and energy share | not planned | present, 3659-3659 of 3904 steps non-null | present, 2683-2683 of 3072 steps non-null |
| geometry per layer (L00..Lnn, embed, norm) | ABSENT (valid runs so far: sgd, adam, soap, muon) | ABSENT (valid runs so far: sgd, adam, soap, muon) | ABSENT (valid runs so far: adam, soap, muon) |
| within-task cancellation g1.g2 | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| pre-clip norm, joint clip coefficient, post-clip norm, clipped flag | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | not planned |
| math-alone clip coefficient (local comparison) | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| separate clip coefficients c_H, c_R, counterfactual shared coefficient | not planned | not planned | present, 3072-3072 of 3072 steps non-null |
| clipped task norms and shares after clipping | not planned | not planned | present, 2683-3072 of 3072 steps non-null |
| optimizer-corrected cosine (frozen pre-step transform) | not planned | present, 2063-2063 of 3904 steps non-null | present, 1431-1431 of 3072 steps non-null |
| cosine of attributable updates u_H, u_R | not planned | present, 3898-3898 of 3904 steps non-null | present, 3067-3067 of 3072 steps non-null |
| update norm, relative motion | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| attributable update norms of u_H, u_R | not planned | present, 3902-3902 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| g.u cross terms | present, 4028-4028 of 4028 steps non-null | present, 3902-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| update energy by rule group | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| momentum share and momentum cosine (SGD, Muon) | not planned | present, 1854-1856 of 3904 steps non-null (none for adam, soap) | present, 1023-1024 of 3072 steps non-null (none for adam, soap) |
| finite-change check (replay steps) | present, 708-708 of 4028 steps non-null | present, 671-671 of 3904 steps non-null | present, 509-509 of 3072 steps non-null |
| nonlinear attribution U(0), U(H), U(R), U(HR) (replay steps) | present, 1007-1007 of 4028 steps non-null | present, 976-976 of 3904 steps non-null | present, 768-768 of 3072 steps non-null |
| Adam second-moment sums v_H, v_R, s_coord | not planned | present, 2048-2048 of 3904 steps non-null (none for sgd, soap) | present, 3070-3072 of 3072 steps non-null |
| v = v_H + v_R + 2 v_X check on the tensor subset | not planned | present, 2048-2048 of 3904 steps non-null (none for sgd, soap) | ABSENT (valid runs so far: adam, soap, muon) |
| scalar EMA energy share | not planned | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| per-layer share s | not planned | ABSENT (valid runs so far: sgd, adam, soap, muon) | ABSENT (valid runs so far: adam, soap, muon) |
| per-task state norms (m, v) | not planned | not planned | present, 3072-3072 of 3072 steps non-null |
| first-moment cosine m_H, m_R | not planned | not planned | present, 3067-3067 of 3072 steps non-null |
| signed cross projections | not planned | not planned | present, 2007-2110 of 3072 steps non-null |
| displacement residual of dtheta vs u_H + u_R | not planned | not planned | present, 3070-3070 of 3072 steps non-null |
| counterfactual replay SS/SI/PS/PI | not planned | not planned | present, 3072-3072 of 3072 steps non-null |
| policy drift per step (k3, abs log ratio, ratio > 2, rho outside 1 +- 0.2, clip active) | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |
| answer entropy in signal groups | present, 4028-4028 of 4028 steps non-null | present, 3904-3904 of 3904 steps non-null | present, 3072-3072 of 3072 steps non-null |

## Notes

- Muon mixed runs: attr_coverage (fraction of weights with an attributed u_H) ranges 0.181-1.000; u_H for Muon is attributed only on the AdamW fallback tensors, so math update norm ratios are not computed for Muon. The Muon analogue is the momentum share mom_share_H (matrices).
- s_coord / v sums are logged for Adam and Muon (fallback tensors) in HR, and Adam in HRsep; not for SGD or SOAP. The square-root test is pre-registered for Adam only.
- Square-root test (Adam, ratio vs sqrt(s)): needs a valid Adam math-only run; see mechanism.md for whether it could be computed with this export.
- Optimizer-corrected cosine (pre_cos) for Muon covers only the AdamW fallback tensors (embedding/LM head, 1-D): the trainer applies no frozen pre-step transform to Muon matrices, so they contribute nothing to it. For SGD the transform is the identity, so pre_cos equals cos_HR.
- HRsep: cross_term is not logged, but dot_HR is (cross term = 2 dot_HR). Momentum share is planned for SGD and Muon only; an ABSENT entry lists the optimizers that have valid runs in that condition.
- HRsep runs log no joint clip_coef/clipped (null by design); they log clip_coef_H/R and the counterfactual shared coefficient.
