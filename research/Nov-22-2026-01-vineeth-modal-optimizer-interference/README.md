# Study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

**Status:** active (created 2026-11-21); mandate written, no run yet. **Question:** how does the optimizer make
one task slow another under GRPO when their gradients do not conflict, and which optimizer change removes it?

Qwen3-1.7B, GRPO, hard Omni-MATH problems trained with word-puzzle companions (the setting of the midway report).
The study tests one account, a shared Adam divisor, with seven predictions in 20 training runs, and aims at the owner's north star:
joint training that matches Hard-only on the hard problems while the companion still learns. Budget $250, deadline
2026-11-28.

| Read | For |
|---|---|
| [`artifacts/PROJECT.md`](artifacts/PROJECT.md) | the mandate: objective, success criteria, constraints, owner amendments |
| [`artifacts/STATE.md`](artifacts/STATE.md) | where the science stands now |
| [`artifacts/CHECKLIST.md`](artifacts/CHECKLIST.md) | the live plan |
| [`artifacts/FINDINGS.md`](artifacts/FINDINGS.md) | every result, append-only |
| [`reports/`](reports/) | reports, figures and tables for readers |

Agents: start with `MX_STUDY=Nov-22-2026-01-vineeth-modal-optimizer-interference claude` in the repository root. The operating manual is `harness/agent.md`.
