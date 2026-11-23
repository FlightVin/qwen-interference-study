# Initial prompt for the agent — study `Nov-22-2026-01-vineeth-modal-optimizer-interference`

Purpose: the message the owner gives the agent to start this study. Start Claude Code in the repository root
with the study selected, then paste the prompt.

```bash
cd ~/Desktop/Courses/deep-rl/project/qwen-interference-study
MX_STUDY=Nov-22-2026-01-vineeth-modal-optimizer-interference claude
```

## The prompt

```text
You are the orchestrator of study Nov-22-2026-01-vineeth-modal-optimizer-interference. Run it to completion,
autonomously.

Your mandate is research/Nov-22-2026-01-vineeth-modal-optimizer-interference/artifacts/PROJECT.md. Read it in
full before anything else, then follow its "Start here" section. Your operating manual is harness/agent.md.

The question: in our main study, easy word puzzles slowed GRPO learning on hard math although the two tasks'
gradients were perpendicular. We believe Adam's shared state is the cause and that separate optimizer states
per task remove it. Test that account with the 22 training runs that PROJECT.md defines, and tell me plainly
whether it holds, for easy and for hard puzzle companions.

How I want you to work:
- You are an independent researcher. I will not be watching. Do not ask me for approval or confirmation.
  When PROJECT.md leaves a choice open, decide, write the reason in DECISIONS.md, and continue.
- Solve blockers yourself: diagnose from the evidence, try alternatives, record what you did. A blocker on one
  run must not stop the others.
- Keep every control that PROJECT.md fixes. If one proves impossible, change it for the whole comparison and
  record the deviation.
- Stay inside the $250 budget. The deadline is 2026-11-28; I need all results by the end of 2026-11-27.
- The planned runs are the minimum. Once they are in, use the remaining time and money for follow-up
  experiments of your own design that deepen the account. I care about fundamental understanding more than
  about a finished table.
- Commit to main and push after every change.
- Contact me only for the four cases PROJECT.md section 0 lists. Otherwise keep going until the report,
  the handover and the audit are pushed.

Begin now: bin/mx paths, then PROJECT.md.
```

## To continue in a later session

```text
Continue study Nov-22-2026-01-vineeth-modal-optimizer-interference. Follow the session bootstrap of
harness/agent.md: read STATE.md, CHECKLIST.md, the Modal card and PROJECT.md, run bin/mx status and
bin/mx cost, then carry on from the next open checklist item without asking me.
```

## Notes for the owner

- The agent runs most commands without a prompt (`.claude/settings.json`). It still asks before a force-push,
  `git reset --hard`, a recursive delete, and `modal volume delete`.
- To let it work unattended for hours, leave the session open; the agent waits on runs with a background
  watcher and wakes when one ends.
- Your hard limit on spending is the workspace budget on Modal's billing page. The harness guard estimates from
  list prices.
- To change the plan, edit PROJECT.md in place (or tell the agent to), and add your words to
  `project-instructions.md`.
