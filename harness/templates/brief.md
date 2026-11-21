# Brief {{ID}} — {{QUESTION}}

<!-- A brief for a subagent that changes code on a branch or in a worktree. The orchestrator writes it,
     reads the report, checks the diff and the tests, and only then merges. -->

## Objective
<What must be TRUE when this is done. Two or three lines.>

## Scope
Touch only: <paths>
Do NOT: <explicit exclusions: other modules, any Modal run, any file under research/>

## Success criterion
```
<the exact command>
```
→ expect: <observable>

## Context you need
- <3-5 bullets or file pointers; not the whole history>

## Report back (at most 40 lines)
### Changed
### Verified   — command + ACTUAL output, at most 20 lines
### Uncertain  — anything you did not verify
