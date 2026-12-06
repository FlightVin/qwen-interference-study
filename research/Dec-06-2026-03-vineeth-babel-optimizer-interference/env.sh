# Study launcher. Source it (". research/<ID>/env.sh") or run commands through ./ae-run.
# Resolves every path from this file's location, so it works from any directory and any fresh shell.
_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export AE_REPO="$(git -C "$_here" rev-parse --show-toplevel)"
export STUDY_ID=Dec-06-2026-03-vineeth-babel-optimizer-interference
export STUDY="$AE_REPO/research/$STUDY_ID"
export AE_HOME="$STUDY/artifacts"
export HARNESS="$STUDY/slurm-agentic-engineering"
export PATH="$HARNESS/bin:$PATH"
unset _here
