"""Candidate universes and split roles (mandate section 5, "Candidates" and "Splits").

Roles are assigned ONCE, before any screening, and hold for every phase:
  dev       development items: decoding-cap pilots, puzzle-level tuning, LR pilots. Never reported as held-out.
  panel     common unseen panel: unscreened, identical in every phase, evaluated at baseline and step 256.
  train     training pool: screened per phase; 64 selected items train.
  heldout   held-out pool: screened per phase; 64 selected items are evaluated only.
Near-duplicate clusters get one role. Historical items keep their historical role (phase-2 hard_train ->
train; phase-2 hard_heldout and the 301-item set of study Nov-23-2026-02 -> heldout; the hard puzzles of
study Nov-22-2026-01 keep train/heldout).

Math: Omni-MATH (KbsdJames/Omni-MATH, test split), difficulty >= 4, one numeric answer (filter of phase 2,
scripts/prepare_candidates.py, re-implemented here), problem prompt <= 1536 tokens.
Puzzles: Reasoning Gym 0.1.25 procedural tasks at several difficulty levels (PUZZLE_LEVELS).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

from boi.common import PROMPT_PREFIX, stream_seed

ROLE_SEED = "roles-v1"

# ----------------------------------------------------------------------------------------------
# Math
# ----------------------------------------------------------------------------------------------

ALLOWED_COMMANDS = {
    "frac", "dfrac", "tfrac", "sqrt", "pi", "cdot", "times", "left", "right", "binom",
    "log", "ln", "sin", "cos", "tan", "lfloor", "rfloor", "lceil", "rceil", "circ",
}
BANNED_CHARS = set(",;=<>%")
PROOF_WORDS = re.compile(r"\b(prove|show that|demonstrate that|find all|determine all)\b", re.I)


def clean_answer(ans: str) -> str:
    a = ans.strip().strip("$").strip()
    for d in ("\\(", "\\)", "\\[", "\\]"):
        a = a.replace(d, "")
    a = a.strip()
    m = re.fullmatch(r"\\boxed\{(.*)\}", a)
    if m:
        a = m.group(1).strip()
    return a


def numeric_answer(a: str) -> tuple[bool, str]:
    """(keep, reason). One real number, written with allowed LaTeX only, not trivially guessable."""
    if not a or len(a) > 60:
        return False, "length"
    if any(c in BANNED_CHARS for c in a):
        return False, "banned_char"
    cmds = set(re.findall(r"\\([A-Za-z]+)", a))
    if cmds - ALLOWED_COMMANDS:
        return False, "latex_command"
    if re.search(r"[A-Za-z]", re.sub(r"\\[A-Za-z]+", "", a)):
        return False, "letters"
    try:
        from math_verify import parse
        import sympy
        p = parse(f"${a}$")
        e = next((x for x in p if isinstance(x, sympy.Expr)), None)
        if e is None or e.free_symbols:
            return False, "not_numeric"
        v = complex(sympy.N(e, 30))
        if abs(v.imag) > 1e-12:
            return False, "complex"
        if float(v.real).is_integer() and abs(v.real) <= 2:
            return False, "guessable"
    except Exception:
        return False, "parse_error"
    return True, "ok"


def math_universe(rows: list[dict], count_prompt_tokens) -> tuple[list[dict], Counter]:
    """rows: Omni-MATH test rows in file order. Returns (candidates, exclusion counts)."""
    out, excl = [], Counter()
    for i, r in enumerate(rows):
        try:
            diff = float(r["difficulty"])
        except Exception:
            excl["difficulty_missing"] += 1
            continue
        if diff < 4.0:
            excl["difficulty_lt4"] += 1
            continue
        if PROOF_WORDS.search(r["problem"]):
            excl["proof_or_all"] += 1
            continue
        if len(r.get("solution") or "") < 200:
            excl["short_solution"] += 1
            continue
        a = clean_answer(str(r["answer"]))
        ok, why = numeric_answer(a)
        if not ok:
            excl["answer_" + why] += 1
            continue
        prompt = f"{PROMPT_PREFIX}\n\n{r['problem']}"
        if count_prompt_tokens(prompt) > 1536:
            excl["prompt_too_long"] += 1
            continue
        dom = r.get("domain")
        dom = dom[0] if isinstance(dom, list) and dom else str(dom)
        top = dom.split("->")[1].strip() if "->" in dom else dom
        out.append({"id": f"omni-{i:04d}", "task": "math", "family": f"math:{top}", "source": "Omni-MATH",
                    "source_index": i, "difficulty": diff, "domain": dom, "source_contest": r.get("source"),
                    "problem": r["problem"], "answer": a, "prompt": prompt,
                    "grader": {"type": "math", "gold": a}})
    return out, excl


# ----------------------------------------------------------------------------------------------
# Puzzles (Reasoning Gym). Levels run from the hard puzzles of study Nov-22-2026-01 upward, so later
# phases (thinking on, 4B) can still find items with 0-5 successes in 64.
# ----------------------------------------------------------------------------------------------

PUZZLE_LEVELS = {
    "word_sorting": [dict(min_words=5, max_words=6), dict(min_words=6, max_words=8), dict(min_words=8, max_words=10),
                     dict(min_words=10, max_words=13), dict(min_words=13, max_words=16)],
    "letter_jumble": [dict(min_words=2, max_words=3), dict(min_words=3, max_words=4), dict(min_words=4, max_words=6),
                      dict(min_words=6, max_words=8), dict(min_words=8, max_words=10)],
    "spell_backward": [dict(min_word_len=8, max_word_len=10), dict(min_word_len=10, max_word_len=10)],
    "caesar_cipher": [dict(min_words=3, max_words=5), dict(min_words=5, max_words=8), dict(min_words=8, max_words=12),
                      dict(min_words=12, max_words=16)],
}
PUZZLE_ROLE_BASE = {"dev": 31000, "panel": 32000, "train": 33000, "heldout": 34000}
PUZZLE_PER_LEVEL = {"dev": 12, "panel": 16, "train": 160, "heldout": 160}
BOILERPLATE = re.compile(r"gutenberg|ebook|copyright|license", re.I)


def puzzle_items(role: str, per_level: int | None = None) -> list[dict]:
    """Deterministic puzzle candidates of one role. Generator seed = role base + 100*task_index + level."""
    import reasoning_gym as rg

    n = per_level or PUZZLE_PER_LEVEL[role]
    out = []
    for ti, (task, levels) in enumerate(PUZZLE_LEVELS.items()):
        for li, params in enumerate(levels):
            seed = PUZZLE_ROLE_BASE[role] + 100 * ti + li
            ds = rg.create_dataset(task, size=n, seed=seed, **params)
            for j in range(n):
                e = json.loads(json.dumps(ds[j], default=str))
                if BOILERPLATE.search(str(e["answer"])) or BOILERPLATE.search(e["question"]):
                    continue
                out.append({"id": f"pz-{task}-L{li}-s{seed}-{j:03d}", "task": task, "family": f"puzzle:{task}",
                            "level": li, "config": params, "gen_seed": seed, "question": e["question"],
                            "answer": str(e["answer"]), "prompt": f"{PROMPT_PREFIX}\n\n{e['question']}",
                            "grader": {"type": "word_task", "task": task, "entry": e}})
    return out


# ----------------------------------------------------------------------------------------------
# Near-duplicate clustering and role assignment
# ----------------------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def shingles(s: str, k: int = 5) -> set:
    t = _norm(s)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def clusters(items: list[dict], text_key: str, thresh: float = 0.6) -> dict:
    """Union-find over Jaccard(5-char shingles) >= thresh, plus exact normalised-text matches.
    Blocks candidate pairs by shared rare shingles to stay near-linear."""
    sh = [shingles(it[text_key]) for it in items]
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    df = Counter(s for S in sh for s in S)
    index = defaultdict(list)
    for i, S in enumerate(sh):
        rare = sorted(S, key=lambda s: (df[s], s))[:12]
        for s in rare:
            index[s].append(i)
    seen = set()
    for lst in index.values():
        if len(lst) > 200:
            continue
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                i, j = lst[a], lst[b]
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                inter = len(sh[i] & sh[j])
                if inter and inter / len(sh[i] | sh[j]) >= thresh:
                    parent[find(i)] = find(j)
    return {it["id"]: f"c{find(i):05d}" for i, it in enumerate(items)}


def assign_roles(items: list[dict], cluster_of: dict, historical: dict, n_dev: int, n_panel: int,
                 stream: str) -> dict:
    """Role per item id. Historical roles win for the whole cluster; then dev and panel are drawn at random
    (seeded) from clusters without history; the rest splits 50/50 train/heldout by cluster."""
    by_c = defaultdict(list)
    for it in items:
        by_c[cluster_of[it["id"]]].append(it["id"])
    role = {}
    free = []
    for c, ids in sorted(by_c.items()):
        hist = {historical[i] for i in ids if i in historical}
        if hist:
            r = "heldout" if "heldout" in hist else sorted(hist)[0]   # conflict -> held-out (never train)
            for i in ids:
                role[i] = r
        else:
            free.append(c)
    rng = random.Random(stream_seed(ROLE_SEED, stream))
    rng.shuffle(free)

    def take(n, r):
        got = 0
        while free and got < n:
            c = free.pop()
            for i in by_c[c]:
                role[i] = r
            got += len(by_c[c])

    take(n_dev, "dev")
    take(n_panel, "panel")
    for k, c in enumerate(free):
        for i in by_c[c]:
            role[i] = "train" if k % 2 == 0 else "heldout"
    return role
