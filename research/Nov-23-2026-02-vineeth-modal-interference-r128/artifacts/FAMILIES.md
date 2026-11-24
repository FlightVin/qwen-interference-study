# Experiment families — study `Nov-23-2026-02-vineeth-modal-interference-r128`

## F-HX — larger held-out set and the round-64 re-evaluation (step 1)
- **Question.** Do the slowdown (`h − u`) and the repair (`usep − u`) show on unseen hard problems at round 64?
- **Competing explanations.**
  - The effect generalizes but was too small for 32 problems: the large set shows a positive gap of 1–3 points.
  - The effect is specific to the trained problems: the gap stays near 0.
  - The difficulty differs between the old 32 and the new problems: the fresh base pass@1 of the two groups differs.
- **Comparison.** The six round-64 checkpoints (seeds 2 and 3) and the base model, all on the same set, with the
  same per-problem sampling seeds and 8 attempts. Held fixed: sampler settings, grader, problem set.
- **Predictions.** From study 01, round 64: `h − u` about +1.3 and `usep − u` about +0.7 (5-seed means, 32
  problems). Under D3, both most likely come out "not detected" with two seeds.
- **Budget.** Screening $11 (worst case $17); evaluation $10 (worst case $14).
- **Stopping.** D4: stop the study only if both gaps are "present".
- **Cannot establish.** Gaps below about 3.7 points across training runs (two seeds).

## F-X128 — extension of h, u and usep to round 128 (step 2)
- **Question.** Does the training gap keep growing after round 64 (HG), and does a held-out gap appear by round 96
  or 128 (HX)?
- **Competing explanations.**
  - The shared state keeps lagging: the training gap grows, and a held-out gap may follow.
  - The shared state catches up as its hard success rises: the training gap shrinks.
  - Every setup plateaus: the gap stays constant.
- **Comparison.** Exact resumes of study 01's runs from round 64; same seeds, data order and sampling seeds.
- **Exact-resume check (first resumed round).** Before round 65:
  - the SHA-256 of each `ckpt.pt` on the Volume equals the laptop manifest;
  - the checkpoint's round, arm and seed are 64, the setup and the seed;
  - the round-65 hard and puzzle IDs equal those of a schedule built from scratch for 128 rounds;
  - the round-65 sampling seeds equal `seed_for(id, "train/s<seed>/r65")`;
  - the likelihood probe on the resumed weights equals the round-64 record within 1e-3 nats per token. This proves
    that the weights loaded are the weights saved.
- **Predictions.** From rounds 49–64 (`h − u` 9.2–14.8 points), the training gap widens under the first
  explanation and narrows under the second.
- **Budget.** Training $40, large-set evaluations $17 (D6).
- **Cannot establish.** Behaviour for other seeds; two seeds only.

## F-RESCUE — shared state switched to separate states at round 64 (step 3)
- **Question.** Is the damage reversible (HR)?
- **Competing explanations.**
  - Pure step-size effect: the hard step returns to full size and the gain matches hard alone at the same level.
  - Low success is its own obstacle: the hard step returns to full size, but the gain stays like the shared
    state's.
- **Comparison.** Rescue against `h`, `u` and `usep` continuations of the same seed (D5).
- **Predictions.**
  - Pure step-size effect: R ≥ 0.7 and G_r ≥ G_h − 4.
  - Obstacle: R ≥ 0.7 and G_r ≤ G_u + 4.
  - Rounds 65–72 may show an outsized step, because both states start with the full shared momentum.
- **Budget.** $17 (D6).
- **Cannot establish.** Which part of the shared state (momentum or second moment) did the damage.
