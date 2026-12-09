# Review round 1: prose and figure edit (draft 1, 9 Dec 21:05Z)

The editor read report.md and figures.py, viewed 8 of the 10 figures, and checked table wrapping with pdftotext.

## Content problems
- **Summary, "same or higher held-out math".** §4.2 contradicts this: at r48, Adam H scores 9.08 and HR seed 1 scores 6.93. Change it to "no consistent loss".
- **Adam seed mean −1.49 at R=36.** It is not between the seed values shown. Note that the seed mean uses shared rounds only.

## Terminology (one name each)
| Concept | Name |
|---|---|
| H | math-only |
| HR | shared-state |
| HRsep | separate-state |
| GRPO groups that give a gradient | informative groups |
| "silent updates" | updates with no math gradient |
| panel | common panel |
| math success on training batches | training success |
| held-out score | held-out pass@1 |
| math update ratio | relative math update size |
| steps / updates | updates |
| round 96 vs pair overlap | target horizon vs shared rounds |
| the effect | interference |
| SGD | exploratory |
| draws, samples | answers |
| owner | we |
| s | math share |

## Main rewrites
- **Summary**
  - Cut the descoping date and the cutoff time. Say "data up to 9 December; will change in the final update".
  - Give puzzle numbers next to every math number.
  - Write "In shared-state runs, the math update is smaller", then "training success falls by only 1.5–2.8 points".
  - Write "Each learning rate matches Adam's policy drift, not the best reward".
- **§7**
  - Held-out: "puzzles cause no consistent loss for any optimizer".
  - Training success, per optimizer:
    - Adam −1.5;
    - SOAP −1.8 to −3.5 (seed 0) and 0 (seed 1);
    - Muon +3.8.
  - Add the matching puzzle values.
  - Replace "under-stepping" with "a learning rate that is too small probably does not explain the gap".
  - Write "the limit can make Adam/SOAP look worse than Muon, not better".
  - Separate states: "not consistent".
- **§4.1**
  - Write "A smaller math update costs less than expected. A possible reason: clipping also limits the math-only run. Not tested."
- **§6.1**
  - Write "the puzzle gradient continues to move the weights when math gives no gradient".

## Cuts
- **Internal references and dates**
  - Remove every "Source: build table" line. Give one statement in §11.
  - Remove decision dates and the duplicated cutoff.
  - Remove the job-order paragraph.
  - Make SGD a 3-sentence section.
- **Placeholders and jargon**
  - Remove the TODO.
  - Define "replay decomposition" or cut it.
- **Tables**
  - Merge the panel prose into one table in §7.
  - Replace the round-32/48 lists of numbers that are not in the table.
- **Formatting**
  - Give cosines to 2 significant figures.
  - Move the commands in §11 to an appendix, without venv or export IDs.

## Figures (figures.py)
- **Global**
  - The figures are 12–15 in wide and print at 6.5 in, a scale of 0.43–0.54. The R labels become about 3 pt.
  - Drop SGD, or move it last.
  - Use about 7.5 in width with font.size 9, or raise font.size to 14 and legend.fontsize to 12.
- **fig_effects**
  - The R labels overlap: Adam R=63/R=36 and R=7 against "mean", SOAP R=43, Muon R=64. Move R into the x tick labels, or widen the offsets.
  - The horizon colours (purple) clash with the condition palette. Use greys.
  - The legend colour of the seed mean does not match the plot.
  - Move the suptitle into the caption.
- **fig_curves**
  - The x-label "128 math answers" is wrong for mixed rounds.
  - The legend lists conditions that have no data (Muon HRsep).
  - The SOAP and Muon captions lack the thin/thick explanation.
- **fig_norm_ratio**
  - Show only Adam and SOAP.
  - Explain "s" and "sum of norms".
- **fig_heldout**
  - After dropping SGD, use figsize (9, 7) and ncol 3.
  - Add a baseline axhline.
- **fig_signal**
  - Align the terms with the text.
  - A stray Adam point near r4 comes from a run with 7 rounds. Skip blocks with fewer than 16 rounds.
- **fig_mechanism**
  - Move the suptitle into the caption.
  - Drop SGD.
  - Add a "look at" caption.
- **fig_cost**
  - The caption is wrong. The plot shows training success against cumulative tokens.

## Tables
- **Contrast tables**
  - "R =" wraps. Put R in its own column.
- **Cost tables**
  - Merge the three into one table.
  - Merge the token columns.
  - Drop the valid-rounds column.
- **Coverage table**
  - Shorten the headers.
  - Make SGD a footnote.
- **Held-out tables**
  - Use one table at matched rounds (48, 64, latest), with "math / puzzle (trunc.)" cells.
- **§2.4**
  - Move the Muon AdamW fallback to a footnote.
