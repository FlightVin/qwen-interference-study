"""One visual identity for every figure of the report: names, colours, line styles and markers per setup, and
text sizes. Colour-blind-safe colours (Okabe–Ito, with Tol's wine, teal and purple for the extra setups).
Imported by every plotting script in reports/build/."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# setup key -> (name in words, colour, line style, marker)
SETUPS = {
    "h": ("Hard math alone", "#0072B2", "-", "o"),
    "u": ("Hard math + easy puzzles, one shared Adam state", "#D55E00", "--", "s"),
    "usep": ("Hard math + easy puzzles, separate Adam states", "#009E73", "-.", "^"),
    "uh": ("Hard math + hard puzzles, one shared Adam state", "#E69F00", "--", "D"),
    "uhsep": ("Hard math + hard puzzles, separate Adam states", "#56B4E9", "-.", "v"),
    "hyoked": ("Hard math alone, learning rate cut to the shared-state step", "#CC79A7", ":", "P"),
    "hyoked2": ("Same, corrected rerun", "#CC79A7", (0, (4, 1, 1, 1)), "X"),
    "hlr05": ("Hard math alone, learning rate halved", "#882255", ":", "v"),
    "hlr2": ("Hard math alone, learning rate doubled", "#999933", ":", "P"),
    "hevent": ("Hard math alone, no optimizer step without a hard gradient", "#000000", ":", "X"),
    "hb2": ("Hard math alone, β2 = 0.95", "#0072B2", ":", "o"),
    "ub2": ("Hard math + easy puzzles, shared state, β2 = 0.95", "#332288", "--", "s"),
    "unoclip": ("Hard math + easy puzzles, shared state, no gradient clipping", "#AA4499", "--", "s"),
    "ualt": ("Hard math + easy puzzles, shared state, one task per step", "#661100", "--", "D"),
    "peasy": ("Easy puzzles alone", "#666666", (0, (5, 2, 1, 2)), "o"),
    "phard": ("Hard puzzles alone", "#666666", (0, (5, 2, 1, 2)), "o"),
    "old-u": ("Earlier study: hard math + easy puzzles", "#D55E00", "-", "^"),
    "old-r": ("Earlier study: hard math + related math", "#7570B3", "-", "v"),
}
BASE_COLOUR = "#7F7F7F"
WINDOW_COLOUR = "#E8E8E8"


def name(k: str) -> str:
    return SETUPS[k][0]


def colour(k: str) -> str:
    return SETUPS[k][1]


def ls(k: str):
    return SETUPS[k][2]


def marker(k: str) -> str:
    return SETUPS[k][3]


def apply():
    plt.rcParams.update({
        "font.size": 14, "axes.labelsize": 15, "axes.titlesize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 12.5, "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "#CCCCCC",
        "lines.linewidth": 2.6, "lines.markersize": 7, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight",
        "figure.dpi": 100, "axes.titlepad": 10,
    })


ONE = (9, 5.6)      # one panel
TWO = (14, 5.6)     # two panels side by side
