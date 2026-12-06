"""Shared figure style for the paper (IEEE single column = 3.5 in wide)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (safe for all pairs, incl. colour-blind readers)
FAMILY_COLORS = {"Thin Electric": "#257de0", "Sport": "#f47230", "Slow Flyer": "#00b894"}
FAMILY_MARKERS = {"Thin Electric": "o", "Sport": "s", "Slow Flyer": "^"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#9c9c9c"
ACCENT = "#257de0"


def setup():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })
