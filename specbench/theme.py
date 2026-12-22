"""Infinity theme for matplotlib (a copy of the workspace's reports/brand/infinity_mpl.py; assets/infinity.css is the
matching page style). Every chart in this repo is drawn in it.

    from specbench import theme as im
    im.apply()
    fig, ax = plt.subplots()
    ...  # colors: im.GOLD, im.GOLD_HI, im.GOLD_DK, im.CREAM, im.MUTED; series cycle: im.SERIES
    im.save(fig, "chart.png")
"""
import matplotlib as mpl
from matplotlib import font_manager

# palette, from infinity.css :root
GOLD = "#c5973c"
GOLD_HI = "#d9b25e"
GOLD_DK = "#8c6a2a"
INK = "#1f1a11"
BG = "#15120c"
CARD = "#1f1a11"
LINE = "#3a3122"
CREAM = "#f8f6ef"
MUTED = "#b9ae95"
# series order: gold first, then lighter, darker and neutral steps that stay readable on BG
SERIES = [GOLD, CREAM, GOLD_DK, MUTED, GOLD_HI, "#6f6450", "#e8d9b0", "#a07a33"]

_FONTS = ["Space Grotesk", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]


def _font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in _FONTS if f in have] or ["DejaVu Sans"]


def apply():
    mpl.rcParams.update({
        "figure.facecolor": BG, "savefig.facecolor": BG, "axes.facecolor": CARD,
        "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "axes.titlecolor": GOLD_HI,
        "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.labelsize": 10,
        "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.6, "grid.alpha": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": CREAM, "font.family": "sans-serif", "font.sans-serif": _font(),
        "legend.facecolor": CARD, "legend.edgecolor": LINE, "legend.labelcolor": CREAM, "legend.fontsize": 9,
        "figure.dpi": 100, "savefig.dpi": 180, "savefig.bbox": "tight",
    })


def save(fig, path):
    fig.savefig(path, facecolor=BG)
