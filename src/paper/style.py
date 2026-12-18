"""Paper figure style: palette, figure sizes, rcParams and shared axis helpers."""

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_rgb

from holdout import GROUP_NAMES, GROUP_TRAIN

# Figure widths in inches for a typical single- and double-column journal layout.
SINGLE_COL = 3.5
DOUBLE_COL = 7.2
HIST_SIZE = (SINGLE_COL, 2.6)
BOX_SIZE = (4.6, 2.8)
PARITY_SIZE = (SINGLE_COL, SINGLE_COL)

# Okabe-Ito colour-blind-safe palette.
COLORS = {
    "raw": "#0072B2",
    "processed": "#D55E00",
    "train": "#0072B2",
    "validation": "#D55E00",
    "experimental": "#009E73",
    "reference": "#222222",
}
CATEGORY_COLORS = {
    "Cation family": "#0072B2",
    "Anion family": "#009E73",
    "Solute": "#CC79A7",
}

HOLDOUT_NAMES = [name for group, name in sorted(GROUP_NAMES.items()) if group != GROUP_TRAIN]
_LABEL_OVERRIDES = {"combo": "Triplet", "extrapolate": "Extrap", "il": "IL"}
HOLDOUT_LABELS = {
    name: _LABEL_OVERRIDES.get(name.removesuffix("_holdout"), name.removesuffix("_holdout").capitalize()) for name in HOLDOUT_NAMES
}
HOLDOUT_COLORS = dict(zip(HOLDOUT_NAMES, ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"], strict=True))

BOX_STYLE = dict(
    showfliers=False,
    linewidth=0.8,
    linecolor="#222222",
    saturation=1,
    medianprops={"color": "#222222", "linewidth": 1.4},
)


def apply_style():
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.title_fontsize": 8,
            "legend.frameon": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.default": "regular",
            "figure.dpi": 200,
            "figure.facecolor": "white",
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def lighten(color, amount=0.5):
    """Blend a colour towards white so dark box edges and medians stay legible."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))


def finish_figure(fig, axis, grid=None):
    if grid:
        axis.grid(True, axis=grid, color="#E4E4E4", linewidth=0.5)
        axis.set_axisbelow(True)
    sns.despine(ax=axis)
    fig.tight_layout(pad=0.4)
    return fig


def data_limits(frame, padding=0.03):
    low = min(frame["y_true"].min(), frame["y_pred"].min())
    high = max(frame["y_true"].max(), frame["y_pred"].max())
    margin = padding * (high - low)
    return low - margin, high + margin


def style_parity_axis(axis, limits):
    axis.plot(limits, limits, color=COLORS["reference"], linewidth=0.8, linestyle="--", zorder=1)
    axis.set(xlim=limits, ylim=limits, xlabel="Actual value", ylabel="Predicted value")
    axis.set_aspect("equal", adjustable="box")
    axis.xaxis.set_major_locator(plt.MaxNLocator(6))
    axis.yaxis.set_major_locator(plt.MaxNLocator(6))


def annotate_metrics(axis, entries):
    """Write one coloured metric line per (label, colour, metrics) entry, top-left."""
    for row, (label, color, metrics) in enumerate(entries):
        prefix = f"{label}: " if label else ""
        axis.text(
            0.04,
            0.96 - 0.065 * row,
            f"{prefix}$R^2$ = {metrics['r2']:.3f}, RMSE = {metrics['rmse']:.3f}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            color=color,
            fontsize=7.5,
        )


def solid_legend(axis, reverse=False, **kwargs):
    handles, labels = axis.get_legend_handles_labels()
    if reverse:
        handles, labels = handles[::-1], labels[::-1]
    kwargs.setdefault("handlelength", 0.8)
    kwargs.setdefault("handletextpad", 0.3)
    legend = axis.legend(handles, labels, **kwargs)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([14])
    return legend


def zero_error_line(axis):
    axis.axhline(0, color=COLORS["reference"], linewidth=0.6, zorder=1)
