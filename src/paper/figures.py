"""Paper figures. Every function returns the figure; saving and showing is left to the caller."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from paper.metrics import regression_metrics
from paper.style import (
    BOX_SIZE,
    BOX_STYLE,
    CATEGORY_COLORS,
    COLORS,
    DOUBLE_COL,
    HIST_SIZE,
    HOLDOUT_COLORS,
    HOLDOUT_LABELS,
    HOLDOUT_NAMES,
    PARITY_SIZE,
    annotate_metrics,
    data_limits,
    finish_figure,
    lighten,
    solid_legend,
    style_parity_axis,
    zero_error_line,
)

HIST_STYLE = dict(stat="density", element="step", alpha=0.3, linewidth=1.0)


def _corner_text(axis, text):
    axis.text(0.96, 0.04, text, transform=axis.transAxes, ha="right", va="bottom", fontsize=7.5)


CUT = 100


def _style_tail_axis(axis, tail, values):
    """Broken-axis stub: no bars, only the maximum and the share of data beyond the cut."""
    share = (values > CUT).mean() * 100
    tail.set_xlim(0, 1)
    tail.set_xticks([0.5])
    tail.set_xticklabels([f"{values.max():,.0f}"])
    tail.tick_params(left=False, labelleft=False)
    tail.set_ylabel("")
    tail.text(0.5, 0.5, f"{share:.1f}% of data\n> {CUT}", transform=tail.transAxes, rotation=90, ha="center", va="center", fontsize=7.5)
    sns.despine(ax=tail, left=True)
    marks = dict(marker=[(-1, -1.5), (1, 1.5)], markersize=8, linestyle="none", color="k", clip_on=False)
    axis.plot([1], [0], transform=axis.transAxes, **marks)
    tail.plot([0], [0], transform=tail.transAxes, **marks)


def plot_value_distributions(comparison, binwidth=0.5):
    """Two histograms sharing one y-range: raw γ∞ of the original data and ln γ∞ of the clean data.

    Returns ``{"Original": fig, "Clean": fig}``. The original data has a broken x-axis:
    [0, 100] plus a stub giving the maximum and the share above 100.
    """
    specs = [
        ("Original", "gamma", r"$\gamma^\infty$", COLORS["raw"]),
        ("Clean", "ln_gamma", r"ln $\gamma^\infty$", COLORS["processed"]),
    ]
    figures = {}
    for dataset, column, xlabel, color in specs:
        values = comparison.loc[comparison["dataset"] == dataset, column].dropna()
        tail = None
        if dataset == "Original":
            fig, (axis, tail) = plt.subplots(1, 2, figsize=HIST_SIZE, sharey=True, gridspec_kw={"width_ratios": [6, 1]})
        else:
            fig, axis = plt.subplots(figsize=HIST_SIZE)
        sns.histplot(x=values, binwidth=binwidth, color=color, ax=axis, **HIST_STYLE)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Density")
        if tail is not None:
            axis.set_xlim(0, CUT)
            _style_tail_axis(axis, tail, values)
        axis.text(0.96, 0.96, f"{dataset} data (n = {len(values):,})", transform=axis.transAxes, ha="right", va="top", fontsize=7.5)
        figures[dataset] = fig
    top = max(fig.axes[0].get_ylim()[1] for fig in figures.values())
    for fig in figures.values():
        fig.axes[0].set_ylim(0, top)
        finish_figure(fig, fig.axes[0])
        if len(fig.axes) > 1:
            fig.subplots_adjust(wspace=0.12)
    return figures


def plot_temperature_distribution(comparison):
    fig, axis = plt.subplots(figsize=HIST_SIZE)
    sns.histplot(
        data=comparison,
        x="temperature",
        hue="dataset",
        hue_order=["Original", "Clean"],
        palette={"Original": COLORS["raw"], "Clean": COLORS["processed"]},
        common_norm=False,
        binwidth=5,
        ax=axis,
        **HIST_STYLE,
    )
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel("Density")
    axis.set_xlim(250, 450)
    sns.move_legend(axis, "upper right", title=None, frameon=False)
    return finish_figure(fig, axis)


def plot_parity_train_validation(joined, seed=42):
    fig, axis = plt.subplots(figsize=PARITY_SIZE)
    # Validation is drawn first and the tight train cloud on top, so both stay visible.
    for partition, sample_size, size, alpha in (("validation", 15000, 3, 0.45), ("train", 8000, 1.5, 0.3)):
        frame = joined[joined["partition"] == partition]
        sample = frame.sample(n=min(sample_size, len(frame)), random_state=seed)
        sns.scatterplot(
            data=sample,
            x="y_true",
            y="y_pred",
            color=COLORS[partition],
            s=size,
            alpha=alpha,
            linewidth=0,
            rasterized=True,
            ax=axis,
            label=f"{partition.capitalize()}",
        )
    style_parity_axis(axis, data_limits(joined))
    solid_legend(axis, reverse=True, loc="lower right")
    return finish_figure(fig, axis)


def plot_parity(frame, color, limits=None, sample_size=10000, seed=42, annotate=False):
    """Single-colour parity plot of a (sub-sampled) frame; optionally annotated with R² and RMSE of the full frame."""
    shown = frame.sample(n=min(sample_size, len(frame)), random_state=seed)
    fig, axis = plt.subplots(figsize=PARITY_SIZE)
    sns.scatterplot(data=shown, x="y_true", y="y_pred", color=color, s=3, alpha=0.4, linewidth=0, rasterized=True, ax=axis)
    style_parity_axis(axis, limits or data_limits(frame))
    if annotate:
        annotate_metrics(axis, [(None, COLORS["reference"], regression_metrics(frame["y_true"], frame["y_pred"]))])
    return finish_figure(fig, axis)


def plot_triplet_parity(triplets, holdout_names=HOLDOUT_NAMES):
    fig, axis = plt.subplots(figsize=PARITY_SIZE)
    for name in holdout_names:
        subset = triplets[triplets["group_name"] == name]
        if subset.empty:
            continue
        sns.scatterplot(
            data=subset,
            x="y_true",
            y="y_pred",
            color=HOLDOUT_COLORS[name],
            s=7,
            alpha=0.6,
            linewidth=0,
            rasterized=True,
            ax=axis,
            label=HOLDOUT_LABELS[name],
        )
    style_parity_axis(axis, data_limits(triplets))
    solid_legend(axis, loc="lower right", title="Holdout")
    return finish_figure(fig, axis)


def plot_holdout_error_box(validation, holdout_names=HOLDOUT_NAMES):
    order = [name for name in holdout_names if (validation["group_name"] == name).any()]
    counts = validation["group_name"].value_counts()
    fig, axis = plt.subplots(figsize=BOX_SIZE)
    sns.boxplot(
        data=validation,
        x="group_name",
        y="error",
        order=order,
        hue="group_name",
        hue_order=order,
        palette={name: lighten(HOLDOUT_COLORS[name]) for name in order},
        legend=False,
        width=0.6,
        ax=axis,
        **BOX_STYLE,
    )
    zero_error_line(axis)
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels([f"{HOLDOUT_LABELS[name]}\n(n={counts[name]:,})" for name in order])
    axis.set_xlabel("Validation holdout")
    axis.set_ylabel("Prediction error")
    return finish_figure(fig, axis, grid="y")


def plot_category_box(errors, category_label):
    """Box plot of errors for the five most frequent values of ``category_label`` plus 'other' (see data.category_errors)."""
    frame = errors[errors["category_group"] == category_label]
    counts = frame["category"].value_counts()
    order = [name for name in counts.index if name != "other"] + (["other"] if "other" in counts else [])
    fig, axis = plt.subplots(figsize=BOX_SIZE)
    sns.boxplot(
        data=frame,
        x="category",
        y="error",
        order=order,
        color=lighten(CATEGORY_COLORS[category_label]),
        width=0.6,
        ax=axis,
        **BOX_STYLE,
    )
    zero_error_line(axis)
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels(
        [f"{name}\n(n={counts[name]:,})" for name in order],
        rotation=30,
        ha="right",
        rotation_mode="anchor",
        fontsize=7,
    )
    axis.set_xlabel(f"{category_label} (five most frequent + other)")
    axis.set_ylabel("Prediction error")
    return finish_figure(fig, axis, grid="y")


def _category_order(frame):
    counts = frame["category"].value_counts()
    return counts, [name for name in counts.index if name != "other"] + (["other"] if "other" in counts else [])


def _category_ticks(axis, counts, order, category_label):
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels(
        [f"{name}\n(n={counts[name]:,})" for name in order],
        rotation=30,
        ha="right",
        rotation_mode="anchor",
        fontsize=7,
    )
    axis.set_xlabel(f"{category_label} (five most frequent + other)")


ACCURACY_BINS = [("Wrong (0)", 0, "#D55E00"), ("Correct (1)", 1, "#009E73")]


def plot_category_accuracy_bins(accuracy, category_label):
    """Stacked bar of the share of triplets per category whose predicted ln(gamma) vs 1/T slope sign is wrong or correct."""
    frame = accuracy[accuracy["category_group"] == category_label]
    counts, order = _category_order(frame)
    fig, axis = plt.subplots(figsize=BOX_SIZE)
    bottom = np.zeros(len(order))
    for label, value, color in ACCURACY_BINS:
        shares = np.array([(frame.loc[frame["category"] == name, "accuracy"] == value).mean() for name in order])
        axis.bar(range(len(order)), shares, bottom=bottom, width=0.6, color=color, edgecolor="#222222", linewidth=0.6, label=label)
        bottom += shares
    _category_ticks(axis, counts, order, category_label)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Share of triplets")
    axis.legend(title="Slope sign", fontsize=6, title_fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return finish_figure(fig, axis, grid="y")


def plot_split_temperature_distribution(joined):
    """Observed temperature (K) distribution of train versus validation rows."""
    frame = joined[["og_temperature", "partition"]].assign(partition=lambda d: d["partition"].str.capitalize())
    fig, axis = plt.subplots(figsize=HIST_SIZE)
    sns.histplot(
        data=frame,
        x="og_temperature",
        hue="partition",
        hue_order=["Train", "Validation"],
        palette={"Train": COLORS["train"], "Validation": COLORS["validation"]},
        common_norm=False,
        binwidth=5,
        ax=axis,
        **HIST_STYLE,
    )
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel("Density")
    sns.move_legend(axis, "upper right", title=None, frameon=False)
    return finish_figure(fig, axis)


def plot_series_grid(smiles_values, clean, experimental, ncols=5):
    """Per-series panels of ln γ∞ against T: experimental points, fitted curve and predictions at the experimental points.

    ``clean`` is the fitted dataset (``value``) and ``experimental`` the joined experimental predictions (``y_true``, ``y_pred``).
    """
    nrows = -(-len(smiles_values) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL, 1.45 * nrows), sharex=True, squeeze=False)
    for axis, smiles in zip(axes.flat, smiles_values, strict=False):
        fitted = clean[clean["smiles"] == smiles].sort_values("og_temperature", kind="stable")
        measured = experimental[experimental["smiles"] == smiles].sort_values("og_temperature", kind="stable")
        axis.plot(fitted["og_temperature"], fitted["value"], color=COLORS["processed"], linewidth=1.0, label="Fitted", zorder=2)
        axis.scatter(
            measured["og_temperature"],
            measured["y_true"],
            s=7,
            facecolor="none",
            edgecolor=COLORS["experimental"],
            linewidth=0.6,
            label="Experimental",
            zorder=3,
        )
        axis.scatter(
            measured["og_temperature"], measured["y_pred"], s=5, marker="x", color=COLORS["raw"], linewidth=0.6, label="Predicted", zorder=4
        )
        ids = fitted.iloc[0] if len(fitted) else measured.iloc[0]
        axis.set_title(f"{ids['cation_id']} | {ids['anion_id']} | {ids['solute_id']}", fontsize=5.5, pad=2)
        axis.tick_params(labelsize=5.5)
    for axis in axes.flat[len(smiles_values) :]:
        axis.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel(r"ln $\gamma^\infty$", fontsize=6.5)
    for axis in axes[-1]:
        axis.set_xlabel("T (K)", fontsize=6.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 1 - 0.35 / nrows))
    for axis in axes.flat:
        sns.despine(ax=axis)
    return fig


def plot_family_heatmap(table, row_column, column_column, row_label, column_label):
    """Heatmap of mean absolute error per family pair, annotated with the MAE and the number of systems (n)."""
    mae = table.pivot(index=row_column, columns=column_column, values="mae")
    systems = table.pivot(index=row_column, columns=column_column, values="systems")
    mae = mae.loc[systems.sum(axis=1).sort_values(ascending=False).index, systems.sum().sort_values(ascending=False).index]
    systems = systems.reindex_like(mae)
    labels = mae.round(2).astype(str) + "\n(" + systems.fillna(0).astype(int).astype(str) + ")"
    labels = labels.where(mae.notna(), "")
    fig, axis = plt.subplots(figsize=(DOUBLE_COL * 1.1, 0.20 * len(mae) + 1.0))
    sns.heatmap(
        mae,
        annot=labels,
        fmt="",
        annot_kws={"fontsize": 4.5},
        cmap="viridis_r",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": r"Mean absolute error of ln $\gamma^\infty$", "shrink": 0.8},
        ax=axis,
    )
    axis.set_xlabel(f"{column_label} family")
    axis.set_ylabel(f"{row_label} family")
    axis.tick_params(axis="x", rotation=40, labelsize=6.5)
    plt.setp(axis.get_xticklabels(), ha="right", rotation_mode="anchor")
    axis.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout(pad=0.4)
    return fig
