"""Decision charts for the IDAC source labelling (one chart per series)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from idac_cleaning import (
    REASON_MANUAL,
    REASON_SIDECAR_COMPATIBLE,
    REASON_SIDECAR_INCOMPATIBLE,
    ROLE_LEADER,
    STATUS_IN_REVIEW,
    STATUS_REJECTED,
    STATUS_TEST,
    STATUS_TRAIN,
    CleaningConfig,
    FitConfig,
    Source,
    chart_filename,
    delta_threshold,
    evaluate_ab,
    fit_ab,
    low_quality_fits,
    reference_year,
    valid_rows,
)

SOURCE_COLORS = plt.get_cmap("tab10").colors
STATUS_MARKERS = {STATUS_TRAIN: "o", STATUS_TEST: "^", STATUS_REJECTED: "X", STATUS_IN_REVIEW: "s"}
STATUS_COLORS = {STATUS_TRAIN: "#16a34a", STATUS_TEST: "#2563eb", STATUS_REJECTED: "#dc2626", STATUS_IN_REVIEW: "#f59e0b"}


def source_label(reference_id, row) -> str:
    role = f"/{row['role']}" if row["role"] else ""
    text = f"{reference_id}: {row['status']}{role} [{row['status_reason']}]\n    {int(row['n_points'])} T, {row['t_range']:.0f} K"
    if row["rank_decided_by"] and row["role"] == ROLE_LEADER:
        text += f", leader by {row['rank_decided_by']}"
    if np.isfinite(row["delta_vs_leader"]):
        text += f", delta {row['delta_vs_leader']:+.3f} (max {row['delta_threshold']:.2f}, gap {row['gap_k']:.0f} K)"
    return text


def plot_source_decision(
    smiles: str,
    data: pd.DataFrame,
    grouped: pd.DataFrame,
    cfg: CleaningConfig | None = None,
    curves: pd.DataFrame | None = None,
    output_path=None,
    show: bool = True,
):
    """Every source with its status, the leader line with the +-delta band and the fitted curve."""
    cfg = cfg or CleaningConfig()
    series = data.loc[data["smiles"].eq(smiles) & valid_rows(data)]
    if series.empty:
        raise ValueError(f"No IDAC series found for SMILES: {smiles}")
    info = grouped.loc[grouped["smiles"].eq(smiles)].set_index("reference_id")

    figure, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    low, high = series["T"].min(), series["T"].max()
    padding = 0.03 * max(high - low, 1.0)
    grid = np.linspace(low - padding, high + padding, 300)

    leaders = info.index[info["role"].eq(ROLE_LEADER)]
    if len(leaders):
        rows = series.loc[series["reference_id"].eq(leaders[0])]
        leader = Source(leaders[0], rows["T"], rows["value"], reference_year(leaders[0]))
        if leader.n_points >= 2:
            a_coef, b_coef = fit_ab(leader.temperature, leader.value)
            centre = evaluate_ab(grid, a_coef, b_coef)
            half_width = delta_threshold(leader, cfg)
            axis.fill_between(
                grid, centre - half_width, centre + half_width, color="#94a3b8", alpha=0.18, label=f"leader +-delta ({half_width:.2f})"
            )
            axis.plot(grid, centre, color="#475569", linestyle="--", linewidth=1.1, label="leader A+B/T, extrapolated")
            inside = (grid >= leader.t_min) & (grid <= leader.t_max)
            axis.plot(grid[inside], centre[inside], color="#111827", linewidth=2.4, label="leader A+B/T")

    for number, (reference_id, group) in enumerate(series.groupby("reference_id", sort=True)):
        row = info.loc[reference_id]
        color = SOURCE_COLORS[number % len(SOURCE_COLORS)]
        rejected = row["status"] == STATUS_REJECTED
        axis.scatter(
            group["T"],
            group["value"],
            color=color,
            marker=STATUS_MARKERS.get(row["status"], "o"),
            s=85 if rejected else 50,
            edgecolors="black",
            linewidths=0.6,
            zorder=4,
            label=source_label(reference_id, row),
        )
        if group["T"].nunique() >= 2:
            a_coef, b_coef = fit_ab(group["T"], group["value"])
            line = np.linspace(group["T"].min(), group["T"].max(), 50)
            axis.plot(line, evaluate_ab(line, a_coef, b_coef), color=color, linestyle=":", linewidth=1.2)

    if curves is not None and not curves.empty:
        fitted = curves.loc[curves["smiles"].eq(smiles)].sort_values("physical_temperature", kind="stable")
        if not fitted.empty:
            first = fitted.iloc[0]
            axis.plot(
                fitted["physical_temperature"],
                fitted["value"],
                color="#dc2626",
                marker="o",
                markersize=3.5,
                linewidth=1.6,
                zorder=5,
                label=(
                    f"fitted: {len(fitted)} points, B = {first['coefficient_B']:.4g} K, "
                    f"RMSE = {first['fit_rmse']:.3g}, R2 = {first['fit_r2']:.3g}"
                ),
            )

    display_smiles = smiles.replace("$", r"\$")
    reasons = ", ".join(sorted(set(info["status_reason"])))
    axis.set_title(f"{display_smiles}\nseries: {info['smiles_status'].iloc[0]} | {reasons}", loc="left", fontsize=10, wrap=True)
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel(r"$\ln\gamma_i^\infty$")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)


def _sample(values, limit, rng) -> list[str]:
    values = sorted(set(values))
    if limit is not None and len(values) > limit:
        values = sorted(str(v) for v in rng.choice(values, size=limit, replace=False))
    return values


def cleaning_gallery_selection(grouped: pd.DataFrame, per_category: int | None = 50, seed: int = 42) -> dict[str, list[str]]:
    """In-review and manual series in full; examples of the automatic decisions otherwise."""
    rng = np.random.default_rng(seed)
    multi = grouped.loc[grouped["n_sources"].gt(1) & grouped["status"].ne(STATUS_TEST)]
    selection = {
        "in_review": _sample(multi.loc[multi["smiles_status"].eq(STATUS_IN_REVIEW), "smiles"], None, rng),
        "manual": _sample(multi.loc[multi["status_reason"].eq(REASON_MANUAL), "smiles"], None, rng),
    }
    for reason in (REASON_SIDECAR_COMPATIBLE, REASON_SIDECAR_INCOMPATIBLE):
        selection[reason] = _sample(multi.loc[multi["status_reason"].eq(reason), "smiles"], per_category, rng)
    leaders = multi.loc[multi["role"].eq(ROLE_LEADER)]
    for criterion in ("range", "points", "year", "manual"):
        selection[f"leader_by_{criterion}"] = _sample(leaders.loc[leaders["rank_decided_by"].eq(criterion), "smiles"], per_category, rng)
    selection["three_or_more_sources"] = _sample(multi.loc[multi["n_sources"].ge(3), "smiles"], per_category, rng)
    return {name: values for name, values in selection.items() if values}


def fit_gallery_selection(
    grouped: pd.DataFrame,
    summary: pd.DataFrame,
    cfg: FitConfig | None = None,
    per_category: int | None = 50,
    seed: int = 42,
) -> dict[str, list[str]]:
    """In-review (low fit quality) and manual series in full; examples of accepted fits otherwise."""
    cfg = cfg or FitConfig()
    rng = np.random.default_rng(seed)
    low_r2 = summary["fit_r2"].lt(cfg.min_r2) & ~low_quality_fits(summary, cfg)
    selection = {
        "in_review": _sample(grouped.loc[grouped["smiles_status"].eq(STATUS_IN_REVIEW), "smiles"], None, rng),
        "manual": _sample(grouped.loc[grouped["status_reason"].eq(REASON_MANUAL), "smiles"], None, rng),
        "low_r2_small_rmse_accepted": _sample(summary.loc[low_r2, "smiles"], per_category, rng),
        "multi_source_fits": _sample(summary.loc[summary["train_sources"].gt(1), "smiles"], per_category, rng),
        "single_source_fits": _sample(summary.loc[summary["train_sources"].eq(1), "smiles"], per_category, rng),
    }
    return {name: values for name, values in selection.items() if values}


def export_gallery(
    selection: dict[str, list[str]],
    output_dir,
    data: pd.DataFrame,
    grouped: pd.DataFrame,
    cfg: CleaningConfig | None = None,
    curves: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Write one chart per selected series into `<output_dir>/<category>/`; old charts are removed."""
    output_dir = Path(output_dir)
    summary = []
    for category, smiles_values in selection.items():
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        for existing_chart in category_dir.glob("*.png"):
            existing_chart.unlink()
        for smiles in smiles_values:
            plot_source_decision(smiles, data, grouped, cfg, curves, category_dir / chart_filename(smiles), show=False)
        summary.append({"category": category, "charts": len(smiles_values), "folder": str(category_dir)})
    return pd.DataFrame(summary)


def plot_cleaning_summary(grouped: pd.DataFrame, output_path=None, show: bool = True):
    multi = grouped.loc[grouped["n_sources"].gt(1) & grouped["status"].ne(STATUS_TEST)]
    sidecars = multi.loc[multi["delta_vs_leader"].notna()]

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    counts = grouped.groupby(["status", "status_reason"]).size().sort_values()
    labels = [f"{status}: {reason}" for status, reason in counts.index]
    colors = [STATUS_COLORS.get(status, "#475569") for status, _ in counts.index]
    axes[0, 0].barh(labels, counts.values, color=colors)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_title("Sources by status and reason (log scale)")
    axes[0, 0].set_xlabel("sources")

    decided = multi.drop_duplicates("smiles")["rank_decided_by"].value_counts().sort_values()
    axes[0, 1].barh(decided.index, decided.values, color="#0f766e")
    axes[0, 1].set_title("Criterion that decided the leader (multi-source series)")
    axes[0, 1].set_xlabel("series")

    ratio = (sidecars["delta_vs_leader"].abs() / sidecars["delta_threshold"]).clip(upper=5)
    bins = np.linspace(0, 5, 41)
    for status in (STATUS_TRAIN, STATUS_REJECTED, STATUS_IN_REVIEW):
        values = ratio.loc[sidecars["status"].eq(status)]
        if len(values):
            axes[1, 0].hist(values, bins=bins, alpha=0.7, color=STATUS_COLORS[status], label=f"{status} ({len(values)})")
    axes[1, 0].axvline(1.0, color="black", linestyle="--", linewidth=1, label="|delta| = threshold")
    axes[1, 0].set_title("Sidecar offset relative to the series threshold (clipped at 5)")
    axes[1, 0].set_xlabel(r"$|\delta| / \delta_{max}$")
    axes[1, 0].legend(frameon=False, fontsize=8)

    thresholds = sidecars.drop_duplicates("smiles")["delta_threshold"]
    axes[1, 1].hist(thresholds, bins=30, color="#475569")
    axes[1, 1].set_title("Per-series delta threshold")
    axes[1, 1].set_xlabel(r"$\delta_{max}$ in $\ln\gamma$")
    axes[1, 1].set_ylabel("series")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
