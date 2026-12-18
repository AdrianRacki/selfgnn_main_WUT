"""Regression metrics, run summaries and holdout composition."""

import numpy as np
import pandas as pd
from scipy import stats

from paper.data import TRIPLET_COLUMNS


def regression_metrics(y_true, y_pred, weights=None):
    y_true = np.asarray(y_true, dtype=float)
    residual = np.asarray(y_pred, dtype=float) - y_true
    n = len(residual)
    if n == 0:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "mse": np.nan, "bias": np.nan}
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    ss_tot = np.sum(w * (y_true - np.sum(w * y_true)) ** 2)
    mse = np.sum(w * residual**2)
    return {
        "n": n,
        "r2": 1 - mse / ss_tot if ss_tot > 0 else np.nan,
        "rmse": np.sqrt(mse),
        "mae": np.sum(w * np.abs(residual)),
        "mse": mse,
        "bias": np.sum(w * residual),
    }


def fit_split_metrics(joined, holdout_names):
    """Metrics for train, each validation holdout and all validation rows together."""
    groups = [("train", joined[~joined["is_val"]])]
    groups += [(name, joined[joined["group_name"] == name]) for name in holdout_names]
    groups.append(("validation", joined[joined["is_val"]]))
    return pd.DataFrame({name: regression_metrics(frame["y_true"], frame["y_pred"]) for name, frame in groups}).T.rename_axis("split")


def _version_label(versions):
    versions = sorted(versions)
    if versions == list(range(versions[0], versions[-1] + 1)):
        return f"v{versions[0]}" if len(versions) == 1 else f"v{versions[0]}-v{versions[-1]}"
    return ",".join(f"v{v}" for v in versions)


def summarize_runs(results, metric_columns=None):
    """Mean, sample std and a one-sample t-test against zero over every run of each model family (no run is discarded)."""
    if metric_columns is None:
        metric_columns = [column for column in results.columns if column.startswith("val_") or column == "train_loss"]
    records = []
    for model_family, frame in results.groupby("model_family", sort=False):
        for metric in metric_columns:
            values = frame[["version", metric]].dropna()
            records.append(
                {
                    "model_family": model_family,
                    "metric": metric,
                    "mean": values[metric].mean(),
                    "std": values[metric].std(ddof=1),
                    "p_value_vs_zero": stats.ttest_1samp(values[metric], popmean=0.0).pvalue if len(values) > 1 else np.nan,
                    "n_runs": len(values),
                    "versions": _version_label(values["version"].tolist()) if len(values) else "",
                }
            )
    return pd.DataFrame(records).sort_values(["metric", "model_family"], kind="stable").reset_index(drop=True)


def holdout_composition(joined, holdout_names):
    """Rows and distinct triplets / ionic liquids / ions / solutes per split."""
    groups = [("train", joined[~joined["is_val"]])]
    groups += [(name, joined[joined["group_name"] == name]) for name in holdout_names]
    groups.append(("validation", joined[joined["is_val"]]))
    records = {
        name: {
            "rows": len(frame),
            "triplets": len(frame.drop_duplicates(TRIPLET_COLUMNS)),
            "ionic_liquids": len(frame.drop_duplicates(["cation", "anion"])),
            "cations": frame["cation"].nunique(),
            "anions": frame["anion"].nunique(),
            "solutes": frame["solute"].nunique(),
        }
        for name, frame in groups
    }
    composition = pd.DataFrame(records).T.rename_axis("split")
    composition.insert(1, "row_pct", 100 * composition["rows"] / len(joined))
    return composition
