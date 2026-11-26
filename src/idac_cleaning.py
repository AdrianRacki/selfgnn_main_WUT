"""Source-level labelling and fitting of infinite-dilution activity coefficient series.

A series is one cation-anion-solute combination (`smiles`). Rows of a series come
from one or more sources (`reference_id`). Every source is judged as a whole, never
point by point, and receives

* ``status``: ``train``, ``test``, ``rejected`` or ``in_review``,
* ``role``: ``leader``, ``sidecar`` or empty,
* ``status_reason``: why the status was assigned.

The only temperature model is

    ln(gamma) = A + B / T

The `C ln T` term is deliberately absent: within the 300-340 K window of these
measurements 1/T and ln T are almost perfectly collinear, and with 5-6 points over
40-50 K the third parameter is not identifiable. It fits noise and ruins
extrapolation.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STATUS_TRAIN = "train"
STATUS_TEST = "test"
STATUS_REJECTED = "rejected"
STATUS_IN_REVIEW = "in_review"
STATUSES = (STATUS_TRAIN, STATUS_TEST, STATUS_REJECTED, STATUS_IN_REVIEW)

ROLE_LEADER = "leader"
ROLE_SIDECAR = "sidecar"
ROLE_NONE = ""

REASON_SINGLE_POINT = "single_point"
REASON_SINGLE_SOURCE = "single_source"
REASON_LEADER = "leader"
REASON_LEADER_TIE = "leader_tie"
REASON_LEADER_UNFITTABLE = "leader_unfittable"
REASON_SIDECAR_COMPATIBLE = "sidecar_compatible"
REASON_SIDECAR_INCOMPATIBLE = "sidecar_incompatible"
REASON_SIDECAR_GAP = "sidecar_gap"
REASON_MANUAL = "manual"
REASON_REVIEW_UNRESOLVED = "review_unresolved"
REASON_LOW_FIT_QUALITY = "low_fit_quality"
REASON_UNFITTABLE = "unfittable"
REASON_INVALID_ROW = "invalid_row"

VERDICT_COMPATIBLE = "compatible"
VERDICT_INCOMPATIBLE = "incompatible"
VERDICT_GAP = "gap"

FIT_TYPE = "A+B/T"
REQUIRED_COLUMNS = ["smiles", "reference_id", "T", "value"]
LABEL_COLUMNS = [
    "status",
    "role",
    "status_reason",
    "smiles_status",
    "rank_decided_by",
    "delta_vs_leader",
    "delta_threshold",
    "gap_k",
]


@dataclass(frozen=True)
class CleaningConfig:
    # Temperature ranges differing by no more than this (K) count as equal when picking the leader.
    range_tolerance_k: float = 5.0
    # Per-series offset tolerance: clip(delta_scale * (max - min of the leader's ln gamma), floor, cap).
    delta_scale: float = 1.0
    delta_floor: float = 0.10
    delta_cap: float = 0.30
    # A sidecar further from the leader range than this fraction of the leader T span goes to review.
    max_gap_fraction: float = 0.5
    # Minimum unique temperatures for the per-source residual sd (diagnostic only).
    min_consistency_points: int = 3


@dataclass(frozen=True)
class FitConfig:
    points: int = 20
    # A fit goes back to review when R2 is defined, R2 < min_r2 and RMSE > review_rmse.
    min_r2: float = 0.5
    review_rmse: float = 0.05


@dataclass
class Source:
    reference_id: str
    temperature: np.ndarray
    value: np.ndarray
    year: float = np.nan
    unique_temperatures: np.ndarray = field(init=False)

    def __post_init__(self):
        self.temperature = np.asarray(self.temperature, dtype=float)
        self.value = np.asarray(self.value, dtype=float)
        self.unique_temperatures = np.unique(self.temperature)

    @property
    def n_rows(self) -> int:
        return len(self.temperature)

    @property
    def n_points(self) -> int:
        return len(self.unique_temperatures)

    @property
    def t_min(self) -> float:
        return float(self.temperature.min())

    @property
    def t_max(self) -> float:
        return float(self.temperature.max())

    @property
    def t_range(self) -> float:
        return self.t_max - self.t_min


@dataclass(frozen=True)
class DeltaResult:
    delta: float
    threshold: float
    gap_k: float
    verdict: str


def reference_year(reference_id) -> float:
    match = re.search(r"(\d{4})[a-z]?$", str(reference_id))
    return float(match.group(1)) if match else np.nan


def chart_filename(smiles: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9]+", "_", smiles).strip("_")[:80]
    digest = hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:12]
    return f"{readable or 'idac_series'}_{digest}.png"


def fit_ab(temperature, value) -> tuple[float, float]:
    """Least-squares fit of value = A + B / T; needs two distinct temperatures."""
    temperature = np.asarray(temperature, dtype=float)
    value = np.asarray(value, dtype=float)
    inverse = np.reciprocal(temperature)
    mean, scale = inverse.mean(), inverse.std()
    if not scale > 0:
        raise ValueError("At least two distinct temperatures are required")
    design = np.column_stack([np.ones(len(value)), (inverse - mean) / scale])
    c0, c1 = np.linalg.lstsq(design, value, rcond=None)[0]
    return float(c0 - c1 * mean / scale), float(c1 / scale)


def evaluate_ab(temperature, coefficient_a, coefficient_b):
    return coefficient_a + coefficient_b / np.asarray(temperature, dtype=float)


def evaluate_derivative(temperature, coefficient_b):
    return -coefficient_b / np.asarray(temperature, dtype=float) ** 2


def residual_sigma(source: Source, cfg: CleaningConfig) -> float:
    """Residual sd of the source's own A + B/T line (NaN if it cannot be judged)."""
    if source.n_points < cfg.min_consistency_points:
        return np.nan
    a, b = fit_ab(source.temperature, source.value)
    residuals = source.value - evaluate_ab(source.temperature, a, b)
    return float(np.sqrt(np.sum(residuals**2) / (source.n_rows - 2)))


def pick_leader(sources: list[Source], cfg: CleaningConfig) -> tuple[Source | None, str]:
    """Leader by temperature range (within tolerance), then unique temperatures, then year.

    Returns (leader, criterion that isolated it) or (None, "tie").
    """
    max_range = max(s.t_range for s in sources)
    candidates = [s for s in sources if s.t_range >= max_range - cfg.range_tolerance_k]
    if len(candidates) == 1:
        return candidates[0], "range"

    max_points = max(s.n_points for s in candidates)
    candidates = [s for s in candidates if s.n_points == max_points]
    if len(candidates) == 1:
        return candidates[0], "points"

    years = [s.year for s in candidates if np.isfinite(s.year)]
    if years:
        candidates = [s for s in candidates if s.year == max(years)]
        if len(candidates) == 1:
            return candidates[0], "year"
    return None, "tie"


def delta_threshold(leader: Source, cfg: CleaningConfig) -> float:
    spread = float(np.ptp(leader.value))
    return float(np.clip(cfg.delta_scale * spread, cfg.delta_floor, cfg.delta_cap))


def offset_test(leader: Source, candidate: Source, cfg: CleaningConfig) -> DeltaResult:
    """Offset of a sidecar from the leader's A + B/T line.

    delta = mean(observed - predicted) over the sidecar rows. The sidecar is compatible
    when |delta| <= delta_threshold(leader). When the T gap between the sidecar and the
    leader exceeds `max_gap_fraction` of the leader span, the extrapolation is too
    uncertain and the verdict is `gap` (sent to review).
    """
    threshold = delta_threshold(leader, cfg)
    a_coef, b_coef = fit_ab(leader.temperature, leader.value)
    delta = float(np.mean(candidate.value - evaluate_ab(candidate.temperature, a_coef, b_coef)))
    gap = max(candidate.t_min - leader.t_max, leader.t_min - candidate.t_max, 0.0)
    if gap > cfg.max_gap_fraction * leader.t_range:
        verdict = VERDICT_GAP
    elif abs(delta) <= threshold:
        verdict = VERDICT_COMPATIBLE
    else:
        verdict = VERDICT_INCOMPATIBLE
    return DeltaResult(delta, threshold, gap, verdict)


def _label(source: Source, status: str, role: str, reason: str, decided_by: str = "", result: DeltaResult | None = None):
    return {
        "reference_id": source.reference_id,
        "status": status,
        "role": role,
        "status_reason": reason,
        "rank_decided_by": decided_by,
        "delta_vs_leader": np.nan if result is None else result.delta,
        "delta_threshold": np.nan if result is None else result.threshold,
        "gap_k": np.nan if result is None else result.gap_k,
    }


SIDECAR_OUTCOME = {
    VERDICT_COMPATIBLE: (STATUS_TRAIN, REASON_SIDECAR_COMPATIBLE),
    VERDICT_INCOMPATIBLE: (STATUS_REJECTED, REASON_SIDECAR_INCOMPATIBLE),
    VERDICT_GAP: (STATUS_IN_REVIEW, REASON_SIDECAR_GAP),
}


def label_series(sources: list[Source], cfg: CleaningConfig, leader_override: str | None = None) -> list[dict]:
    """Label every source of one series."""
    if len(np.unique(np.concatenate([s.temperature for s in sources]))) == 1:
        return [_label(s, STATUS_TEST, ROLE_NONE, REASON_SINGLE_POINT) for s in sources]
    if len(sources) == 1:
        return [_label(sources[0], STATUS_TRAIN, ROLE_NONE, REASON_SINGLE_SOURCE)]

    if leader_override is not None:
        matches = [s for s in sources if s.reference_id == leader_override]
        if not matches:
            raise ValueError(f"Leader override {leader_override!r} is not a source of this series")
        leader, decided_by = matches[0], "manual"
    else:
        leader, decided_by = pick_leader(sources, cfg)
    if leader is None:
        return [_label(s, STATUS_IN_REVIEW, ROLE_NONE, REASON_LEADER_TIE, decided_by) for s in sources]
    if leader.n_points < 2:
        return [_label(s, STATUS_IN_REVIEW, ROLE_NONE, REASON_LEADER_UNFITTABLE, decided_by) for s in sources]

    records = []
    for source in sources:
        if source is leader:
            records.append(_label(source, STATUS_TRAIN, ROLE_LEADER, REASON_LEADER, decided_by))
            continue
        result = offset_test(leader, source, cfg)
        status, reason = SIDECAR_OUTCOME[result.verdict]
        records.append(_label(source, status, ROLE_SIDECAR, reason, decided_by, result))
    return records


def valid_rows(data: pd.DataFrame) -> pd.Series:
    return data[REQUIRED_COLUMNS].notna().all(axis=1)


def label_sources(data: pd.DataFrame, cfg: CleaningConfig | None = None, leader_overrides: dict | None = None) -> pd.DataFrame:
    """One row per (smiles, reference_id) with source statistics and labels.

    `leader_overrides` maps smiles to the reference_id that must lead the series.
    """
    cfg = cfg or CleaningConfig()
    leader_overrides = leader_overrides or {}
    records = []
    for smiles, series in data.loc[valid_rows(data)].groupby("smiles", sort=True):
        sources = [
            Source(reference_id, group["T"], group["value"], reference_year(reference_id))
            for reference_id, group in series.groupby("reference_id", sort=True)
        ]
        labels = label_series(sources, cfg, leader_overrides.get(smiles))
        for source, label in zip(sources, labels, strict=True):
            records.append(
                {
                    "smiles": smiles,
                    **label,
                    "n_rows": source.n_rows,
                    "n_points": source.n_points,
                    "t_min": source.t_min,
                    "t_max": source.t_max,
                    "t_range": source.t_range,
                    "year": source.year,
                    "value_min": float(source.value.min()),
                    "value_max": float(source.value.max()),
                    "source_sigma": residual_sigma(source, cfg),
                    "n_sources": len(sources),
                }
            )
    return update_smiles_status(pd.DataFrame.from_records(records))


def update_smiles_status(grouped: pd.DataFrame) -> pd.DataFrame:
    """Series-level status: test, in_review if any source is, train if any source is, else rejected."""
    grouped = grouped.copy()

    def series_status(statuses: pd.Series) -> str:
        values = set(statuses)
        for status in (STATUS_IN_REVIEW, STATUS_TRAIN, STATUS_TEST):
            if status in values:
                return status
        return STATUS_REJECTED

    grouped["smiles_status"] = grouped.groupby("smiles")["status"].transform(series_status)
    return grouped


def annotate_rows(data: pd.DataFrame, grouped: pd.DataFrame) -> pd.DataFrame:
    """Copy source labels onto the experimental rows; no input row is removed."""
    rows = data.drop(columns=[c for c in LABEL_COLUMNS if c in data.columns])
    labels = grouped[["smiles", "reference_id", *LABEL_COLUMNS]]
    rows = rows.merge(labels, on=["smiles", "reference_id"], how="left", validate="many_to_one").set_axis(data.index)
    invalid = ~valid_rows(data)
    rows.loc[invalid, ["status", "smiles_status"]] = STATUS_REJECTED
    rows.loc[invalid, "status_reason"] = REASON_INVALID_ROW
    rows[["role", "rank_decided_by"]] = rows[["role", "rank_decided_by"]].fillna("")
    return rows


def set_status(grouped: pd.DataFrame, mask: pd.Series, status: str, reason: str) -> pd.DataFrame:
    grouped = grouped.copy()
    grouped.loc[mask, "status"] = status
    grouped.loc[mask, "status_reason"] = reason
    return update_smiles_status(grouped)


def resolve_in_review(grouped: pd.DataFrame, reason: str = REASON_REVIEW_UNRESOLVED) -> pd.DataFrame:
    """Everything still in review is rejected."""
    return set_status(grouped, grouped["status"].eq(STATUS_IN_REVIEW), STATUS_REJECTED, reason)


def cleaning_report(grouped: pd.DataFrame, rows: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    report = {
        "sources_by_status_role": grouped.groupby(["status", "role"]).size().rename("sources").to_frame(),
        "sources_by_reason": grouped.groupby(["status", "status_reason"]).size().rename("sources").to_frame(),
        "smiles_by_status": grouped.drop_duplicates("smiles")["smiles_status"].value_counts().rename("smiles").to_frame(),
        "leader_decided_by": grouped.loc[grouped["n_sources"].gt(1) & grouped["status"].ne(STATUS_TEST)]
        .drop_duplicates("smiles")["rank_decided_by"]
        .value_counts()
        .rename("smiles")
        .to_frame(),
    }
    if rows is not None:
        report["rows_by_status"] = rows["status"].value_counts().rename("rows").to_frame()
    return report


def fit_series(temperature, value) -> dict:
    """A + B/T fit with RMSE, R2 (NaN for constant values) and edge derivatives."""
    temperature = np.asarray(temperature, dtype=float)
    value = np.asarray(value, dtype=float)
    coefficient_a, coefficient_b = fit_ab(temperature, value)
    residuals = value - evaluate_ab(temperature, coefficient_a, coefficient_b)
    residual_sum_squares = float(np.dot(residuals, residuals))
    centered = value - value.mean()
    total_sum_squares = float(np.dot(centered, centered))
    r2 = 1.0 - residual_sum_squares / total_sum_squares if np.ptp(value) > 0 else np.nan
    derivative = evaluate_derivative(np.array([temperature.min(), temperature.max()]), coefficient_b)
    return {
        "coefficient_A": coefficient_a,
        "coefficient_B": coefficient_b,
        "fit_rmse": float(np.sqrt(residual_sum_squares / len(value))),
        "fit_r2": r2,
        "minimum_temperature": float(temperature.min()),
        "maximum_temperature": float(temperature.max()),
        "derivative_at_min_temperature": float(derivative[0]),
        "derivative_at_max_temperature": float(derivative[1]),
    }


def fit_train_series(rows: pd.DataFrame, points: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit A + B/T to all `train` rows of each series and sample `points` temperatures.

    Returns (summary with one row per fitted series, long table of sampled points).
    Series whose train rows have fewer than two unique temperatures are not fitted.
    """
    summaries, curves = [], []
    for smiles, series in rows.loc[rows["status"].eq(STATUS_TRAIN)].groupby("smiles", sort=True):
        temperature = series["T"].to_numpy(float)
        value = series["value"].to_numpy(float)
        unique_temperatures = len(np.unique(temperature))
        if unique_temperatures < 2:
            continue
        summary = {
            "smiles": smiles,
            "fit_type": FIT_TYPE,
            **fit_series(temperature, value),
            "train_rows": len(series),
            "train_sources": series["reference_id"].nunique(),
            "unique_experimental_temperatures": unique_temperatures,
        }
        summaries.append(summary)
        sampled_temperature = np.linspace(temperature.min(), temperature.max(), points)
        sampled_value = evaluate_ab(sampled_temperature, summary["coefficient_A"], summary["coefficient_B"])
        curves.append(
            pd.DataFrame(
                {
                    "smiles": smiles,
                    "point_index": np.arange(points),
                    "physical_temperature": sampled_temperature,
                    "value": sampled_value,
                    "idac": np.exp(sampled_value),
                }
            )
        )
    summary_table = pd.DataFrame.from_records(summaries)
    curve_table = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    if not curve_table.empty:
        curve_table = curve_table.merge(summary_table, on="smiles", how="left", validate="many_to_one")
    return summary_table, curve_table


def low_quality_fits(summary: pd.DataFrame, cfg: FitConfig | None = None) -> pd.Series:
    cfg = cfg or FitConfig()
    return summary["fit_r2"].notna() & summary["fit_r2"].lt(cfg.min_r2) & summary["fit_rmse"].gt(cfg.review_rmse)


def apply_fit_gate(grouped: pd.DataFrame, summary: pd.DataFrame, cfg: FitConfig | None = None) -> pd.DataFrame:
    """Train sources of poorly fitted series go back to review."""
    flagged = set(summary.loc[low_quality_fits(summary, cfg), "smiles"])
    mask = grouped["smiles"].isin(flagged) & grouped["status"].eq(STATUS_TRAIN)
    return set_status(grouped, mask, STATUS_IN_REVIEW, REASON_LOW_FIT_QUALITY)


def reject_unfittable(grouped: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Train sources of series that could not be fitted (fewer than two temperatures) are rejected."""
    fitted = set(summary["smiles"]) if not summary.empty else set()
    mask = grouped["status"].eq(STATUS_TRAIN) & ~grouped["smiles"].isin(fitted)
    return set_status(grouped, mask, STATUS_REJECTED, REASON_UNFITTABLE)


def build_test_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Experimental rows of single-point (test) series and of every source kept for training."""
    return rows.loc[rows["status"].isin([STATUS_TEST, STATUS_TRAIN])].reset_index(drop=True)
