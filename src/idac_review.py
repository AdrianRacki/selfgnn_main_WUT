"""Manual review decisions for IDAC sources, stored as YAML keyed by smiles.

A template lists every series that is still `in_review` together with the
information needed to decide (reason, chart file, per-source statistics). Only
three kinds of keys are read back; everything else is informational:

* ``leader`` (cleaning stage only): reference_id that must lead the series; the
  sidecar test is rerun against it.
* ``status`` (series level): ``train``, ``rejected`` or ``test`` for every source
  of the series that is still ``in_review``.
* ``sources.<reference_id>.status``: explicit status of one source; always wins.

Rewriting the template keeps decisions already filled in. Entries whose series is
no longer in review are kept (and marked ``stale``) only if they hold a decision.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from idac_cleaning import (
    REASON_MANUAL,
    STATUS_IN_REVIEW,
    STATUS_REJECTED,
    STATUS_TEST,
    STATUS_TRAIN,
    CleaningConfig,
    chart_filename,
    label_sources,
    update_smiles_status,
    valid_rows,
)

DECISION_STATUSES = (STATUS_TRAIN, STATUS_REJECTED, STATUS_TEST)
STAGE_CLEANING = "cleaning"
STAGE_FIT = "fit"

HEADER = """\
# IDAC manual review ({stage} stage). Generated; filled decisions survive regeneration.
# Fill only these keys (leave null to keep the series in review):
#   leader: <reference_id>          cleaning stage only; reruns the sidecar test against it
#   status: train|rejected|test      applies to every source of the series still in review
#   sources.<ref>.status: train|rejected|test   explicit per-source decision, always wins
#   note: free text
# Everything else is information. Unresolved series are rejected at the start of the fit stage
# (cleaning file) or before the final export (fit file).
"""


def _plain(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return round(value, 4)
    return value


def review_entries(grouped: pd.DataFrame, stage: str, chart_subdir: str = "in_review", fit_summary: pd.DataFrame | None = None) -> dict:
    """Template entries for every series with at least one source in review."""
    fits = fit_summary.set_index("smiles") if fit_summary is not None and not fit_summary.empty else None
    in_review = grouped.loc[grouped["smiles_status"].eq(STATUS_IN_REVIEW)]
    reasons = (
        in_review.loc[in_review["status"].eq(STATUS_IN_REVIEW)]
        .groupby("smiles")["status_reason"]
        .agg(lambda values: ";".join(sorted(set(values))))
    )
    entries = {}
    for smiles in sorted(reasons.index, key=lambda s: (reasons[s], s)):
        entry = {"reason": reasons[smiles], "chart": f"{chart_subdir}/{chart_filename(smiles)}"}
        if fits is not None and smiles in fits.index:
            entry["fit_r2"] = _plain(fits.at[smiles, "fit_r2"])
            entry["fit_rmse"] = _plain(fits.at[smiles, "fit_rmse"])
        if stage == STAGE_CLEANING:
            entry["leader"] = None
        entry["status"] = None
        entry["note"] = ""
        entry["sources"] = {
            str(row.reference_id): {
                "status": None,
                "current": row.status,
                "role": row.role or None,
                "n_points": _plain(row.n_points),
                "t_min": _plain(row.t_min),
                "t_max": _plain(row.t_max),
                "year": None if not np.isfinite(row.year) else int(row.year),
                "delta": _plain(row.delta_vs_leader),
                "threshold": _plain(row.delta_threshold),
            }
            for row in in_review.loc[in_review["smiles"].eq(smiles)].itertuples(index=False)
        }
        entries[smiles] = entry
    return entries


def has_decision(entry: dict) -> bool:
    if entry.get("leader") or entry.get("status"):
        return True
    return any((source or {}).get("status") for source in (entry.get("sources") or {}).values())


def load_review(path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_review_template(
    path,
    grouped: pd.DataFrame,
    stage: str,
    chart_subdir: str = "in_review",
    fit_summary: pd.DataFrame | None = None,
) -> dict:
    """Write or refresh the review file. Returns counts of new, kept and stale entries."""
    path = Path(path)
    existing = load_review(path)
    merged = {}
    counts = {"in_review": 0, "new": 0, "with_decision": 0, "stale": 0}
    for smiles, entry in review_entries(grouped, stage, chart_subdir, fit_summary).items():
        old = existing.get(smiles) or {}
        counts["in_review"] += 1
        counts["new"] += smiles not in existing
        for key in ("leader", "status", "note"):
            if key in entry and old.get(key) not in (None, ""):
                entry[key] = old[key]
        old_sources = old.get("sources") or {}
        for reference_id, source in entry["sources"].items():
            source["status"] = (old_sources.get(reference_id) or {}).get("status")
        counts["with_decision"] += has_decision(entry)
        merged[smiles] = entry
    for smiles, old in existing.items():
        if smiles not in merged and has_decision(old or {}):
            merged[smiles] = {**old, "stale": True}
            counts["stale"] += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(HEADER.format(stage=stage))
        if merged:
            yaml.safe_dump(merged, handle, sort_keys=False, allow_unicode=True, width=1000)
    return counts


def validate_decisions(decisions: dict, references_by_smiles: dict, allow_leader: bool) -> None:
    problems = []
    for smiles, entry in decisions.items():
        entry = entry or {}
        if smiles not in references_by_smiles:
            problems.append(f"unknown smiles: {smiles}")
            continue
        references = references_by_smiles[smiles]
        leader = entry.get("leader")
        if leader is not None:
            if not allow_leader:
                problems.append(f"{smiles}: 'leader' is only allowed in the cleaning review")
            elif leader not in references:
                problems.append(f"{smiles}: leader {leader!r} is not a source of this series")
        if entry.get("status") is not None and entry["status"] not in DECISION_STATUSES:
            problems.append(f"{smiles}: invalid status {entry['status']!r}")
        for reference_id, source in (entry.get("sources") or {}).items():
            status = (source or {}).get("status")
            if reference_id not in references:
                problems.append(f"{smiles}: unknown source {reference_id!r}")
            elif status is not None and status not in DECISION_STATUSES:
                problems.append(f"{smiles}/{reference_id}: invalid status {status!r}")
    if problems:
        raise ValueError("Invalid review decisions:\n  " + "\n  ".join(problems))


def apply_status_decisions(grouped: pd.DataFrame, decisions: dict) -> pd.DataFrame:
    """Series-level status for sources still in review, then explicit per-source statuses."""
    grouped = grouped.copy()
    for smiles, entry in decisions.items():
        entry = entry or {}
        in_series = grouped["smiles"].eq(smiles)
        if entry.get("status"):
            mask = in_series & grouped["status"].eq(STATUS_IN_REVIEW)
            grouped.loc[mask, ["status", "status_reason"]] = [entry["status"], REASON_MANUAL]
        for reference_id, source in (entry.get("sources") or {}).items():
            status = (source or {}).get("status")
            if status:
                mask = in_series & grouped["reference_id"].eq(reference_id)
                grouped.loc[mask, ["status", "status_reason"]] = [status, REASON_MANUAL]
    return update_smiles_status(grouped)


def apply_cleaning_review(data: pd.DataFrame, decisions: dict, cfg: CleaningConfig | None = None) -> pd.DataFrame:
    """Relabel with manual leaders, then apply manual statuses. Returns the grouped table."""
    valid = data.loc[valid_rows(data)]
    references = valid.groupby("smiles")["reference_id"].agg(lambda values: set(values.astype(str))).to_dict()
    validate_decisions(decisions, references, allow_leader=True)
    overrides = {smiles: entry["leader"] for smiles, entry in decisions.items() if entry and entry.get("leader")}
    grouped = label_sources(data, cfg, overrides)
    return apply_status_decisions(grouped, decisions)


def apply_fit_review(grouped: pd.DataFrame, decisions: dict) -> pd.DataFrame:
    references = grouped.groupby("smiles")["reference_id"].agg(lambda values: set(values.astype(str))).to_dict()
    validate_decisions(decisions, references, allow_leader=False)
    return apply_status_decisions(grouped, decisions)
