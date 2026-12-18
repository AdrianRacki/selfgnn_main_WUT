# IDAC data cleaning and refitting pipeline

Notebook: `notebooks/clean_data_idac.ipynb`. Logic: `src/idac_cleaning.py`. Tests: `tests/test_idac_cleaning.py`.

The previous RANSAC-based pipeline (V1/V2/V3 diagnostics, `A + B/T + C ln T`) is described in `IDAC_old_ransac.md`.
It was replaced because its tolerance (1.5 x median |Δy| between adjacent temperatures) scaled with the series range
rather than with the experimental noise, and it let through systematically disagreeing publications.

## 1. Principles

* A **series** is one `smiles` (ionic liquid + solute). A **source** is one `reference_id` inside a series.
  Every series is cleaned independently; there is no global source reliability.
* Cleaning decides **per source**, never per single point. A publication is kept or rejected as a whole.
* The only model is `ln γ = A + B/T`.
  `C ln T` is deliberately not used: over 300-340 K, 1/T and ln T are almost collinear, and with 5-6 points
  spanning 40-50 K the third parameter is not identifiable (it fits noise and extrapolates badly).

## 2. Per-series algorithm

1. **Single source** - kept as is.
2. **Two or more sources** - sources are ranked with a cascade (first decisive criterion wins):
   1. sources with ≥ 5 unique temperatures go first;
   2. larger temperature range (differences ≤ 5 K count as equal);
   3. more unique temperatures, then more rows;
   4. newer publication year (parsed from `reference_id`, e.g. `smith-2014a`); equal years are a tie.
   Internal consistency (residual sd) is not used for ranking: with 3-6 points it is too noisy to be a reliable
   criterion. It is still reported as `source_sigma`.
   Non-transitive cycles caused by tolerances are kept as ties.
3. **Tier 0 (co-leaders)** are all kept. If there is more than one, the series is flagged `tied_kept_both`.
4. Every lower-ranked source is compared with the kept set:
   * its temperature range **overlaps** a kept source (≥ 5 K, or nested) -> `rejected_overlap`;
   * ranges are **disjoint** -> offset test (section 3) decides: `compatible_disjoint` (kept),
     `rejected_incompatible`, or `rejected_undetermined` (rejected by default,
     `undetermined_policy="keep"` changes this).
5. Series with < 2 unique retained temperatures cannot be fitted with A and B and are dropped
   (`series_dropped_reason`). Exactly 2 unique temperatures -> flag `exact_fit_2_points`.
6. The final `A, B` is fitted on all retained rows.

## 3. Extrapolation gate (disjoint ranges only)

Fit `ln γ = A + B/T` to all kept rows, predict it at the candidate's temperatures and take
`δ = mean(y_obs − ŷ)` (ln γ). The gap is the distance in T between the candidate and the kept sources
(0 if they touch or overlap by < 5 K). With `δ_max = 0.15` and `max_gap_fraction = 0.5`:

* gap > `max_gap_fraction` × (kept T span), or kept rows do not determine A and B -> undetermined;
* otherwise |δ| ≤ δ_max -> compatible, |δ| > δ_max -> incompatible.

There is no interval or noise model: the extrapolation is trusted only when the gap is short compared with the
kept range. δ, the gap and the verdict are stored for all non-leader sources as a diagnostic, also for overlapping losers.

## 4. Outputs (`results/`, git-ignored)

| File | Content |
|---|---|
| `idac_clean.csv` | all rows with `source_status`, `rank_decided_by`, `delta_vs_kept`, `gap_k`, `delta_verdict`, `source_points`, `source_t_range`, `source_sigma`, `source_excluded`, `n_sources`, `n_kept_sources`, `unique_retained_temperatures`, `series_flag`, `series_dropped_reason`, `retained` |
| `idac_clean_sources.csv` | one row per (series, source) |
| `idac_clean_series.csv` | one row per series |
| `idac_fitted_20_points.csv` | 20 equally spaced points per fitted series; `fit_type="A+B/T"`, `coefficient_A`, `coefficient_B`, `fit_rmse`, `retained_sources`, derivatives, `series_flag`, `source="source_cleaned_IDAC_fit"` |
| `idac_final.csv` | final dataset after cation/anion family merges (same schema as before) |
| `idac_source_charts/<category>/` | verification plots (see below) |
| `idac_cleaning_summary.png`, `idac_fitted_example.png` | summary figures |

`results/idac_final.csv` is **not** written to `data/raw/`. The training configs read `data/raw/idac_final.csv`;
copy it manually and delete `data/processed/processed_idac_final_*.pt` before retraining.

## 5. Verification plots

Categories in `results/idac_source_charts/`: `disjoint_compatible_disjoint`, `disjoint_rejected_incompatible`,
`disjoint_rejected_undetermined`, `overlap_decided_by_{min_points,range,points,year}`,
`tied_kept_both_ALL` (every residual tie), `three_or_more_sources`, `dropped_fewer_than_2_temperatures`.
Each plot shows sources (marker = status, label = decision criterion and offset and gap), the combined fit within kept
ranges, its extrapolation and the 95 % prediction band.

## 6. Limitations

* Tied co-leaders are both kept, so the combined fit averages between them when they disagree (see `tied_kept_both_ALL`).
* A lower-ranked source that partly overlaps a kept one is rejected entirely, not trimmed.
* `δ_max` is a modelling choice; the notebook prints a sensitivity table (0.10 / 0.15 / 0.20 / 0.30).
* The model assumes `ln γ` is linear in 1/T, which is adequate for the narrow ranges in this dataset but not for wide ones.
