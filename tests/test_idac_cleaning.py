import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from paper.idac_cleaning import (
    REASON_LEADER_TIE,
    REASON_LEADER_UNFITTABLE,
    REASON_LOW_FIT_QUALITY,
    REASON_REVIEW_UNRESOLVED,
    REASON_SIDECAR_COMPATIBLE,
    REASON_SIDECAR_GAP,
    REASON_SIDECAR_INCOMPATIBLE,
    REASON_SINGLE_POINT,
    REASON_SINGLE_SOURCE,
    VERDICT_COMPATIBLE,
    VERDICT_GAP,
    VERDICT_INCOMPATIBLE,
    CleaningConfig,
    FitConfig,
    Source,
    annotate_rows,
    apply_fit_gate,
    build_test_table,
    delta_threshold,
    fit_ab,
    fit_train_series,
    label_sources,
    offset_test,
    pick_leader,
    reference_year,
    resolve_in_review,
)

CFG = CleaningConfig()


def make_source(reference_id, temperatures, a=-2.0, b=900.0, offset=0.0, noise=0.0, seed=0):
    temperatures = np.asarray(temperatures, dtype=float)
    rng = np.random.default_rng(seed)
    values = a + b / temperatures + offset + rng.normal(0, noise, len(temperatures))
    return Source(reference_id, temperatures, values, reference_year(reference_id))


def make_frame(*sources, smiles="s1"):
    frames = [pd.DataFrame({"smiles": smiles, "reference_id": s.reference_id, "T": s.temperature, "value": s.value}) for s in sources]
    return pd.concat(frames, ignore_index=True)


def labels(grouped, column="status"):
    return grouped.set_index("reference_id")[column].to_dict()


class FitTest(unittest.TestCase):
    def test_recovers_coefficients(self):
        temperatures = np.linspace(300, 340, 6)
        a, b = fit_ab(temperatures, 1.5 + 700.0 / temperatures)
        self.assertAlmostEqual(a, 1.5, places=6)
        self.assertAlmostEqual(b, 700.0, places=4)

    def test_requires_two_temperatures(self):
        with self.assertRaises(ValueError):
            fit_ab([300.0, 300.0], [1.0, 1.1])

    def test_reference_year(self):
        self.assertEqual(reference_year("bahlmann-2009"), 2009.0)
        self.assertEqual(reference_year("foco-2006b"), 2006.0)
        self.assertTrue(np.isnan(reference_year("unknown")))


class PickLeaderTest(unittest.TestCase):
    def test_wider_range_wins_even_with_fewer_points(self):
        wide_few = make_source("a-2005", [290, 340, 390])
        narrow_many = make_source("b-2010", np.linspace(300, 320, 9))
        self.assertEqual(pick_leader([narrow_many, wide_few], CFG), (wide_few, "range"))

    def test_ranges_within_tolerance_fall_through_to_points(self):
        fewer = make_source("a-2010", np.linspace(300, 344, 5))
        more = make_source("b-2005", np.linspace(300, 340, 8))
        self.assertEqual(pick_leader([fewer, more], CFG), (more, "points"))

    def test_newer_year_then_tie(self):
        old = make_source("a-2005", np.linspace(300, 340, 6))
        new = make_source("b-2012", np.linspace(300, 340, 6))
        self.assertEqual(pick_leader([old, new], CFG), (new, "year"))
        same_year = make_source("c-2012a", np.linspace(300, 340, 6))
        self.assertEqual(pick_leader([old, new, same_year], CFG), (None, "tie"))

    def test_tolerance_is_measured_from_the_widest_range(self):
        # 40 K and 44 K are within 5 K, but 36 K is not within 5 K of 44 K.
        a = make_source("a-2020", np.linspace(300, 336, 9))
        b = make_source("b-2005", np.linspace(300, 340, 5))
        c = make_source("c-2004", np.linspace(300, 344, 5))
        self.assertEqual(pick_leader([a, b, c], CFG), (b, "year"))


class OffsetTestTest(unittest.TestCase):
    def test_threshold_follows_leader_spread_within_floor_and_cap(self):
        flat = make_source("a-2005", np.linspace(300, 340, 5), b=10.0)
        steep = make_source("b-2005", np.linspace(300, 340, 5), b=5000.0)
        medium = make_source("c-2005", [300.0, 340.0], a=0.0, b=0.0)
        medium.value = np.array([0.0, 0.2])
        self.assertEqual(delta_threshold(flat, CFG), CFG.delta_floor)
        self.assertEqual(delta_threshold(steep, CFG), CFG.delta_cap)
        self.assertAlmostEqual(delta_threshold(medium, CFG), 0.2)

    def test_overlapping_sidecar_is_tested_against_leader(self):
        leader = make_source("a-2005", np.linspace(290, 340, 6), b=200.0)
        close = make_source("b-2006", np.linspace(300, 330, 4), b=200.0, offset=0.05)
        far = make_source("c-2006", np.linspace(300, 330, 4), b=200.0, offset=0.5)
        result = offset_test(leader, close, CFG)
        self.assertEqual(result.verdict, VERDICT_COMPATIBLE)
        self.assertAlmostEqual(result.delta, 0.05, places=6)
        self.assertEqual(result.gap_k, 0.0)
        self.assertEqual(offset_test(leader, far, CFG).verdict, VERDICT_INCOMPATIBLE)

    def test_large_gap_goes_to_review(self):
        leader = make_source("a-2005", [290, 300, 310])
        candidate = make_source("b-2006", [330, 335])
        result = offset_test(leader, candidate, CFG)
        self.assertEqual(result.verdict, VERDICT_GAP)
        self.assertAlmostEqual(result.gap_k, 20.0)


class LabelSourcesTest(unittest.TestCase):
    def test_single_point_series_is_test(self):
        grouped = label_sources(make_frame(make_source("a-2005", [300.0]), make_source("b-2006", [300.0])))
        self.assertEqual(set(grouped["status"]), {"test"})
        self.assertEqual(set(grouped["status_reason"]), {REASON_SINGLE_POINT})

    def test_single_source_series_is_train_without_role(self):
        grouped = label_sources(make_frame(make_source("a-2005", np.linspace(300, 340, 5))))
        self.assertEqual(grouped.iloc[0][["status", "role", "status_reason"]].tolist(), ["train", "", REASON_SINGLE_SOURCE])

    def test_leader_and_sidecars(self):
        leader = make_source("a-2005", np.linspace(290, 340, 6))
        good = make_source("b-2010", np.linspace(300, 330, 4), offset=0.02)
        bad = make_source("c-2010", np.linspace(300, 330, 4), offset=0.8)
        grouped = label_sources(make_frame(leader, good, bad))
        self.assertEqual(labels(grouped), {"a-2005": "train", "b-2010": "train", "c-2010": "rejected"})
        self.assertEqual(labels(grouped, "role"), {"a-2005": "leader", "b-2010": "sidecar", "c-2010": "sidecar"})
        self.assertEqual(labels(grouped, "status_reason")["c-2010"], REASON_SIDECAR_INCOMPATIBLE)
        self.assertEqual(labels(grouped, "status_reason")["b-2010"], REASON_SIDECAR_COMPATIBLE)
        self.assertEqual(set(grouped["smiles_status"]), {"train"})

    def test_tie_keeps_all_sources_in_review(self):
        first = make_source("a-2012a", np.linspace(300, 340, 6))
        second = make_source("b-2012b", np.linspace(300, 340, 6), offset=0.4)
        grouped = label_sources(make_frame(first, second))
        self.assertEqual(set(grouped["status"]), {"in_review"})
        self.assertEqual(set(grouped["role"]), {""})
        self.assertEqual(set(grouped["status_reason"]), {REASON_LEADER_TIE})

    def test_leader_with_one_temperature_cannot_be_fitted(self):
        grouped = label_sources(make_frame(make_source("a-2005", [300.0]), make_source("b-2010", [320.0])))
        self.assertEqual(set(grouped["status_reason"]), {REASON_LEADER_UNFITTABLE})

    def test_gap_sidecar_puts_series_in_review(self):
        grouped = label_sources(make_frame(make_source("a-2005", [290, 300, 310]), make_source("b-2006", [340, 345])))
        self.assertEqual(labels(grouped, "status_reason")["b-2006"], REASON_SIDECAR_GAP)
        self.assertEqual(set(grouped["smiles_status"]), {"in_review"})

    def test_leader_override(self):
        wide = make_source("a-2005", np.linspace(290, 340, 6))
        narrow = make_source("b-2010", np.linspace(300, 330, 4), offset=0.8)
        grouped = label_sources(make_frame(wide, narrow), leader_overrides={"s1": "b-2010"})
        self.assertEqual(labels(grouped, "role"), {"a-2005": "sidecar", "b-2010": "leader"})
        self.assertEqual(labels(grouped), {"a-2005": "rejected", "b-2010": "train"})
        self.assertEqual(set(grouped["rank_decided_by"]), {"manual"})

    def test_annotate_rows_keeps_invalid_rows_as_rejected(self):
        frame = make_frame(make_source("a-2005", np.linspace(300, 340, 5)))
        frame.loc[0, "value"] = np.nan
        rows = annotate_rows(frame, label_sources(frame))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows.loc[0, ["status", "status_reason"]].tolist(), ["rejected", "invalid_row"])
        self.assertTrue(rows.loc[1:, "status"].eq("train").all())


class FitStageTest(unittest.TestCase):
    def test_generates_points_on_a_line_in_inverse_temperature(self):
        frame = make_frame(make_source("a-2005", np.linspace(300, 340, 5), a=1.0, b=500.0))
        summary, curves = fit_train_series(annotate_rows(frame, label_sources(frame)), points=20)
        self.assertEqual(len(curves), 20)
        self.assertEqual(len(summary), 1)
        np.testing.assert_allclose(summary["coefficient_A"], 1.0, atol=1e-6)
        np.testing.assert_allclose(curves["value"], 1.0 + 500.0 / curves["physical_temperature"], atol=1e-6)
        self.assertAlmostEqual(curves["physical_temperature"].min(), 300.0)
        self.assertAlmostEqual(curves["physical_temperature"].max(), 340.0)
        np.testing.assert_allclose(summary["fit_r2"], 1.0)

    def test_only_train_rows_are_fitted(self):
        leader = make_source("a-2005", np.linspace(290, 340, 6), a=1.0, b=500.0)
        rejected = make_source("b-2010", np.linspace(300, 330, 4), a=1.0, b=500.0, offset=0.8)
        frame = make_frame(leader, rejected)
        summary, _ = fit_train_series(annotate_rows(frame, label_sources(frame)))
        self.assertEqual(summary["train_rows"].iloc[0], 6)
        np.testing.assert_allclose(summary["fit_rmse"], 0.0, atol=1e-12)

    def test_r2_is_undefined_for_constant_observations(self):
        frame = make_frame(make_source("a-2005", [300, 320, 340], a=2.0, b=0.0))
        summary, _ = fit_train_series(annotate_rows(frame, label_sources(frame)))
        self.assertTrue(summary["fit_r2"].isna().all())

    def test_gate_needs_low_r2_and_high_rmse(self):
        noisy = make_frame(make_source("a-2005", np.linspace(300, 340, 6), b=10.0, noise=0.2), smiles="noisy")
        flat = make_frame(make_source("a-2005", np.linspace(300, 340, 6), b=10.0, noise=0.01), smiles="flat")
        frame = pd.concat([noisy, flat], ignore_index=True)
        grouped = label_sources(frame)
        summary, _ = fit_train_series(annotate_rows(frame, grouped))
        self.assertTrue((summary["fit_r2"] < 0.5).all())
        gated = apply_fit_gate(grouped, summary, FitConfig())
        self.assertEqual(labels(gated.loc[gated["smiles"].eq("noisy")])["a-2005"], "in_review")
        self.assertEqual(labels(gated.loc[gated["smiles"].eq("noisy")], "status_reason")["a-2005"], REASON_LOW_FIT_QUALITY)
        self.assertEqual(labels(gated.loc[gated["smiles"].eq("flat")])["a-2005"], "train")

    def test_resolve_and_test_table(self):
        tie = make_frame(make_source("a-2012a", np.linspace(300, 340, 6)), make_source("b-2012b", np.linspace(300, 340, 6)))
        single = make_frame(make_source("c-2005", [300.0]), smiles="single")
        train = make_frame(make_source("d-2005", np.linspace(300, 340, 3)), smiles="train")
        frame = pd.concat([tie, single, train], ignore_index=True)
        grouped = resolve_in_review(label_sources(frame))
        self.assertEqual(set(grouped.loc[grouped["smiles"].eq("s1"), "status_reason"]), {REASON_REVIEW_UNRESOLVED})
        table = build_test_table(annotate_rows(frame, grouped))
        self.assertEqual(table["status"].value_counts().to_dict(), {"train": 3, "test": 1})


if __name__ == "__main__":
    unittest.main()
