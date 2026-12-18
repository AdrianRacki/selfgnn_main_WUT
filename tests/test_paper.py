import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from paper.data import family_pair_table, join_experimental, join_fit, load_training_results, sample_series, solute_family
from paper.metrics import summarize_runs


def _fit_tables(n: int = 4):
    smiles = [f"s{i}" for i in range(n)]
    y_true = np.linspace(-1.0, 2.0, n)
    predictions = pd.DataFrame({"smiles": smiles, "value": y_true + 0.1, "y_true": y_true})
    clean = pd.DataFrame({"smiles": smiles, "value": y_true, "solute_smiles": [f"sol{i}" for i in range(n)]})
    holdout = pd.DataFrame(
        {
            "position": np.arange(n),
            "cation": "c",
            "anion": "a",
            "solute": clean["solute_smiles"],
            "group": [0, 0, 1, 1],
            "group_name": ["train", "train", "combo_holdout", "combo_holdout"],
            "is_val": [False, False, True, True],
        }
    )
    return predictions, clean, holdout


class TrainingSummaryTest(unittest.TestCase):
    def test_all_versions_are_kept_and_sorted_numerically(self):
        frame = pd.DataFrame(
            {
                "run_name": ["m_v10", "m_v2", "m_v1", "m_v9"],
                "val_R2Score": [0.1, 0.9, 0.5, 0.7],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            frame.to_csv(path, index=False)
            results = load_training_results(path)

        self.assertEqual(results["version"].tolist(), [1, 2, 9, 10])
        row = summarize_runs(results).iloc[0]
        self.assertEqual(row["n_runs"], 4)
        self.assertAlmostEqual(row["mean"], 0.55)
        self.assertEqual(row["versions"], "v1,v2,v9,v10")

    def test_run_name_without_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            pd.DataFrame({"run_name": ["m_v1", "m_final"], "val_R2Score": [0.5, 0.6]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "m_final"):
                load_training_results(path)


class PredictionJoinTest(unittest.TestCase):
    def test_join_fit_aligns_rows_and_computes_errors(self):
        joined = join_fit(*_fit_tables())
        self.assertEqual(joined["partition"].tolist(), ["train", "train", "validation", "validation"])
        np.testing.assert_allclose(joined["error"], 0.1)

    def test_join_fit_rejects_reordered_predictions(self):
        predictions, clean, holdout = _fit_tables()
        with self.assertRaisesRegex(ValueError, "SMILES order"):
            join_fit(predictions.iloc[::-1].reset_index(drop=True), clean, holdout)

    def test_join_fit_rejects_misaligned_holdout(self):
        predictions, clean, holdout = _fit_tables()
        holdout["solute"] = holdout["solute"].iloc[::-1].to_numpy()
        with self.assertRaisesRegex(ValueError, "solutes"):
            join_fit(predictions, clean, holdout)

    def test_join_experimental_rejects_target_mismatch(self):
        predictions, clean, _ = _fit_tables()
        clean.loc[2, "value"] += 0.5
        with self.assertRaisesRegex(ValueError, "y_true"):
            join_experimental(predictions, clean)


class SampleSeriesTest(unittest.TestCase):
    def test_only_series_present_in_both_tables_and_reproducible(self):
        clean = pd.DataFrame({"smiles": ["a", "b", "c", "d"]})
        experimental = pd.DataFrame({"smiles": ["b", "c", "d", "e"]})
        picked = sample_series(clean, experimental, n=2, seed=1)
        self.assertEqual(len(picked), 2)
        self.assertTrue(set(picked) <= {"b", "c", "d"})
        self.assertEqual(picked, sample_series(clean, experimental, n=2, seed=1))
        self.assertEqual(sample_series(clean, experimental, n=10), ["b", "c", "d"])
        self.assertEqual(sample_series(clean, experimental, n=10, exclude=["c"]), ["b", "d"])


class FamilyTest(unittest.TestCase):
    def test_solute_family(self):
        expected = {"CCO": "Alcohol", "CC(C)=O": "Ketone", "c1ccccc1": "Aromatic", "CCCCCC": "Alkane", "ClCCl": "Halogenated", "O": "Water"}
        for smiles, family in expected.items():
            self.assertEqual(solute_family(smiles), family, smiles)

    def test_family_pair_table_counts_systems(self):
        frame = pd.DataFrame({"r": ["a", "a", "a"], "c": ["x", "x", "y"], "smiles": ["s1", "s1", "s2"], "absolute_error": [1.0, 3.0, 5.0]})
        table = family_pair_table(frame, "r", "c").set_index("c")
        self.assertEqual(table.loc["x", "systems"], 1)
        self.assertEqual(table.loc["x", "points"], 2)
        self.assertEqual(table.loc["x", "mae"], 2.0)


if __name__ == "__main__":
    unittest.main()
