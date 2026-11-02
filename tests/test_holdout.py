import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from holdout import GROUP_COMBO, GROUP_SOLUTE, GROUP_TRAIN, assign_holdout_groups


class AssignHoldoutGroupsTest(unittest.TestCase):
    def test_combo_holdout_uses_triplets_when_solute_fraction_is_positive(self):
        meta = pd.DataFrame(
            {
                "position": range(8),
                "cation": ["c1", "c1", "c1", "c1", "c2", "c2", "c2", "c2"],
                "anion": ["a1", "a1", "a2", "a2", "a1", "a1", "a2", "a2"],
                "solute": ["s1", "s2", "s1", "s2", "s1", "s2", "s1", "s2"],
                "temperature": np.arange(8, dtype=float),
            }
        )
        config = {
            "combo": 0.125,
            "interp": 0.0,
            "cation": 0.0,
            "anion": 0.0,
            "solute": 0.01,
        }

        groups, is_val = assign_holdout_groups(meta, config, seed=42)

        combo_rows = meta.loc[groups == GROUP_COMBO]
        train_rows = meta.loc[~is_val]
        self.assertEqual(len(combo_rows), 1)
        held = combo_rows.iloc[0]
        self.assertFalse(
            (
                (train_rows["cation"] == held["cation"]) & (train_rows["anion"] == held["anion"]) & (train_rows["solute"] == held["solute"])
            ).any()
        )
        for column in ("cation", "anion", "solute"):
            self.assertIn(held[column], set(train_rows[column]))

    def test_combo_holdout_uses_pairs_when_solute_fraction_is_zero(self):
        meta = pd.DataFrame(
            {
                "position": range(8),
                "cation": ["c1", "c1", "c1", "c1", "c2", "c2", "c2", "c2"],
                "anion": ["a1", "a1", "a2", "a2", "a1", "a1", "a2", "a2"],
                "solute": ["s1", "s2", "s1", "s2", "s1", "s2", "s1", "s2"],
                "temperature": np.arange(8, dtype=float),
            }
        )
        config = {
            "combo": 0.125,
            "interp": 0.0,
            "cation": 0.0,
            "anion": 0.0,
            "solute": 0.0,
        }

        groups, _ = assign_holdout_groups(meta, config, seed=42)

        combo_rows = meta.loc[groups == GROUP_COMBO]
        self.assertEqual(len(combo_rows), 2)
        self.assertEqual(combo_rows[["cation", "anion"]].drop_duplicates().shape[0], 1)
        self.assertEqual(set(combo_rows["solute"]), {"s1", "s2"})

    def test_solute_holdout_assigns_complete_solute_identities(self):
        meta = pd.DataFrame(
            {
                "position": range(8),
                "cation": ["c1", "c2", "c1", "c2", "c1", "c2", "c3", "c3"],
                "anion": ["a1", "a2", "a2", "a3", "a1", "a2", "a3", "a4"],
                "solute": ["s1", "s2", "s2", "s3", "s3", "s3", "s4", "s4"],
                "temperature": np.arange(8, dtype=float),
            }
        )
        config = {
            "combo": 0.0,
            "interp": 0.0,
            "cation": 0.0,
            "anion": 0.0,
            "solute": 0.25,
            "popular_quantile": 0.8,
        }

        groups, is_val = assign_holdout_groups(meta, config, seed=42)

        held_solutes = set(meta.loc[groups == GROUP_SOLUTE, "solute"])
        self.assertTrue(held_solutes)
        for solute, positions in meta.groupby("solute").groups.items():
            expected = solute in held_solutes
            self.assertTrue(np.all(is_val[list(positions)] == expected))
        self.assertTrue(np.all(groups[is_val] == GROUP_SOLUTE))

    def test_missing_solute_configuration_and_metadata_preserve_legacy_behavior(self):
        meta = pd.DataFrame(
            {
                "position": range(3),
                "cation": ["c1", "c1", "c2"],
                "anion": ["a1", "a2", "a1"],
                "temperature": [300.0, 310.0, 320.0],
            }
        )

        groups, is_val = assign_holdout_groups(meta, {}, seed=42)

        np.testing.assert_array_equal(groups, np.full(3, GROUP_TRAIN))
        self.assertFalse(is_val.any())


if __name__ == "__main__":
    unittest.main()
