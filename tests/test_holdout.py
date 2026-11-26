import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from holdout import GROUP_COMBO, GROUP_EXTRAPOLATE, GROUP_IL, GROUP_SOLUTE, GROUP_TRAIN, assign_holdout_groups


def _il_grid(n_cations: int = 3, n_anions: int = 3, n_solutes: int = 3) -> pd.DataFrame:
    rows = [(f"c{c}", f"a{a}", f"s{s}") for c in range(n_cations) for a in range(n_anions) for s in range(n_solutes)]
    meta = pd.DataFrame(rows, columns=["cation", "anion", "solute"])
    meta.insert(0, "position", range(len(meta)))
    meta["temperature"] = 300.0
    return meta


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
            "extrapolate": 0.0,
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
            "extrapolate": 0.0,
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
            "extrapolate": 0.0,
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

    def test_il_holdout_assigns_complete_unseen_ils_with_seen_components(self):
        meta = _il_grid()
        # Make c0/a0 the most popular IL (extra solutes) so it is never held out.
        extra = pd.DataFrame({"cation": "c0", "anion": "a0", "solute": ["s3", "s4"], "temperature": 300.0})
        extra.insert(0, "position", range(len(meta), len(meta) + len(extra)))
        meta = pd.concat([meta, extra], ignore_index=True)
        config = {"il": 0.3, "popular_quantile": 0.95}

        groups, is_val = assign_holdout_groups(meta, config, seed=0)

        self.assertTrue(np.all(groups[is_val] == GROUP_IL))
        il = meta["cation"] + "||" + meta["anion"]
        held_ils = set(il[groups == GROUP_IL])
        self.assertTrue(held_ils)
        self.assertNotIn("c0||a0", held_ils)
        for key, positions in meta.groupby(il).groups.items():
            self.assertTrue(np.all(is_val[list(positions)] == (key in held_ils)))
        train_rows = meta.loc[~is_val]
        held_rows = meta.loc[is_val]
        for column in ("cation", "anion", "solute"):
            self.assertTrue(set(held_rows[column]) <= set(train_rows[column]))

    def test_triplet_combo_holdout_never_removes_last_triplet_of_an_il(self):
        meta = _il_grid(n_solutes=2)
        # c0/a0 is measured with a single solute, so its only triplet must not be a combo holdout.
        meta = meta[~((meta["cation"] == "c0") & (meta["anion"] == "a0") & (meta["solute"] == "s1"))]
        meta = meta.assign(position=range(len(meta))).reset_index(drop=True)
        config = {"combo": 1.0, "solute": 0.01, "popular_quantile": 1.0}

        groups, is_val = assign_holdout_groups(meta, config, seed=0)

        self.assertTrue((groups == GROUP_COMBO).any())
        train_rows = meta.loc[~is_val]
        self.assertEqual(
            set(zip(train_rows["cation"], train_rows["anion"])),
            set(zip(meta["cation"], meta["anion"])),
        )

    def test_extrapolate_holdout_keeps_only_tmin_or_tmax_in_training(self):
        temps = [300.0, 310.0, 320.0, 330.0, 340.0]
        meta = pd.DataFrame(
            [(f"c{i}", "a0", t) for i in range(20) for t in temps] + [("c_const", "a0", 300.0)] * 3,
            columns=["cation", "anion", "temperature"],
        )
        meta.insert(0, "position", range(len(meta)))

        groups, is_val = assign_holdout_groups(meta, {"extrapolate": 1.0}, seed=0)

        self.assertTrue(np.all(groups[is_val] == GROUP_EXTRAPOLATE))
        self.assertFalse(is_val[meta["cation"] == "c_const"].any())
        kept = []
        for cation, rows in meta[meta["cation"] != "c_const"].groupby("cation"):
            train_temps = rows.loc[~is_val[rows.index], "temperature"].tolist()
            self.assertEqual(len(train_temps), 1, cation)
            kept.append(train_temps[0])
        self.assertEqual(set(kept), {min(temps), max(temps)})

    def test_il_holdout_requires_non_empty_solutes(self):
        meta = _il_grid().assign(solute="")

        with self.assertRaises(ValueError):
            assign_holdout_groups(meta, {"il": 0.1}, seed=0)


if __name__ == "__main__":
    unittest.main()
