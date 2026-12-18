import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from paper.idac_cleaning import REASON_MANUAL, Source, label_sources, reference_year
from paper.idac_review import (
    STAGE_CLEANING,
    STAGE_FIT,
    apply_cleaning_review,
    apply_fit_review,
    load_review,
    write_review_template,
)


def make_frame(smiles, *sources):
    frames = []
    for reference_id, temperatures, offset in sources:
        temperatures = np.asarray(temperatures, dtype=float)
        source = Source(reference_id, temperatures, -2.0 + 900.0 / temperatures + offset, reference_year(reference_id))
        frames.append(pd.DataFrame({"smiles": smiles, "reference_id": reference_id, "T": source.temperature, "value": source.value}))
    return pd.concat(frames, ignore_index=True)


TIE = make_frame("tie", ("a-2012a", np.linspace(300, 340, 6), 0.0), ("b-2012b", np.linspace(300, 340, 6), 0.4))
SINGLE = make_frame("single", ("c-2005", np.linspace(300, 340, 4), 0.0))
DATA = pd.concat([TIE, SINGLE], ignore_index=True)


class ReviewFileTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "review.yaml"

    def tearDown(self):
        self.directory.cleanup()

    def edit(self, update):
        decisions = load_review(self.path)
        update(decisions)
        self.path.write_text(yaml.safe_dump(decisions, sort_keys=False))

    def test_template_lists_only_series_in_review(self):
        counts = write_review_template(self.path, label_sources(DATA), STAGE_CLEANING)
        decisions = load_review(self.path)
        self.assertEqual(list(decisions), ["tie"])
        self.assertEqual(set(decisions["tie"]["sources"]), {"a-2012a", "b-2012b"})
        self.assertIsNone(decisions["tie"]["leader"])
        self.assertEqual(counts["new"], 1)

    def test_regeneration_keeps_decisions_and_marks_stale_entries(self):
        write_review_template(self.path, label_sources(DATA), STAGE_CLEANING)

        def decide(decisions):
            decisions["tie"]["sources"]["b-2012b"]["status"] = "rejected"
            decisions["gone"] = {"status": "train"}
            decisions["undecided_gone"] = {"status": None}

        self.edit(decide)
        counts = write_review_template(self.path, label_sources(DATA), STAGE_CLEANING)
        decisions = load_review(self.path)
        self.assertEqual(decisions["tie"]["sources"]["b-2012b"]["status"], "rejected")
        self.assertTrue(decisions["gone"]["stale"])
        self.assertNotIn("undecided_gone", decisions)
        self.assertEqual(counts, {"in_review": 1, "new": 0, "with_decision": 1, "stale": 1})

    def test_leader_override_reruns_sidecar_test(self):
        grouped = apply_cleaning_review(DATA, {"tie": {"leader": "a-2012a"}})
        tie = grouped.loc[grouped["smiles"].eq("tie")].set_index("reference_id")
        self.assertEqual(tie["role"].to_dict(), {"a-2012a": "leader", "b-2012b": "sidecar"})
        self.assertEqual(tie["status"].to_dict(), {"a-2012a": "train", "b-2012b": "rejected"})

    def test_series_status_applies_to_sources_in_review_and_source_status_wins(self):
        decisions = {"tie": {"status": "train", "sources": {"b-2012b": {"status": "rejected"}}}}
        grouped = apply_cleaning_review(DATA, decisions)
        tie = grouped.loc[grouped["smiles"].eq("tie")].set_index("reference_id")
        self.assertEqual(tie["status"].to_dict(), {"a-2012a": "train", "b-2012b": "rejected"})
        self.assertEqual(set(tie["status_reason"]), {REASON_MANUAL})
        self.assertEqual(set(tie["smiles_status"]), {"train"})

    def test_invalid_decisions_are_reported(self):
        with self.assertRaisesRegex(ValueError, "unknown smiles"):
            apply_cleaning_review(DATA, {"nope": {"status": "train"}})
        with self.assertRaisesRegex(ValueError, "invalid status"):
            apply_cleaning_review(DATA, {"tie": {"status": "keep"}})
        with self.assertRaisesRegex(ValueError, "not a source"):
            apply_cleaning_review(DATA, {"tie": {"leader": "x-2000"}})
        with self.assertRaisesRegex(ValueError, "only allowed in the cleaning"):
            apply_fit_review(label_sources(DATA), {"tie": {"leader": "a-2012a"}})

    def test_fit_template_carries_fit_metrics(self):
        grouped = label_sources(DATA)
        summary = pd.DataFrame({"smiles": ["tie"], "fit_r2": [0.3], "fit_rmse": [0.1]})
        write_review_template(self.path, grouped, STAGE_FIT, fit_summary=summary)
        entry = load_review(self.path)["tie"]
        self.assertEqual((entry["fit_r2"], entry["fit_rmse"]), (0.3, 0.1))
        self.assertNotIn("leader", entry)


if __name__ == "__main__":
    unittest.main()
