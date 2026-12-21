"""Audit semantics and original RNG replay using temporary nonbiometric fixtures."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from src.dataset_audit import classify_duplicates
from src.historical_trace import (trace_historical_selection, _trace_degradation,
                                  propose_internal_partition, validate_inventory)
from src.prepare_lcc_fasd import prepare_lcc_fasd, _degrade_image


class DuplicateClassificationTests(unittest.TestCase):
    def frame(self, subjects, labels):
        return pd.DataFrame([dict(relative_path=f"{i}.png", split="evaluation" if not s else "training",
                                  label=c, subject_id=s, pixels_sha256="a"*64)
                             for i, (s, c) in enumerate(zip(subjects, labels))])

    def test_missing_is_not_known_identity_conflict(self):
        report = classify_duplicates(self.frame(["lcc_001", ""], ["real", "real"]))
        self.assertEqual(len(report["conflicting_duplicate_groups"]), 0)
        self.assertEqual(len(report["missing_identity_duplicate_groups"]), 1)
        self.assertEqual(report["legacy_conflict_group_count"], 1)

    def test_known_id_disagreement_is_separate_from_label_conflict(self):
        report = classify_duplicates(self.frame(["lcc_001", "lcc_002"], ["spoof", "spoof"]))
        self.assertEqual(len(report["known_id_disagreement_duplicate_groups"]), 1)
        self.assertEqual(len(report["label_conflict_duplicate_groups"]), 0)

    def test_flags_can_coexist(self):
        report = classify_duplicates(self.frame(["lcc_001", "lcc_002", ""], ["spoof", "real", "real"]))
        group = report["duplicate_groups"][0]
        self.assertTrue(group["label_conflict"])
        self.assertTrue(group["known_id_disagreement"])
        self.assertTrue(group["missing_identity"])

    def test_all_unknown_does_not_merge_unknowns_into_a_person(self):
        report = classify_duplicates(self.frame(["", ""], ["real", "real"]))
        self.assertFalse(report["duplicate_groups"][0]["known_id_disagreement"])
        self.assertEqual(report["duplicate_groups"][0]["subjects"], [])


class HistoricalTraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ipa_trace_fixture_")
        self.root = Path(self.temp.name) / "raw"
        self.images = {}
        rows = []
        for split, ids in (("training", (1, 2)), ("development", (3, 4)), ("evaluation", (5,))):
            for cls in ("real", "spoof"):
                folder = self.root / f"LCC_FASD_{split}" / cls
                folder.mkdir(parents=True)
                for subject in ids:
                    for number in range(7):
                        name = f"fixture_id{subject}_{number}.png" if split != "evaluation" else f"{cls}_{number}.png"
                        path = folder / name
                        # One image exceeds the RNG chunk size; other dimensions vary.
                        size = 300 if subject == 1 and number == 0 else 12 + number
                        image = np.full((size, size+1, 3), subject*20+number, dtype=np.uint8)
                        self.assertTrue(cv2.imwrite(str(path), image))
                        rel = path.relative_to(self.root).as_posix()
                        self.images[str(path)] = image
                        content = path.read_bytes()
                        rows.append(dict(split=split, label=cls, subject_id=f"lcc_{subject:03d}" if split != "evaluation" else "",
                            relative_path=rel, bytes=len(content), sha256=hashlib.sha256(content).hexdigest(),
                            pixels_sha256=hashlib.sha256(cls.encode()+str(subject).encode()+content).hexdigest(),
                            readable=True, height=image.shape[0], width=image.shape[1]))
        self.index = pd.DataFrame(rows)

    def tearDown(self):
        self.temp.cleanup()

    def test_metadata_trace_matches_original_source_roles_and_rng_states(self):
        validate_inventory(self.index)
        original_reads, original_states, traced_states = [], [], []

        def read_image(path):
            original_reads.append(Path(path).relative_to(self.root).as_posix())
            return self.images[str(path)].copy()

        def original_degrade(image, condition, rng):
            result = _degrade_image(image, condition, rng)
            original_states.append((condition, json.dumps(rng.bit_generator.state, sort_keys=True)))
            return result

        def trace_degrade(condition, row, rng):
            result = _trace_degradation(condition, row, rng)
            traced_states.append((condition, json.dumps(rng.bit_generator.state, sort_keys=True)))
            return result

        with patch("src.prepare_lcc_fasd.cv2.imread", side_effect=read_image), \
             patch("src.prepare_lcc_fasd.cv2.imwrite", return_value=True), \
             patch("src.prepare_lcc_fasd._degrade_image", side_effect=original_degrade):
            original = prepare_lcc_fasd(str(self.root), str(Path(self.temp.name) / "prepared"))
        with patch("src.historical_trace._trace_degradation", side_effect=trace_degrade):
            trace, selected, _ = trace_historical_selection(self.index)
        traced_reads = [p for row in trace.itertuples() for p in (row.initial_source_path, row.retake_source_path)]
        self.assertEqual(original_reads, traced_reads)
        self.assertEqual(original_states, traced_states)
        self.assertEqual(len(original), len(trace))
        for col in ("subject_id", "label", "condition", "trial_id"):
            self.assertEqual(original[col].tolist(), trace[col].tolist())
        self.assertEqual(len(selected), 4*2*6)
        self.assertFalse(any("evaluation" in p for p in traced_reads))

    def test_source_selection_is_independent_of_inventory_row_order(self):
        first, selected, _ = trace_historical_selection(self.index)
        second, selected2, _ = trace_historical_selection(self.index.sample(frac=1, random_state=9))
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(selected.relative_path.tolist(), selected2.relative_path.tolist())

    def test_component_plan_unites_aliases_and_excludes_evaluation(self):
        trace, selected, pool = trace_historical_selection(self.index)
        train_id = selected.loc[selected.historical_partition == "training", "subject_id"].iloc[0]
        hold_id = selected.loc[selected.historical_partition == "holdout", "subject_id"].iloc[0]
        a = pool.index[pool.subject_id == train_id][0]
        b = pool.index[pool.subject_id == hold_id][0]
        pool.loc[b, "pixels_sha256"] = pool.loc[a, "pixels_sha256"]
        mapping, planned, summary = propose_internal_partition(pool, selected, trace)
        self.assertEqual(summary["components"], 3)
        self.assertEqual(len(summary["mixed_historical_components"]), 1)
        self.assertEqual(mapping.loc[[a,b], "proposed_partition"].nunique(), 1)
        self.assertEqual(len(planned), len(trace))
        self.assertNotIn("evaluation", mapping.split.unique())
        with self.assertRaisesRegex(ValueError, "Evaluation"):
            propose_internal_partition(pd.concat([pool, self.index[self.index.split == "evaluation"]]), selected, trace)

    def test_invalid_inventory_is_rejected(self):
        wrong = self.index.copy()
        wrong.loc[0, "subject_id"] = "lcc_999"
        with self.assertRaises(ValueError):
            validate_inventory(wrong)
        wrong = self.index.copy()
        wrong.loc[0, "height"] = 0
        with self.assertRaises(ValueError):
            validate_inventory(wrong)


if __name__ == "__main__":
    unittest.main()
