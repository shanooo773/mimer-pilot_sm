"""Runtime validation with synthetic files only; no classifier fitting or LCC images."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from src.notebook_state import select_training_run
from src.training_runtime import (ProgressMonitor, checkpoint_valid, publish_results,
                                  save_checkpoint)

ROOT = Path(__file__).resolve().parents[1]


class TrainingRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ipa_runtime_fixture_")
        self.base = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_run_selection_resumes_exact_settings_and_creates_new_on_change(self):
        args = (self.base / "workspace", self.base / "data", ROOT, {"fixture": "sha"})
        with contextlib.redirect_stdout(io.StringIO()):
            first = select_training_run(*args, run_a=True, run_b=True, cpu_threads=2)
            resumed = select_training_run(*args, run_a=True, run_b=True, cpu_threads=2)
            changed = select_training_run(*args, run_a=True, run_b=True, cpu_threads=1)
            fresh = select_training_run(*args, run_a=True, run_b=True, cpu_threads=1, resume=False)
        self.assertEqual(first, resumed)
        self.assertNotEqual(first, changed)
        self.assertNotEqual(changed, fresh)

    def test_checkpoint_rejects_partial_corrupt_and_mismatched_work(self):
        out = self.base / "configuration"
        out.mkdir()
        self.assertFalse(checkpoint_valid(out, "context", "B", "image_all"))
        with self.assertRaises(ValueError):
            save_checkpoint(out, "context", "B", "image_all")
        for name in ("replay_svm.joblib", "metrics_detailed.csv", "metrics_summary.csv", "trial_decisions.csv",
                     "resources.json", "calibration.json", "confusion_matrices.csv", "configuration.json"):
            (out / name).write_bytes(b"NONBIOMETRIC TEST DOUBLE ONLY")
        save_checkpoint(out, "context", "B", "image_all")
        self.assertTrue(checkpoint_valid(out, "context", "B", "image_all"))
        self.assertFalse(checkpoint_valid(out, "other context", "B", "image_all"))
        (out / "replay_svm.joblib").write_bytes(b"corrupt")
        self.assertFalse(checkpoint_valid(out, "context", "B", "image_all"))

    def test_atomic_repeated_exports_exclude_images_and_keep_previous_on_failure(self):
        run = self.base / "run"
        run.mkdir()
        (run / "metrics.json").write_text('{"fixture":1}', encoding="utf-8")
        (run / "raw.jpg").write_bytes(b"not a real image")
        scratch = run / "ipa_paired_crashed"
        scratch.mkdir()
        (scratch / "manifest.csv").write_text("scratch", encoding="utf-8")
        destination = self.base / "IPA_Results.zip"
        with contextlib.redirect_stdout(io.StringIO()):
            publish_results(run, destination)
            (run / "metrics.json").write_text('{"fixture":2}', encoding="utf-8")
            publish_results(run, destination)
        with zipfile.ZipFile(destination) as bundle:
            self.assertEqual(bundle.namelist().count("artifact_sha256.json"), 1)
            self.assertEqual(json.loads(bundle.read("metrics.json")), {"fixture": 2})
            self.assertNotIn("raw.jpg", bundle.namelist())
            self.assertNotIn("ipa_paired_crashed/manifest.csv", bundle.namelist())
        before = destination.read_bytes()
        with patch("src.training_runtime.export_compact", side_effect=RuntimeError("fixture failure")):
            with self.assertRaises(RuntimeError):
                publish_results(run, destination)
        self.assertEqual(destination.read_bytes(), before)

    def test_progress_reports_elapsed_and_memory_and_stops_thread(self):
        path = self.base / "progress.csv"
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with ProgressMonitor("fixture", path, interval=0.01) as monitor:
                monitor.sample()
        self.assertFalse(monitor.thread.is_alive())
        self.assertIn("elapsed", output.getvalue())
        self.assertIn("RSS", output.getvalue())
        self.assertIn("parent_rss_bytes", path.read_text())


if __name__ == "__main__":
    unittest.main()
