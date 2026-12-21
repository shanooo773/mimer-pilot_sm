"""Nonbiometric fixtures only. No classifier is fitted and no LCC data is required."""
import ast
import contextlib
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
import pandas as pd

from src.kaggle_baseline import (audit_dataset, export_compact, new_run,
                                 require_integrity,
                                 run_official, run_reproduction)
from src.notebook_state import audit_with_cache, LEGACY_AUDIT_CODE

ROOT = Path(__file__).resolve().parents[1]


class BaselineCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ipa_compat_test_")
        self.base = Path(self.temp.name)
        self.data = self.base / "fixture"
        self.expected = {s: {"real": 4, "spoof": 4} for s in ("training", "development", "evaluation")}
        rng = np.random.default_rng(42)
        for split_index, split in enumerate(self.expected):
            for label in ("real", "spoof"):
                folder = self.data / f"LCC_FASD_{split}" / label
                folder.mkdir(parents=True)
                for subject in range(split_index * 2 + 1, split_index * 2 + 3):
                    for number in range(2):
                        image = rng.integers(0, 256, (18, 20, 3), dtype=np.uint8)
                        path = folder / f"fixture_id{subject}_{number}.png"
                        self.assertTrue(cv2.imwrite(str(path), image))

    def tearDown(self):
        self.temp.cleanup()

    def audit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return audit_dataset(self.data, self.base / "audit", expected=self.expected)

    def test_full_decode_counts_ids_and_read_only_inputs(self):
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.data.rglob("*.png")}
        index, report = self.audit()
        self.assertEqual(report["total_images"], 24)
        self.assertEqual(report["readable_images"], 24)
        self.assertEqual(report["subject_counts"], dict(training=2, development=2, evaluation=2))
        require_integrity(report, "official")
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.data.rglob("*.png")})
        self.assertTrue((self.base / "audit/dataset_inventory.csv").is_file())

    def test_cached_audit_skips_decoding_and_detects_file_or_artifact_changes(self):
        cache = self.base / "cache"
        def run(name, **kwargs):
            with contextlib.redirect_stdout(io.StringIO()):
                return audit_with_cache(self.data, self.base / name, cache, expected=self.expected, **kwargs)
        original, _ = run("first")
        with patch("src.notebook_state.audit_dataset", side_effect=AssertionError("full audit repeated")), \
             patch("cv2.imdecode", side_effect=AssertionError("decode repeated")):
            cached, report = run("second")
        pd.testing.assert_frame_equal(original, cached)
        self.assertFalse(report["errors"])
        self.assertTrue(json.loads((self.base / "second/audit_reuse.json").read_text())["reused"])
        path = next(self.data.rglob("*.png"))
        path.write_bytes(path.read_bytes() + b"changed")
        with patch("src.notebook_state.audit_dataset", wraps=audit_dataset) as full:
            run("changed")
        full.assert_called_once()
        (cache / "integrity_report.json").write_text("{}", encoding="utf-8")
        with patch("src.notebook_state.audit_dataset", wraps=audit_dataset) as full:
            run("tampered")
        full.assert_called_once()
        with patch("src.notebook_state.audit_dataset", wraps=audit_dataset) as full:
            run("forced", force=True)
        full.assert_called_once()

    def test_cache_root_binding_and_corrupt_dataset_fail_closed(self):
        cache = self.base / "cache"
        with contextlib.redirect_stdout(io.StringIO()):
            audit_with_cache(self.data, self.base / "first", cache, expected=self.expected)
        manifest_path = cache / "audit_cache.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["signature"]["dataset_root"] = "different mount"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch("src.notebook_state.audit_dataset", wraps=audit_dataset) as full, \
             contextlib.redirect_stdout(io.StringIO()):
            audit_with_cache(self.data, self.base / "moved", cache, expected=self.expected)
        full.assert_called_once()
        next(self.data.rglob("*.png")).write_bytes(b"corrupt")
        with contextlib.redirect_stdout(io.StringIO()):
            _, report = audit_with_cache(self.data, self.base / "corrupt", cache, expected=self.expected)
        self.assertTrue(report["errors"])
        self.assertFalse(json.loads((self.base / "corrupt/audit_reuse.json").read_text())["reused"])

    def test_preceding_notebook_cache_reused_without_decode(self):
        cache = self.base / "legacy_cache"
        with contextlib.redirect_stdout(io.StringIO()):
            audit_with_cache(self.data, self.base / "first", cache, expected=self.expected)
        path = cache / "audit_cache.json"
        manifest = json.loads(path.read_text())
        manifest["signature"].update(schema_version=1, audit_code=LEGACY_AUDIT_CODE)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch("src.notebook_state.audit_dataset", side_effect=AssertionError("unnecessary audit")), \
             patch("cv2.imdecode", side_effect=AssertionError("unnecessary decode")), \
             contextlib.redirect_stdout(io.StringIO()):
            _, report = audit_with_cache(self.data, self.base / "reused", cache, expected=self.expected)
        self.assertFalse(report["errors"])
        self.assertTrue(json.loads((self.base / "reused/audit_reuse.json").read_text())["reused"])

    def test_python_entry_points_have_no_authorization_gate(self):
        import inspect
        import src.kaggle_baseline as baseline
        from src.paired_baseline import run_paired_baselines
        import src.notebook_state as state
        self.assertFalse(hasattr(baseline, "require_training_permission"))
        self.assertFalse(hasattr(state, "load_authorization"))
        for runner in (run_paired_baselines, run_reproduction, run_official):
            self.assertNotIn("permission_confirmed", inspect.signature(runner).parameters)
            self.assertNotIn("permission_evidence", inspect.signature(runner).parameters)

    def test_missing_corrupt_and_count_mismatch_block(self):
        path = next((self.data / "LCC_FASD_training/real").glob("*.png"))
        path.write_bytes(b"corrupt")
        next((self.data / "LCC_FASD_evaluation/spoof").glob("*.png")).unlink()
        _, report = self.audit()
        self.assertTrue(any("Unreadable" in e for e in report["errors"]))
        self.assertTrue(any("expected 4, found 3" in e for e in report["errors"]))
        with self.assertRaises(ValueError):
            require_integrity(report, "reproduction")

    def test_missing_filename_ids_block(self):
        path = next((self.data / "LCC_FASD_training/real").glob("*.png"))
        path.rename(path.with_name("no_subject.png"))
        _, report = self.audit()
        with self.assertRaisesRegex(ValueError, "Missing filename subject"):
            require_integrity(report, "reproduction")

    def test_subject_overlap_blocks_official(self):
        path = next((self.data / "LCC_FASD_evaluation/real").glob("*id5*"))
        path.rename(path.with_name(path.name.replace("id5", "id1")))
        _, report = self.audit()
        self.assertTrue(report["subject_overlaps"]["training:evaluation"])
        with self.assertRaisesRegex(ValueError, "subject overlap"):
            require_integrity(report, "official")

    def test_reencoded_identical_pixels_detected(self):
        source = next((self.data / "LCC_FASD_training/real").glob("*.png"))
        target = next((self.data / "LCC_FASD_evaluation/real").glob("*.png"))
        cv2.imwrite(str(target), cv2.imread(str(source)), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        _, report = self.audit()
        self.assertTrue(report["cross_split_duplicate_groups"])
        with self.assertRaises(ValueError):
            require_integrity(report, "official")

    def test_output_protection_and_exclusive_run(self):
        with self.assertRaises(ValueError):
            new_run(self.data / "output", self.data, ROOT)
        with self.assertRaises(ValueError):
            new_run(ROOT / "outputs/test", self.data, ROOT)
        with contextlib.redirect_stdout(io.StringIO()):
            a = new_run(self.base / "runs", self.data, ROOT)
            b = new_run(self.base / "runs", self.data, ROOT)
        self.assertNotEqual(a, b)
        self.assertTrue((a / "environment.json").is_file())

    def test_compact_export_excludes_images_and_scratch(self):
        run = self.base / "run"
        run.mkdir()
        for filename in ("model.joblib", "metrics.json", "comparison_plot.png", "face.png", "raw.jpg"):
            (run / filename).write_bytes(b"fixture artifact")
        scratch = run / "ipa_paired_temporary"
        scratch.mkdir()
        (scratch / "manifest.csv").write_text("private scratch", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            archive = export_compact(run)
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
        self.assertIn("model.joblib", names)
        self.assertIn("artifact_sha256.json", names)
        self.assertNotIn("face.png", names)
        self.assertNotIn("raw.jpg", names)
        self.assertNotIn("ipa_paired_temporary/manifest.csv", names)

    def test_official_eval_disabled_and_no_development_fit(self):
        index, report = self.audit()

        class FakeClassifier:
            """Records orchestration; performs no fitting or prediction."""
            def __init__(self, **kwargs):
                self.c_value = 1.0

            def fit(self, X, y):
                self.fit_labels = y.copy()
                return self

            def save(self, path):
                Path(path).write_bytes(b"test-double: not a trained model")

        for final in (False, True):
            run = self.base / str(final)
            run.mkdir()
            feature_splits = []
            if final:
                with patch("src.model.ReplayClassifier") as classifier:
                    with self.assertRaisesRegex(ValueError, "Official evaluation scoring is excluded"):
                        run_official(self.data, run, index, report, final_evaluation=True)
                    classifier.assert_not_called()
                continue

            def fake_features(root, subset, mode):
                feature_splits.append(subset.split.unique().tolist())
                self.assertEqual(subset.split.nunique(), 1)
                return np.zeros((len(subset), 2)), np.array([0 if c == "real" else 1 for c in subset.label])

            with patch("src.model.ReplayClassifier", FakeClassifier), \
                 patch("src.kaggle_baseline._features", side_effect=fake_features), \
                 patch("src.kaggle_baseline._single_frame_metrics") as metrics, \
                 contextlib.redirect_stdout(io.StringIO()):
                run_official(self.data, run, index, report, final_evaluation=final)
            self.assertEqual(feature_splits, [["training"], ["development"]])
            self.assertEqual(metrics.call_count, 1)
            self.assertTrue((run / "official/frozen_model.json").is_file())

    def test_reproduction_dispatches_original_runner_and_cleans_pairs(self):
        index, report = self.audit()
        run = self.base / "repro"
        run.mkdir()
        called = []

        def fake_subprocess(command, **kwargs):
            called.append(command)
            output = Path(command[command.index("--output-dir") + 1])
            pd.DataFrame([dict(condition="overall", method="test", n_trials=1,
                               apcer_pct=0, bpcer_pct=0, acer_pct=0)]).to_csv(output / "metrics_summary.csv", index=False)

        with patch("src.kaggle_baseline.subprocess.run", side_effect=fake_subprocess), \
             contextlib.redirect_stdout(io.StringIO()):
            run_reproduction(self.data, run, ROOT, index, report)
        self.assertEqual(len(called), 3)
        self.assertEqual(Path(called[0][1]), ROOT / "main.py")
        self.assertIn("--tune-c", called[0])
        self.assertIn("--tune-c", called[1])
        self.assertNotIn("--tune-c", called[2])
        self.assertFalse(list(run.glob("ipa_paired_*")))
        split = json.loads((run / "reproduction/subject_split.json").read_text())
        self.assertFalse(set(split["train"]) & set(split["test"]))

    def test_notebook_structure_source_snapshot_and_safe_defaults(self):
        notebook = json.loads((ROOT / "IPA_Kaggle_Baseline.ipynb").read_text(encoding="utf-8"))
        try:
            import nbformat
            nbformat.validate(nbformat.from_dict(notebook))
        except ImportError:
            pass
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        for number, source in enumerate(code):
            compile(source, f"notebook_cell_{number}", "exec")
        self.assertTrue(all(not c.get("outputs") and c.get("execution_count") is None
                            for c in notebook["cells"] if c["cell_type"] == "code"))
        config = {}
        exec(code[0], config)
        for name in ("FINAL_EVALUATION", "FORCE_FULL_AUDIT"):
            self.assertIs(config[name], False)
        for name in ("RUN_EXPERIMENT_A", "RUN_EXPERIMENT_B", "RESUME_COMPLETED"):
            self.assertIs(config[name], True)
        self.assertEqual(config["CPU_THREADS"], 2)
        for name in ("PERMISSION_CONFIRMED", "PERMISSION_EVIDENCE", "AUTHORIZATION", "AUTHORIZATION_RECORD_PATH"):
            self.assertNotIn(name, config)
        self.assertNotIn("dataSources", notebook["metadata"]["kaggle"])
        self.assertIs(notebook["metadata"]["kaggle"]["isGpuEnabled"], False)
        self.assertEqual(notebook["metadata"]["kaggle"]["accelerator"], "none")
        bundled = ast.literal_eval(ast.parse(code[2]).body[0].value)
        for name, source in bundled.items():
            path = ROOT / name
            if path.is_file():
                self.assertEqual(source.encode("utf-8"), path.read_bytes())
        self.assertFalse(any(".joblib" in name for name in bundled))

    def test_notebook_verify_only_run_all_on_nonbiometric_fixture(self):
        # A fresh process exercises restoration/imports, audit-only defaults and ZIP download.
        # Training defaults are explicitly disabled here; no model fitting is performed.
        script = f'''
import json
from pathlib import Path
notebook = json.loads(Path({str(ROOT / 'IPA_Kaggle_Baseline.ipynb')!r}).read_text(encoding="utf-8"))
code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
scope = {{}}
exec(code[0], scope)
scope.update(DATASET_ROOT=Path({str(self.data)!r}), WORKSPACE=Path({str(self.base / 'notebook_work')!r}), ON_KAGGLE=False)
scope.update(AUDIT_CACHE_DIR=scope["WORKSPACE"] / "audit_cache",
             RESULTS_ZIP=scope["WORKSPACE"] / "IPA_Results.zip",
             RUN_EXPERIMENT_A=False, RUN_EXPERIMENT_B=False)
for number, source in enumerate(code[1:], 1):
    if number == 3:
        import src.kaggle_baseline
        src.kaggle_baseline.EXPECTED = {self.expected!r}
    exec(compile(source, f"cell_{{number}}", "exec"), scope)
assert scope["integrity"]["total_images"] == 24
assert scope["integrity"]["errors"] == []
assert scope["ARTIFACT_ZIP"].is_file()
assert scope["ARTIFACT_ZIP"].name == "IPA_Results.zip"
assert not list(scope["RUN_DIR"].rglob("*.joblib"))
assert not (scope["RUN_DIR"] / "official").exists()
assert not (scope["RUN_DIR"] / "reproduction").exists()
'''
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, text=True,
                                encoding="utf-8", errors="replace", capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_notebook_training_defaults_dispatch_without_authorization(self):
        script = f'''
import json
from pathlib import Path
import pandas as pd
notebook=json.loads(Path({str(ROOT / 'IPA_Kaggle_Baseline.ipynb')!r}).read_text(encoding="utf-8"))
code=["".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"]
scope={{}}
exec(code[0],scope)
work=Path({str(self.base / 'training_notebook_work')!r})
scope.update(DATASET_ROOT=Path({str(self.data)!r}), WORKSPACE=work, ON_KAGGLE=False,
    AUDIT_CACHE_DIR=work/"audit_cache", RESULTS_ZIP=work/"IPA_Results.zip")
dispatched=[]
def fake_training(root,run,project,index,report,**kwargs):
    assert kwargs["run_a"] is True and kwargs["run_b"] is True
    assert "permission_confirmed" not in kwargs and "permission_evidence" not in kwargs
    assert not list(work.rglob("authorization.json"))
    assert kwargs["cpu_threads"] == 2
    dispatched.append(True)
    (run/"test_double_dispatch.json").write_text('{{"synthetic_fixture_only":true}}')
    kwargs["checkpoint_callback"](run)
for number,source in enumerate(code[1:],1):
    if number==3:
        import src.kaggle_baseline
        src.kaggle_baseline.EXPECTED={self.expected!r}
        scope["validate_frozen_protocol"]=lambda index,path:(pd.DataFrame(index=range(1370)),{{}})
        scope["run_paired_baselines"]=fake_training
    exec(compile(source,f"fixture_cell_{{number}}","exec"),scope)
assert dispatched==[True]
assert scope["ARTIFACT_ZIP"]==work/"IPA_Results.zip"
assert scope["ARTIFACT_ZIP"].is_file()
assert not list(scope["RUN_DIR"].rglob("*.joblib"))
assert not (scope["RUN_DIR"] / "official").exists()
'''
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, text=True,
                                encoding="utf-8", errors="replace", capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
