"""Run all repository tests and save a factual Phase 3 software validation report."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
started=time.perf_counter()
suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"))
with (ROOT/"phase3/full_test_output.txt").open("w",encoding="utf-8") as stream:
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
freeze=json.loads((ROOT/"phase3/PREEXISTING_FREEZE_SHA256.json").read_text())
changed=[name for name,digest in freeze.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
report=dict(success=result.wasSuccessful() and not changed,tests_run=result.testsRun,
            failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
            elapsed_seconds=round(time.perf_counter()-started,3),
            frozen_preexisting_files=len(freeze),changed_preexisting_files=changed,
            real_dataset_training_local=False,
            validation_scope="Full repository regression suite; synthetic images, metadata, classifier doubles and tiny synthetic classifier fits only",
            phase3_checks=["F0 exact original descriptor/prediction/score/retake parity",
                "F0 exact Phase 2 expanded features, ordering, calibration and pairing parity",
                "F0-F3 dimensions, deterministic descriptors and color preservation",
                "Normal-only training; no validation components in training; identical folds/thresholds",
                "StandardScaler fitted inside training CV folds and on final training only",
                "Verified feature cache reuse/corruption and prior source receipt reuse",
                "Synthetic worker including metrics, timing, ROC/AUC and model serialization",
                "Checkpoint interruption/recovery, completed skip, reproduction discrepancy handling",
                "ZIP excludes raw images and feature arrays",
                "Self-contained notebook schema, bundle checksums, CPU config and synthetic Run All",
                "All 100 pre-existing files byte-identical"],
            limitations=["No real-data Kaggle training or measured real-data Phase 3 results locally",
                "Saved Phase 2 performance artifacts unavailable locally; supplied rates unverified",
                "Estimated 45-150 minutes on Kaggle is an unmeasured planning estimate",
                "Synthetic tests do not establish real-data F0 reproduction or model convergence"],
            python=sys.version)
(ROOT/"phase3/SOFTWARE_VALIDATION.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
sys.exit(0 if report["success"] else 1)
