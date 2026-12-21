"""Portable orchestration and verification; original classifier modules are unchanged."""
from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
import uuid
import zipfile

import cv2
import numpy as np
import pandas as pd

from src.prepare_lcc_fasd import ID_PATTERN, prepare_lcc_fasd
from src.dataset_audit import classify_duplicates

EXPECTED = {
    "training": {"real": 1223, "spoof": 7076},
    "development": {"real": 405, "spoof": 2543},
    "evaluation": {"real": 314, "spoof": 7266},
}
EXTENSIONS = {".png", ".jpg", ".jpeg"}
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "matplotlib", "joblib")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def inside(path: Path, parent: Path) -> bool:
    return path.resolve().is_relative_to(parent.resolve())


def new_run(work_root, dataset_root, project_root) -> Path:
    """Create an exclusive destination; never write to inputs or historical outputs."""
    work, data, project = map(lambda p: Path(p).resolve(), (work_root, dataset_root, project_root))
    protected = [data, project / "outputs", project / "data", project / "data_lcc", Path("/kaggle/input")]
    for parent in protected:
        if inside(work, parent) or inside(parent, work):
            raise ValueError(f"Output root overlaps protected location: {parent}")
    if Path("/kaggle/input").is_dir() and not inside(work, Path("/kaggle/working")):
        raise ValueError("Kaggle outputs must be under /kaggle/working")
    work.mkdir(parents=True, exist_ok=True)
    run = work / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    versions.update(python=sys.version, platform=platform.platform(), opencv=cv2.__version__)
    write_json(run / "environment.json", versions)
    (run / "requirements-resolved.txt").write_text(
        "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())) + "\n",
        encoding="utf-8",
    )
    hashes = {}
    for path in [project / "main.py", *sorted((project / "src").glob("*.py"))]:
        hashes[path.relative_to(project).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(run / "source_sha256.json", hashes)
    return run


def audit_dataset(dataset_root, output_dir, expected=None):
    """Decode every image and audit counts, filename IDs and exact duplicate leakage.

    No images are copied. Hashes are local audit evidence, not official checksums.
    Filename IDs cannot establish real-world identity or detect perceptual duplicates.
    """
    root, out = Path(dataset_root).resolve(), Path(output_dir).resolve()
    if inside(out, root):
        raise ValueError("Audit output must not be inside the dataset")
    out.mkdir(parents=True, exist_ok=True)
    expected = EXPECTED if expected is None else expected
    records, errors = [], []
    for split, classes in expected.items():
        for label, expected_count in classes.items():
            folder = root / f"LCC_FASD_{split}" / label
            if not folder.is_dir():
                errors.append(f"Missing directory: {folder}")
                continue
            files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
            unexpected = [p.name for p in folder.iterdir() if p.is_dir() or (p.suffix.lower() not in EXTENSIONS and p.name not in {'.DS_Store', 'Thumbs.db'})]
            if unexpected:
                errors.append(f"Unexpected entries in {folder}: {unexpected[:10]}")
            if len(files) != expected_count:
                errors.append(f"{split}/{label}: expected {expected_count}, found {len(files)}")
            for path in files:
                match = ID_PATTERN.search(path.name)
                subject = f"lcc_{int(match.group(1)[2:]):03d}" if match else ""
                row = dict(split=split, label=label, subject_id=subject,
                           relative_path=path.relative_to(root).as_posix(),
                           bytes=path.stat().st_size, sha256="", pixels_sha256="", readable=False)
                try:
                    content = path.read_bytes()
                    row["sha256"] = hashlib.sha256(content).hexdigest()
                    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None or image.size == 0:
                        raise ValueError("OpenCV decode returned no pixels")
                    row.update(readable=True, height=int(image.shape[0]), width=int(image.shape[1]))
                    row["pixels_sha256"] = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
                except Exception as exc:
                    errors.append(f"Unreadable {row['relative_path']}: {exc}")
                records.append(row)
            print(f"Audited {split}/{label}: {len(files)} images", flush=True)
    columns = ["split", "label", "subject_id", "relative_path", "bytes", "sha256", "pixels_sha256", "readable", "height", "width"]
    index = pd.DataFrame(records, columns=columns)
    counts = {s: {c: int(((index.split == s) & (index.label == c)).sum()) for c in classes} for s, classes in expected.items()}
    subjects = {s: set(index.loc[(index.split == s) & (index.subject_id != ""), "subject_id"]) for s in expected}
    overlaps = {f"{a}:{b}": sorted(subjects[a] & subjects[b]) for a, b in itertools.combinations(expected, 2)}
    duplicate_analysis = classify_duplicates(index)
    missing = {s: int(((index.split == s) & (index.subject_id == "")).sum()) for s in expected}
    report = dict(counts=counts, total_images=len(index), bytes=int(index.bytes.sum()),
                  readable_images=int(index.readable.sum()), subject_counts={s: len(v) for s, v in subjects.items()},
                  published_subject_counts=dict(training=118, development=25, evaluation=100),
                  missing_filename_ids=missing, subject_overlaps=overlaps,
                  errors=errors,
                  technical_accessibility="Decoded image counts and failures are recorded here; licensing is recorded separately.",
                  limitations=["No authoritative archive checksum available.",
                               "Filename identities and folder labels only; no biometric identity verification.",
                               "Decoded pixel hashes detect exact duplicates, not near-duplicates or shared video sessions."])
    report.update(duplicate_analysis)
    report["subject_count_warnings"] = [
        f"{s}: observed {len(subjects[s])} filename IDs; publication reports {count}. Review identity naming before interpreting subject separation."
        for s, count in report["published_subject_counts"].items()
        if s in subjects and len(subjects[s]) != count
    ]
    index.to_csv(out / "dataset_inventory.csv", index=False)
    write_json(out / "integrity_report.json", report)
    print(json.dumps({k: report[k] for k in ("counts", "total_images", "subject_counts", "missing_filename_ids", "errors")}, indent=2))
    return index, report


def require_integrity(report, protocol: str) -> None:
    failures = list(report["errors"])
    needed = ["training", "development"] if protocol == "reproduction" else list(EXPECTED)
    if any(report["missing_filename_ids"][s] for s in needed):
        failures.append("Missing filename subject IDs; do not guess identities or silently omit images")
    if report["conflicting_duplicate_groups"]:
        failures.append("Identical pixels have conflicting subjects or labels; manual provenance review required")
    if protocol == "official":
        if any(report["subject_overlaps"].values()):
            failures.append("Official split filename subject overlap")
        if report["cross_split_duplicate_groups"]:
            failures.append("Official split duplicate image overlap")
    if failures:
        raise ValueError("Dataset audit blocked execution: " + "; ".join(failures[:12]))


def run_reproduction(root, run, project, index, report, *, seed=42, trials=3, experiments=None):
    """Call original preparation and main.py, preserving their exact processing order."""
    require_integrity(report, "reproduction")
    if trials < 1:
        raise ValueError("trials must be positive")
    from src.evaluate import load_dataset_manifest, subject_disjoint_split
    root, run, project = map(Path, (root, run, project))
    target = run / "reproduction"
    target.mkdir(exist_ok=False)
    # Configurations supported by the original CLI. Historical command provenance is absent.
    experiments = experiments or [
        dict(name="block_all", lbp_mode="block", train_conditions="all", tune_c=True),
        dict(name="block_normal", lbp_mode="block", train_conditions="normal_light", tune_c=True),
        dict(name="image_all", lbp_mode="image", train_conditions="all", tune_c=False),
    ]
    write_json(target / "config.json", dict(seed=seed, trials=trials, experiments=experiments,
               protocol="Original train+development pool, 60/40 subject split, simulated retakes; NOT official benchmark."))
    with tempfile.TemporaryDirectory(prefix="ipa_paired_", dir=run) as scratch:
        pairs = Path(scratch) / "data_lcc"
        prepare_lcc_fasd(str(root), str(pairs), max_trials_per_condition=trials, seed=seed)
        manifest = load_dataset_manifest(str(pairs))
        if manifest.empty:
            raise ValueError("Original preparation produced no trials")
        for col in ("initial_path", "retake_path"):
            for path in manifest[col]:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Prepared image is missing or unreadable: {path}")
        train, test = subject_disjoint_split(manifest, test_size=0.4, random_state=seed)
        for role, frame in (("train", train), ("test", test)):
            for condition, group in frame.groupby("condition"):
                if set(group.label) != {"live", "replay"}:
                    raise ValueError(f"Both classes required in {role}/{condition}")
        tr_ids, te_ids = set(train.subject_id), set(test.subject_id)
        pool = index[index.split.isin(["training", "development"])]
        tr_hashes = set(pool.loc[pool.subject_id.isin(tr_ids), "pixels_sha256"])
        te_hashes = set(pool.loc[pool.subject_id.isin(te_ids), "pixels_sha256"])
        if tr_ids & te_ids or tr_hashes & te_hashes:
            raise ValueError("Custom reproduction train/test overlap in IDs or original pixels")
        write_json(target / "subject_split.json", dict(train=sorted(tr_ids), test=sorted(te_ids)))
        provenance = manifest.copy()
        for col in ("initial_path", "retake_path"):
            provenance[col] = provenance[col].map(lambda p: Path(p).relative_to(pairs).as_posix())
        provenance.to_csv(target / "paired_manifest.csv", index=False)
        excluded = pool.groupby(["subject_id", "label"]).size().reset_index(name="source_images")
        excluded["used_by_pair_preparation"] = excluded.source_images >= 2
        excluded.to_csv(target / "pair_eligibility.csv", index=False)
        for experiment in experiments:
            name = experiment["name"]
            if Path(name).name != name or name in {".", ".."}:
                raise ValueError("Experiment name must be a plain directory name")
            destination = target / name
            destination.mkdir(exist_ok=False)
            command = [sys.executable, str(project / "main.py"), "--data-dir", str(pairs),
                       "--output-dir", str(destination), "--pre-cropped", "--seed", str(seed),
                       "--lbp-mode", experiment["lbp_mode"], "--train-conditions", experiment["train_conditions"]]
            if experiment["tune_c"]:
                command.append("--tune-c")
            write_json(destination / "command.json", command)
            print(f"Running original workflow: {name} (CPU); see run.log", flush=True)
            with (destination / "run.log").open("w", encoding="utf-8") as log:
                env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
                subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(pd.read_csv(destination / "metrics_summary.csv").to_string(index=False))
            reference_name = {"block_all": "lcc_fasd", "block_normal": "lcc_fasd_clean_train", "image_all": "lcc_fasd_image"}.get(name)
            reference = project / "reference_metrics" / f"{reference_name}.csv"
            if reference.is_file():
                actual = pd.read_csv(destination / "metrics_summary.csv")
                historical = pd.read_csv(reference)
                comparison = actual.merge(historical, on=["condition", "method"], suffixes=("_new", "_historical"), validate="one_to_one", how="outer")
                for metric in ("apcer_pct", "bpcer_pct", "acer_pct", "n_trials"):
                    comparison[f"{metric}_delta"] = comparison[f"{metric}_new"] - comparison[f"{metric}_historical"]
                comparison.to_csv(destination / "historical_comparison.csv", index=False)
    # Temporary paired images are removed even if preparation/training fails.
    return target


def _features(root: Path, subset: pd.DataFrame, mode: str):
    from src.features import detect_and_normalize_face, extract_lbp_features
    features = []
    for number, row in enumerate(subset.itertuples(index=False), 1):
        image = cv2.imdecode(np.frombuffer((root / row.relative_path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Image became unreadable after audit: {row.relative_path}")
        face, _, _ = detect_and_normalize_face(image, pre_cropped=True)
        features.append(extract_lbp_features(face, mode=mode))
        if number % 1000 == 0:
            print(f"Extracted {number}/{len(subset)} {row.split} images", flush=True)
    return np.vstack(features), np.array([0 if c == "real" else 1 for c in subset.label], dtype=int)


def _single_frame_metrics(clf, features, labels, subset, out: Path, split: str):
    from sklearn.metrics import roc_auc_score, roc_curve, det_curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scores = clf.pipeline.decision_function(features)
    predictions = clf.pipeline.predict(features)
    if set(labels) != {0, 1}:
        raise ValueError("Both classes are required for benchmark metrics")
    apcer = float(np.mean(predictions[labels == 1] == 0))
    bpcer = float(np.mean(predictions[labels == 0] == 1))
    # Here positive means spoof. FPR = BPCER, FNR = APCER.
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    point = int(np.argmin(np.abs(fpr - fnr)))
    metrics = dict(split=split, n_images=len(labels), genuine=int((labels == 0).sum()),
                   spoof=int((labels == 1).sum()), apcer_pct=100*apcer, bpcer_pct=100*bpcer,
                   acer_pct=50*(apcer+bpcer), roc_auc=float(roc_auc_score(labels, scores)),
                   eer_nearest_roc_point_pct=float(50*(fpr[point]+fnr[point])), decision_threshold=0.0,
                   note="EER is a nearest empirical ROC point approximation, a diagnostic only; no test threshold is selected.")
    write_json(out / f"{split}_metrics.json", metrics)
    decisions = subset[["relative_path", "subject_id", "label"]].reset_index(drop=True).copy()
    decisions["score_spoof_positive"] = scores
    decisions["prediction"] = np.where(predictions == 1, "spoof", "real")
    decisions.to_csv(out / f"{split}_decisions.csv", index=False)
    dfpr, dfnr, _ = det_curve(labels, scores)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(fpr, tpr)
    axes[0].set(xlabel="BPCER (false positive rate)", ylabel="Spoof true positive rate", title=f"{split}: ROC")
    axes[1].plot(dfpr, dfnr)
    axes[1].set(xlabel="BPCER", ylabel="APCER", title=f"{split}: DET rates (linear axes)")
    fig.tight_layout()
    fig.savefig(out / f"{split}_curves.png", dpi=130)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))
    return metrics


def run_official(root, run, index, report, *, lbp_mode="block", tune_c=False, final_evaluation=False):
    """Raw training/development diagnostics only; official evaluation scoring is disabled."""
    if final_evaluation:
        raise ValueError("Official evaluation scoring is excluded")
    require_integrity(report, "official")
    from src.model import ReplayClassifier
    root, run = Path(root), Path(run)
    out = run / "official"
    out.mkdir(exist_ok=False)
    config = dict(protocol="official_raw_single_frame", lbp_mode=lbp_mode, tune_c=tune_c,
                  pre_cropped=True, c_default=1.0, svm_threshold=0.0,
                  final_evaluation=False,
                  threshold_calibration="None: fixed SVM zero decision boundary; no retake gate.")
    write_json(out / "config.json", config)
    train = index[index.split == "training"].copy()
    dev = index[index.split == "development"].copy()
    X, y = _features(root, train, lbp_mode)
    clf = ReplayClassifier(lbp_mode=lbp_mode, pre_cropped=True)
    if tune_c:
        clf.fit_cv(X, y, train.subject_id.to_numpy())
    else:
        clf.fit(X, y)
    model_path = out / "replay_svm.joblib"
    clf.save(str(model_path))
    model_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    write_json(out / "frozen_model.json", dict(sha256=model_digest, selected_c=clf.c_value,
               train_subjects=sorted(train.subject_id.unique()), development_subjects=sorted(dev.subject_id.unique()),
               note="Model frozen before development/evaluation inference. No refit on development."))
    del X, y
    X_dev, y_dev = _features(root, dev, lbp_mode)
    _single_frame_metrics(clf, X_dev, y_dev, dev, out, "development")
    del X_dev, y_dev
    (out / "EVALUATION_NOT_RUN.txt").write_text("Official evaluation scoring is excluded from this workflow.\n", encoding="utf-8")
    return out


def export_compact(run, archive_name=None) -> Path:
    """Allowlist numerical artifacts, plots, source and text; never export images/data."""
    run = Path(run).resolve()
    if archive_name is not None and (Path(archive_name).name != archive_name or not archive_name.endswith(".zip")):
        raise ValueError("Archive name must be a plain .zip filename")
    archive = run / archive_name if archive_name else run.parent / f"{run.name}_artifacts.zip"
    allowed = {".json", ".csv", ".txt", ".md", ".log", ".joblib", ".py"}
    members = []
    for path in sorted(run.rglob("*")):
        if (not path.is_file() or path.name == "artifact_sha256.json"
                or any(p.startswith("ipa_paired_") for p in path.relative_to(run).parts)):
            continue
        if path.suffix in allowed or path.name.endswith("_plot.png") or path.name.endswith("_curves.png"):
            members.append(path)
    checksums = {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in members}
    write_json(run / "artifact_sha256.json", checksums)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in [*members, run / "artifact_sha256.json"]:
            bundle.write(path, path.relative_to(run).as_posix())
    print(f"Compact artifact bundle: {archive} ({archive.stat().st_size:,} bytes)")
    return archive
