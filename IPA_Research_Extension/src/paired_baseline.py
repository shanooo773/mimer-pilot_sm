"""Approved paired A/B protocols; delegates all image/model algorithms to original code."""
from __future__ import annotations

import hashlib
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import uuid

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.kaggle_baseline import write_json
from src.training_runtime import (ProgressMonitor, atomic_json, checkpoint_valid,
                                  file_digest, save_checkpoint)

CONFIGURATIONS = (
    dict(name="block_all", historical="lcc_fasd", lbp_mode="block", train_conditions="all", tune_c=True),
    dict(name="block_normal", historical="lcc_fasd_clean_train", lbp_mode="block", train_conditions="normal_light", tune_c=True),
    dict(name="image_all", historical="lcc_fasd_image", lbp_mode="image", train_conditions="all", tune_c=False),
)
COMPARISON_LIMITATION = (
    "A and B validate on different samples (873 versus 855 paired trials). Differences cannot be "
    "attributed solely to leakage correction: training membership, calibration, CV folds and selected C "
    "can also differ. Neither split is a newly pristine independent test or verified subject-independent split."
)
FINGERPRINT_COLUMNS = ["relative_path", "split", "label", "subject_id", "bytes", "sha256", "pixels_sha256", "height", "width"]


def pool_fingerprint(index):
    pool = index[index.split.isin(["training", "development"])][FINGERPRINT_COLUMNS].copy()
    pool = pool.sort_values("relative_path")
    for col in ("bytes", "height", "width"):
        pool[col] = pool[col].astype(int)
    raw = json.dumps(pool.to_dict("records"), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_frozen_protocol(index, protocol_dir):
    """Never silently expand utilization, change selected paths, or infer evaluation identities."""
    directory = Path(protocol_dir)
    spec = json.loads((directory / "lcc_baseline_v1.json").read_text(encoding="utf-8"))
    raw = (directory / "lcc_baseline_v1_sources.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["selection_sha256"]:
        raise ValueError("Frozen selection checksum mismatch")
    if hashlib.sha256((directory / "lcc_baseline_v1_holdout_keys.csv").read_bytes()).hexdigest() != spec["holdout_keys_sha256"]:
        raise ValueError("Frozen historical trial-key checksum mismatch")
    if pool_fingerprint(index) != spec["pool_inventory_fingerprint"]:
        raise ValueError("Training/development inventory differs from the approved protocol; investigate, do not resample")
    sources = pd.read_csv(directory / "lcc_baseline_v1_sources.csv", keep_default_na=False)
    if len(sources) != 1370 or sources.relative_path.duplicated().any() or sources.pixels_sha256.nunique() != 1370:
        raise ValueError("Approved 1,370-source selection or exact-pixel uniqueness changed")
    actual = index.set_index("relative_path")
    for row in sources.itertuples(index=False):
        if row.split not in ("training", "development"):
            raise ValueError("Official evaluation must not be a selected source")
        observed = actual.loc[row.relative_path]
        for col in FINGERPRINT_COLUMNS[1:]:
            if str(observed[col]) != str(getattr(row, col)):
                raise ValueError(f"Frozen source metadata changed: {row.relative_path}/{col}")
    for experiment, column, counts in (("A", "historical_partition", (788, 582)), ("B", "corrected_partition", (800, 570))):
        if set(sources[column]) != {"training", "holdout"}:
            raise ValueError(f"Invalid {experiment} partition roles")
        if tuple(int((sources[column] == role).sum()) for role in ("training", "holdout")) != counts:
            raise ValueError(f"Incorrect {experiment} partition sizes")
        for field in ("subject_id", "pixels_sha256"):
            if sources.groupby(field)[column].nunique().max() != 1:
                raise ValueError(f"{experiment} partition crosses {field}")
    if sources.groupby("component_id").corrected_partition.nunique().max() != 1:
        raise ValueError("Corrected partition crosses a component")
    # Publication copy: derive the linked component from the checksum-verified
    # private manifest instead of embedding real dataset identifier strings.
    component_subjects = sources.groupby("component_id").subject_id.nunique()
    linked = sources[sources.component_id.isin(component_subjects[component_subjects > 1].index)]
    if linked.component_id.nunique() != 1 or set(linked.corrected_partition) != {"training"}:
        raise ValueError("Approved linked component assignment changed")
    return sources, spec


def make_partition(manifest, sources, experiment, paired_dir):
    column = {"A": "historical_partition", "B": "corrected_partition"}[experiment]
    roles = sources.groupby("subject_id")[column].first().to_dict()
    components = sources.groupby("subject_id").component_id.first().to_dict()
    result = manifest.copy()
    result["partition"] = result.subject_id.map(roles)
    result["component_id"] = result.subject_id.map(components)
    if result.partition.isna().any() or result.component_id.isna().any():
        raise ValueError("Prepared manifest contains unapproved subjects")
    for col in ("initial_path", "retake_path"):
        result[col] = result[col].map(lambda p: str((Path(paired_dir) / p).resolve()))
        if any(not Path(p).is_relative_to(Path(paired_dir).resolve()) for p in result[col]):
            raise ValueError("Prepared path escapes scratch directory")
    for role in ("training", "holdout"):
        part = result[result.partition == role]
        if set(part.label) != {"live", "replay"}:
            raise ValueError(f"Both classes are required in {experiment}/{role}")
    if experiment == "B" and result.groupby("component_id").partition.nunique().max() != 1:
        raise ValueError("Corrected paired manifest crosses component boundaries")
    return result


def cv_membership(fit, experiment):
    """Export precisely the GroupKFold memberships used by unchanged ReplayClassifier.fit_cv."""
    grouping = "subject_id" if experiment == "A" else "component_id"
    groups = fit[grouping].to_numpy()
    folds = min(3, len(set(groups)))
    if folds < 2:
        raise ValueError("At least two training groups are required")
    rows = []
    for fold, (a, b) in enumerate(GroupKFold(n_splits=folds).split(np.zeros(len(fit)), groups=groups), 1):
        if set(groups[a]) & set(groups[b]):
            raise AssertionError("Inner CV grouping overlap")
        if experiment == "B" and set(fit.iloc[a].component_id) & set(fit.iloc[b].component_id):
            raise AssertionError("Inner CV component overlap")
        for role, indices in (("fit", a), ("validation", b)):
            if set(fit.iloc[indices].label) != {"live", "replay"}:
                raise ValueError(f"Inner CV fold {fold}/{role} lacks a class")
            for i in indices:
                row = fit.iloc[int(i)]
                rows.append(dict(fold=fold, role=role, fit_row=int(i), subject_id=row.subject_id,
                                 component_id=row.component_id, group_id=groups[i], label=row.label,
                                 condition=row.condition, trial_id=row.trial_id))
    return pd.DataFrame(rows), groups


def detailed_metrics(trials):
    """Rates from original per-trial predictions; label order is live=0, replay=1."""
    from sklearn.metrics import confusion_matrix
    rows = []
    ordered = [c for c in ("normal_light", "dim_light", "mild_blur") if c in set(trials.condition)] + ["overall"]
    triggered = trials.retake_triggered.astype(str).str.lower().map({"true": True, "false": False})
    if triggered.isna().any():
        raise ValueError("Invalid retake flags")
    for condition in ordered:
        part = trials if condition == "overall" else trials[trials.condition == condition]
        live, spoof = part.ground_truth == "live", part.ground_truth == "replay"
        if not live.any() or not spoof.any():
            raise ValueError("Both classes are required for rates")
        for method, pred, timing in (("Baseline (No Retake)", "baseline_pred", "baseline_time_ms"),
                                     ("One Optional Retake", "retake_pred", "retake_time_ms")):
            if not set(part[pred]) <= {"live", "replay"}:
                raise ValueError("Unknown predicted class")
            tn, fp, fn, tp = confusion_matrix(part.ground_truth, part[pred], labels=["live", "replay"]).ravel()
            apcer, bpcer = fn/(fn+tp), fp/(tn+fp)
            retakes = triggered.loc[part.index] if pred == "retake_pred" else pd.Series(False, index=part.index)
            latency = pd.to_numeric(part[timing], errors="raise")
            rows.append(dict(condition=condition, method=method, n_trials=len(part), genuine=int(live.sum()), spoof=int(spoof.sum()),
                tn_live_correct=int(tn), fp_live_rejected=int(fp), fn_spoof_accepted=int(fn), tp_spoof_rejected=int(tp),
                apcer_pct=100*apcer, bpcer_pct=100*bpcer, acer_pct=50*(apcer+bpcer),
                balanced_accuracy_pct=100-50*(apcer+bpcer), accuracy_pct=100*(tn+tp)/len(part),
                retake_rate_pct=100*float(retakes.mean()), live_retry_rate_pct=100*float(retakes[live].mean()),
                spoof_retake_rate_pct=100*float(retakes[spoof].mean()),
                latency_mean_ms=float(latency.mean()), latency_median_ms=float(latency.median()),
                latency_p95_ms=float(latency.quantile(.95))))
    return pd.DataFrame(rows)


def peak_memory():
    """OS process high-water RSS, not Python-only tracemalloc or a sampled estimate."""
    import psutil
    info = psutil.Process().memory_info()
    if sys.platform == "win32":
        peak, method = int(info.peak_wset), "Windows PeakWorkingSetSize (bytes)"
    else:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = int(raw if sys.platform == "darwin" else raw*1024)
        method = "getrusage(RUSAGE_SELF).ru_maxrss (converted to bytes)"
    return dict(rss_bytes=int(info.rss), peak_rss_bytes=peak, peak_method=method)


def plot_confusions(metrics, destination):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(8, 13))
    for ax, row in zip(axes.flat, metrics.itertuples(index=False)):
        matrix = np.array([[row.tn_live_correct, row.fp_live_rejected], [row.fn_spoof_accepted, row.tp_spoof_rejected]])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center")
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["live", "replay"], yticklabels=["live", "replay"],
               xlabel="Predicted", ylabel="True", title=f"{row.condition}: {row.method}")
    fig.tight_layout()
    fig.savefig(destination, dpi=120)
    plt.close(fig)


def run_worker(config_path):
    """Run exactly one configuration in a fresh CPU process. No raw dataset path is accepted."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("experiment") not in ("A", "B"):
        raise ValueError("Only approved A/B protocols are supported")
    configuration = next((c for c in CONFIGURATIONS if c["name"] == config.get("configuration")), None)
    if configuration is None:
        raise ValueError("Unknown baseline configuration")
    from src.evaluate import calibrate_quality_thresholds, evaluate_paired, plot_comparison
    from src.features import detect_and_normalize_face, extract_lbp_features
    from src.model import ReplayClassifier, LABEL_TO_INT
    cv2.setNumThreads(int(config.get("cpu_threads", 2)))
    started = time.perf_counter()
    out = Path(config["output_dir"]).resolve()
    if not out.is_dir() or (out / "replay_svm.joblib").exists():
        raise ValueError("Worker requires a fresh pre-created output directory")
    frame = pd.read_csv(config["paired_partition_csv"])
    if hashlib.sha256(Path(config["paired_partition_csv"]).read_bytes()).hexdigest() != config["paired_partition_sha256"]:
        raise ValueError("Worker partition checksum mismatch")
    if frame.partition.isna().any() or set(frame.partition) != {"training", "holdout"}:
        raise ValueError("Invalid paired partition")
    allowed_root = Path(config["paired_root"]).resolve()
    for col in ("initial_path", "retake_path"):
        if any(not Path(p).resolve().is_relative_to(allowed_root) for p in frame[col]):
            raise ValueError("Worker may only read generated paired images")
        for path in frame[col]:
            if cv2.imread(str(path)) is None:
                raise ValueError(f"Prepared image missing or unreadable: {path}")
    train, validation = frame[frame.partition == "training"].copy(), frame[frame.partition == "holdout"].copy()
    if set(train.subject_id) & set(validation.subject_id):
        raise ValueError("Outer filename-ID overlap")
    if config["experiment"] == "B" and set(train.component_id) & set(validation.component_id):
        raise ValueError("Corrected outer component overlap")
    print(f"Calibrating on {len(train)} outer-training initial frames", flush=True)
    begin = time.perf_counter()
    brightness, sharpness = calibrate_quality_thresholds(train, pre_cropped=True)
    calibration_s = time.perf_counter()-begin
    fit = train[train.condition == "normal_light"].copy() if configuration["train_conditions"] == "normal_light" else train.copy()
    if set(fit.label) != {"live", "replay"}:
        raise ValueError("Both fitting classes are required")
    begin = time.perf_counter()
    feature_count = 531 if configuration["lbp_mode"] == "block" else 59
    X = np.empty((len(fit), feature_count), dtype=np.float64)
    y = np.empty(len(fit), dtype=int)
    for number, row in enumerate(fit.itertuples(index=False), 1):
        image = cv2.imread(str(row.initial_path))
        if image is None:
            raise ValueError(f"Prepared image became unreadable: {row.initial_path}")
        face, _, _ = detect_and_normalize_face(image, pre_cropped=True)
        X[number - 1] = extract_lbp_features(face, mode=configuration["lbp_mode"])
        y[number - 1] = LABEL_TO_INT[str(row.label)]
        del image, face
        if number % 100 == 0 or number == len(fit):
            print(f"Features {number}/{len(fit)} | {time.perf_counter()-begin:.1f}s | "
                  f"RSS {peak_memory()['rss_bytes']/2**20:.0f} MiB", flush=True)
    feature_s = time.perf_counter()-begin
    if configuration["tune_c"]:
        cv_rows, groups = cv_membership(fit, config["experiment"])
        cv_rows.to_csv(out / "inner_cv_membership.csv", index=False)
        del cv_rows
    else:
        write_json(out / "inner_cv_not_used.json", dict(reason="Historical image-LBP configuration fixes C=1; no C selection."))
    write_json(out / "calibration.json", dict(brightness=brightness, sharpness=sharpness,
        method="Unchanged calibrate_quality_thresholds on outer-training initial images only (all conditions).",
        training_pairs=len(train), validation_pairs=len(validation),
        calibration_subjects=sorted(train.subject_id.unique()), validation_subjects=sorted(validation.subject_id.unique())))
    model = ReplayClassifier(lbp_mode=configuration["lbp_mode"], brightness_threshold=brightness,
                             sharpness_threshold=sharpness, pre_cropped=True)
    print("Fitting original SVM" + (" with original C grid / GroupKFold" if configuration["tune_c"] else " with fixed C=1"), flush=True)
    begin, cpu_begin = time.perf_counter(), time.process_time()
    if configuration["tune_c"]:
        model.fit_cv(X, y, groups)
    else:
        model.fit(X, y)
    fit_s, fit_cpu_s = time.perf_counter()-begin, time.process_time()-cpu_begin
    after_fit_memory = peak_memory()
    feature_matrix_bytes = int(X.nbytes)
    del X, y
    if configuration["tune_c"]:
        del groups
    gc.collect()
    model_path = out / "replay_svm.joblib"
    model.save(str(model_path))
    print(f"Model saved; evaluating {len(validation)} holdout trials before/after retake", flush=True)
    begin = time.perf_counter()
    trials, legacy = evaluate_paired(model, validation, brightness_threshold=brightness, sharpness_threshold=sharpness)
    evaluation_s = time.perf_counter()-begin
    trials.to_csv(out / "trial_decisions.csv", index=False)
    legacy.to_csv(out / "metrics_summary.csv", index=False)
    metrics = detailed_metrics(trials)
    metrics.to_csv(out / "metrics_detailed.csv", index=False)
    metrics[["condition", "method", "tn_live_correct", "fp_live_rejected", "fn_spoof_accepted", "tp_spoof_rejected"]].to_csv(out / "confusion_matrices.csv", index=False)
    plot_comparison(legacy, str(out / "comparison_plot.png"))
    plot_confusions(metrics, out / "confusion_matrices_plot.png")
    if config["experiment"] == "A":
        reference = pd.read_csv(config["historical_metrics_csv"])
        comparison = legacy.merge(reference, on=["condition", "method"], how="outer", suffixes=("_reproduced", "_historical"), validate="one_to_one")
        for metric in ("apcer_pct", "bpcer_pct", "acer_pct", "n_trials", "live_retry_rate_pct", "avg_time_ms"):
            comparison[f"{metric}_delta"] = comparison[f"{metric}_reproduced"]-comparison[f"{metric}_historical"]
        comparison.to_csv(out / "historical_comparison.csv", index=False)
    resources = dict(experiment=config["experiment"], configuration=configuration["name"],
        calibration_seconds=calibration_s, feature_extraction_seconds=feature_s,
        training_duration_seconds=fit_s, training_cpu_seconds=fit_cpu_s,
        training_duration_scope="SVM C search (where enabled) plus final scaler/SVM fit; excludes calibration and feature extraction.",
        evaluation_wall_seconds=evaluation_s, worker_wall_seconds=time.perf_counter()-started,
        feature_matrix_bytes=feature_matrix_bytes, fitted_rows=len(fit), selected_c=float(model.c_value),
        model_size_bytes=model_path.stat().st_size, model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        after_fit_memory=after_fit_memory, memory=peak_memory(),
        memory_scope="Fresh worker process OS high-water RSS including imports, calibration, features, fit/CV, evaluation and per-worker plotting; not Python-only allocation.",
        latency_scope="Original per-trial CPU wall latency, excluding image file reads; original milliseconds rounded to 0.001ms. No warmup; baseline executes before retake.",
        cpu_threads=cv2.getNumThreads(), machine=platform.machine(), processor=platform.processor(), logical_cpus=os.cpu_count(),
        comparison_limitation=COMPARISON_LIMITATION)
    write_json(out / "resources.json", resources)
    return resources


def aggregate_results(run):
    import matplotlib.pyplot as plt
    run = Path(run)
    metrics, resources = [], []
    for experiment in ("A", "B"):
        for conf in CONFIGURATIONS:
            directory = run / f"experiment_{experiment}" / conf["name"]
            if not (directory / "resources.json").is_file():
                continue
            frame = pd.read_csv(directory / "metrics_detailed.csv")
            frame.insert(0, "experiment", experiment)
            frame.insert(1, "configuration", conf["name"])
            metrics.append(frame)
            resource = json.loads((directory / "resources.json").read_text())
            resources.append(dict(experiment=experiment, configuration=conf["name"],
                training_duration_seconds=resource["training_duration_seconds"],
                peak_rss_bytes=resource["memory"]["peak_rss_bytes"], model_size_bytes=resource["model_size_bytes"]))
    if not metrics:
        return
    combined = pd.concat(metrics, ignore_index=True)
    combined.to_csv(run / "experiments_comparison.csv", index=False)
    resource_frame = pd.DataFrame(resources)
    resource_frame.to_csv(run / "resources_comparison.csv", index=False)
    for conf in CONFIGURATIONS:
        part = combined[combined.configuration == conf["name"]]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for (experiment, method), group in part.groupby(["experiment", "method"], sort=False):
            for ax, metric, title in ((axes[0], "acer_pct", "ACER (%)"), (axes[1], "balanced_accuracy_pct", "Balanced accuracy (%)")):
                ax.plot(group.condition, group[metric], marker="o", label=f"{experiment}: {method}")
                ax.set(ylabel=title)
                ax.tick_params(axis="x", rotation=15)
                ax.grid(alpha=.25)
                ax.legend(fontsize=7)
        fig.suptitle(conf["name"]+": different validation samples; no causal attribution to grouping alone", fontsize=10)
        fig.tight_layout()
        fig.savefig(run / f"{conf['name']}_experiment_comparison_plot.png", dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = resource_frame.experiment+"/"+resource_frame.configuration
    for ax, col, divisor, title in ((axes[0], "training_duration_seconds", 1, "Fit + CV wall seconds"),
                                    (axes[1], "peak_rss_bytes", 1024**2, "Worker peak RSS (MiB)"),
                                    (axes[2], "model_size_bytes", 1024, "Model size (KiB)")):
        ax.bar(labels, resource_frame[col]/divisor)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=70, labelsize=7)
    fig.tight_layout()
    fig.savefig(run / "resource_comparison_plot.png", dpi=120)
    plt.close(fig)
    (run / "EXPERIMENT_REPORT.md").write_text(
        "# Paired baseline experiments\n\n"+COMPARISON_LIMITATION+"\n\n"
        "Both protocols preserve the approved 1,370 source paths. A retains 788/582 sources; B uses 800/570. "
        "B binds the duplicate-linked filename identities into one component, including inner CV. Calibration reads only each outer training partition.\n\n"
        "Source preparation, JPEG encoding, face normalization, LBP, StandardScaler, class-balanced LinearSVC and retake logic are unchanged. "
        "Simulated retakes and correlated frames do not establish real user benefit or verified subject independence.\n\n"
        "metrics_summary.csv preserves the historical rounded format; metrics_detailed.csv recomputes rates and confusion counts from the same original decisions. "
        "Balanced accuracy = 100 - ACER. Retake rates are reported overall and by class. Confusion matrices use live/replay row and column order.\n\n"
        "Resource measurements use fresh CPU workers. Training duration includes C search and final fit; other phases are separate. "
        "Peak memory is whole-worker high-water RSS, including native libraries and plotting. Latency is original CPU wall inference time excluding disk reads; "
        "hardware and library differences prevent direct speed claims against historical timings.\n\n"
        "Historical command lines and full original environment were not recorded; the three configurations follow the approved reconstruction. "
        "Historical metric differences are exported without an accuracy pass/fail claim. Official evaluation is never fitted or scored.\n",
        encoding="utf-8")


def run_paired_baselines(root, run, project, index, report, *, run_a=False, run_b=False,
                         cpu_threads=2,
                         checkpoint_callback=None):
    """Prepare incrementally once per attempt; resume checksum-verified configurations."""
    if not run_a and not run_b:
        raise ValueError("Select Experiment A and/or B explicitly")
    if report["errors"]:
        raise ValueError("Dataset integrity errors block execution")
    root, run, project = map(lambda p: Path(p).resolve(), (root, run, project))
    if not run.is_dir():
        raise ValueError("Create a run directory with new_run/select_training_run first")
    for protected in (root, project / "outputs", project / "src", project / "protocols", Path("/kaggle/input")):
        if run.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(run):
            raise ValueError(f"Run directory overlaps protected location: {protected}")
    from src.prepare_lcc_fasd import prepare_lcc_fasd
    sources, spec = validate_frozen_protocol(index, project / "protocols")
    if int(cpu_threads) < 1:
        raise ValueError("cpu_threads must be positive")
    # Always check selected bytes before preparation or resuming; no evaluation images read.
    for row in sources.itertuples(index=False):
        if file_digest(root / row.relative_path) != row.sha256:
            raise ValueError(f"Selected source changed since audit: {row.relative_path}")
    context = dict(schema_version=1, protocol_spec=spec, cpu_threads=int(cpu_threads),
        sources_sha256=hashlib.sha256(sources.to_csv(index=False).encode()).hexdigest(),
        dataset_root=str(root), python=sys.version, opencv=cv2.__version__,
        packages={n:importlib.metadata.version(n) for n in ("numpy","scipy","pandas","scikit-learn","scikit-image","joblib")},
        code={p.relative_to(project).as_posix():file_digest(p)
              for p in [project / "main.py", *sorted((project / "src").glob("*.py"))]},
        frozen_metadata={p.name:file_digest(p) for p in sorted((project / "protocols").glob("lcc_baseline_v1*"))})
    context_key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    context_path = run / "training_context.json"
    if context_path.exists() and json.loads(context_path.read_text(encoding="utf-8")) != context:
        raise ValueError("Run source/environment/protocol changed; use a fresh run")
    atomic_json(context_path, context)
    requested = [(e,c) for e,enabled in (("A",run_a),("B",run_b)) if enabled for c in CONFIGURATIONS]
    completed = []
    for experiment, conf in requested:
        destination = run / f"experiment_{experiment}" / conf["name"]
        if checkpoint_valid(destination, context_key, experiment, conf["name"]):
            completed.append(f"{experiment}/{conf['name']}")
            print(f"Reusing completed {completed[-1]} (all artifact checksums match)", flush=True)
        elif destination.exists():
            # Preserve an interrupted/corrupt attempt, but never reuse it as completed.
            retained = run / "incomplete_attempts" / f"{experiment}_{conf['name']}_{uuid.uuid4().hex[:8]}"
            retained.parent.mkdir(parents=True, exist_ok=True)
            destination.rename(retained)
    started = time.perf_counter()
    def status(stage):
        atomic_json(run / "run_status.json", dict(stage=stage, requested=[f"{e}/{c['name']}" for e,c in requested],
            completed=list(completed), completed_count=len(completed), total=len(requested),
            invocation_elapsed_seconds=time.perf_counter()-started, updated_unix_seconds=time.time()))
    def publish():
        aggregate_results(run)
        if checkpoint_callback is not None:
            checkpoint_callback(run)
    (run / "COMPARISON_LIMITATION.txt").write_text(COMPARISON_LIMITATION+"\n", encoding="utf-8")
    sources.to_csv(run / "frozen_selected_sources.csv", index=False)
    status("ready")
    try:
        if len(completed) == len(requested):
            print("All requested configurations already complete; no preparation or fitting needed.", flush=True)
            status("completed")
            return run
        with tempfile.TemporaryDirectory(prefix="ipa_paired_", dir=run) as scratch:
            paired = Path(scratch) / "data_lcc"
            status("preparing paired images")
            with ProgressMonitor("paired preparation", run / "execution_progress.csv"):
                manifest = prepare_lcc_fasd(str(root), str(paired), max_trials_per_condition=3, seed=42)
            preparation_s = time.perf_counter()-started
            preparation_memory = peak_memory()
            if len(manifest) != 2055:
                raise ValueError("Expected exactly 2,055 prepared trials")
            atomic_json(run / "preparation.json", dict(paired_trials=2055, prepared_images=4110,
                preparation_seconds=preparation_s, shared_parent_memory=preparation_memory,
                note="Original incremental preparation; at most a few raw frames in memory. Scratch shared by configurations, removed after this attempt."))
            original_keys = pd.read_csv(project / "protocols/lcc_baseline_v1_holdout_keys.csv")
            for experiment, enabled in (("A", run_a), ("B", run_b)):
                if not enabled:
                    continue
                target = run / f"experiment_{experiment}"
                target.mkdir(exist_ok=True)
                frame = make_partition(manifest, sources, experiment, paired)
                sizes = tuple(int((frame.partition == role).sum()) for role in ("training", "holdout"))
                if sizes != ((1182,873) if experiment == "A" else (1200,855)):
                    raise ValueError("Approved paired partition counts changed")
                if experiment == "A":
                    keys = ["subject_id", "condition", "trial_id", "label"]
                    if not frame[frame.partition == "holdout"][keys].reset_index(drop=True).equals(original_keys[keys]):
                        raise ValueError("Historical trial keys no longer match")
                worker_csv = Path(scratch) / f"partition_{experiment}.csv"
                frame.to_csv(worker_csv, index=False)
                portable = frame.copy()
                for col in ("initial_path", "retake_path"):
                    portable[col] = portable[col].map(lambda p: Path(p).relative_to(paired).as_posix())
                portable.to_csv(target / "paired_partition.csv", index=False)
                del portable
                write_json(target / "protocol.json", dict(experiment=experiment, grouping="filename_ID" if experiment=="A" else "component_ID",
                    source_counts={r:int((sources["historical_partition" if experiment=="A" else "corrected_partition"]==r).sum()) for r in ("training","holdout")},
                    paired_counts=dict(zip(("training", "holdout"), sizes)),
                    seed=42, trials=3, comparison_limitation=COMPARISON_LIMITATION, protocol_spec=spec))
                for conf in CONFIGURATIONS:
                    key = f"{experiment}/{conf['name']}"
                    if key in completed:
                        continue
                    destination = target / conf["name"]
                    destination.mkdir(exist_ok=False)
                    config = dict(experiment=experiment, configuration=conf["name"], paired_partition_csv=str(worker_csv),
                        paired_partition_sha256=file_digest(worker_csv), paired_root=str(paired),
                        output_dir=str(destination), cpu_threads=int(cpu_threads),
                        historical_metrics_csv=str(project / "reference_metrics" / f"{conf['historical']}.csv"))
                    if not Path(config["historical_metrics_csv"]).is_file():
                        config["historical_metrics_csv"] = str(project / "outputs" / conf["historical"] / "metrics_summary.csv")
                    config_path = Path(scratch) / f"worker_{experiment}_{conf['name']}.json"
                    write_json(config_path, config)
                    public_config = dict(config, paired_partition_csv="<temporary partition CSV>", paired_root="<temporary paired images>")
                    write_json(destination / "configuration.json", public_config)
                    command = [sys.executable, "-B", "-m", "src.paired_baseline", "--worker-config", str(config_path)]
                    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
                    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                        env[name] = str(cpu_threads)
                    status("running " + key)
                    print(f"Configuration {len(completed)+1}/{len(requested)}: {key}; fresh CPU worker", flush=True)
                    with (destination / "worker.log").open("w", encoding="utf-8") as log, \
                         ProgressMonitor(key, run / "execution_progress.csv", worker_log=destination / "worker.log"):
                        subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                    save_checkpoint(destination, context_key, experiment, conf["name"])
                    completed.append(key)
                    status("checkpoint saved " + key)
                    publish()
                    resource = json.loads((destination / "resources.json").read_text())
                    rough_remaining = resource.get("worker_wall_seconds", 0) * (len(requested)-len(completed))
                    print(f"Completed {len(completed)}/{len(requested)} | elapsed {time.perf_counter()-started:.0f}s | "
                          f"rough remaining {rough_remaining/60:.1f} min (last-worker estimate; configurations differ)", flush=True)
                    print(pd.read_csv(destination / "metrics_detailed.csv").to_string(index=False), flush=True)
                    gc.collect()
                del frame
        status("completed")
    except BaseException:
        status("interrupted; rerun to resume completed checkpoints")
        raise
    finally:
        publish()
    return run


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CPU worker for approved paired baseline experiments")
    parser.add_argument("--worker-config", type=Path, required=True)
    run_worker(parser.parse_args().worker_config)
