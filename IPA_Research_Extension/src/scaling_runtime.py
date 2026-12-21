"""Independent Phase 2 runner: original image/model algorithms, frozen B holdout."""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import cv2
import numpy as np
import pandas as pd

from src.features import compute_quality_metrics, detect_and_normalize_face, extract_lbp_features
from src.kaggle_baseline import EXPECTED, new_run, write_json
from src.model import ReplayClassifier, LABEL_TO_INT
from src.notebook_state import _audit_code, _file_state, LEGACY_AUDIT_CODE
from src.paired_baseline import (cv_membership, detailed_metrics, make_partition, peak_memory,
                                 plot_confusions, pool_fingerprint, validate_frozen_protocol)
from src.prepare_lcc_fasd import CONDITIONS, _degrade_image, _sample_distinct_pairs, prepare_lcc_fasd
from src.scaling_protocol import LEVELS
from src.training_runtime import (ProgressMonitor, atomic_json, checkpoint_valid, file_digest,
                                  publish_results, save_checkpoint)

PRE_CROPPED = True  # User-confirmed: matches completed Experiment B; Haar remains bypassed.


def digest_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def versions():
    return {n: importlib.metadata.version(n) for n in
            ("numpy", "scipy", "pandas", "scikit-image", "scikit-learn", "joblib", "opencv-python")
            if n != "opencv-python"} | {"opencv": cv2.__version__, "python": sys.version}


def verify_pool(root, pool, cache, prior_audit=None):
    """Reuse verified receipts or the existing audit; otherwise hash source bytes, no decoding."""
    root, cache = Path(root).resolve(), Path(cache).resolve()
    if cache.is_relative_to(root) or root.is_relative_to(cache):
        raise ValueError("Scaling cache and raw dataset must not overlap")
    counts = {s: {c:int(((pool.split == s) & (pool.label == c)).sum()) for c in ("real", "spoof")}
              for s in ("training", "development")}
    state = _file_state(root, counts)
    fingerprint = pool_fingerprint(pool)
    receipt = cache / "verified_pool.json"
    signature = dict(root=str(root), fingerprint=fingerprint, files=state)
    if receipt.exists() and json.loads(receipt.read_text()) == signature:
        print("Reused verified training/development source receipt; no full audit.", flush=True)
        return
    reused = False
    if prior_audit is not None:
        prior = Path(prior_audit)
        try:
            manifest = json.loads((prior / "audit_cache.json").read_text())
            sig = manifest["signature"]
            known_code = sig["audit_code"] in (_audit_code(), LEGACY_AUDIT_CODE)
            if not known_code or sig["dataset_root"] != str(root) or sig["opencv"] != cv2.__version__:
                raise ValueError("Different audit environment")
            if manifest["files"] != _file_state(root, EXPECTED):
                raise ValueError("Prior full-audit file state differs")
            for name in ("dataset_inventory.csv", "integrity_report.json"):
                if file_digest(prior / name) != manifest["artifacts"][name]:
                    raise ValueError("Prior audit artifact hash differs")
            old = pd.read_csv(prior / "dataset_inventory.csv", keep_default_na=False)
            report = json.loads((prior / "integrity_report.json").read_text())
            reused = not report["errors"] and report["readable_images"] == len(old) and pool_fingerprint(old) == fingerprint
        except (OSError, ValueError, KeyError, TypeError):
            reused = False
    if not reused:
        print("Verifying recorded source hashes incrementally (training/development only; no decoding/evaluation).", flush=True)
        for n, row in enumerate(pool.itertuples(index=False), 1):
            if file_digest(root / row.relative_path) != row.sha256:
                raise ValueError(f"Source differs from frozen inventory: {row.relative_path}")
            if n % 1000 == 0:
                print(f"Source hash verification {n}/{len(pool)}", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    atomic_json(receipt, signature)


def verified_cache(folder, signature):
    try:
        record = json.loads((Path(folder) / "cache_complete.json").read_text())
        return (record["signature"] == signature and bool(record["artifacts"]) and
                all((Path(folder) / name).resolve().is_relative_to(Path(folder).resolve()) and
                    file_digest(Path(folder) / name) == digest for name, digest in record["artifacts"].items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def finish_cache(folder, signature):
    artifacts = {p.relative_to(folder).as_posix():file_digest(p) for p in sorted(Path(folder).rglob("*"))
                 if p.is_file() and p.name != "cache_complete.json"}
    atomic_json(Path(folder) / "cache_complete.json", dict(signature=signature, artifacts=artifacts))


def checked_image(root, row):
    path = Path(root) / row["relative_path"]
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        raise ValueError(f"Source changed before preparation: {path}")
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image unreadable: {path}")
    return image


def jpeg_roundtrip(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("JPEG preparation failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def read_quality(folder):
    """JSON float round-trip avoids CSV parser/version precision differences."""
    return pd.DataFrame(json.loads((Path(folder) / "quality.json").read_text()))


def frozen_pairs(root, cache, inventory, sources, trace, signature, expected_counts=(1200,855)):
    """Regenerate the ORIGINAL shared RNG stream once; expanded data never changes it."""
    folder = Path(cache) / ("frozen_B_" + signature[:16])
    if verified_cache(folder, signature):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    images = folder / "images"
    for row in sources.itertuples(index=False):
        if file_digest(Path(root) / row.relative_path) != row.sha256:
            raise ValueError("Historical source changed before frozen trial preparation")
    # Original algorithm reads only its historical source selection, not official evaluation.
    manifest = prepare_lcc_fasd(str(root), str(images), max_trials_per_condition=3, seed=42)
    frame = make_partition(manifest, sources, "B", images)
    keys = ["subject_id", "label", "condition", "trial_id"]
    if frame[keys].to_dict("records") != trace[keys].to_dict("records"):
        raise ValueError("Original pairing order differs from frozen historical trace")
    for col in ("initial_source_path", "retake_source_path"):
        frame[col] = trace[col].to_numpy()
    if (int((frame.partition == "training").sum()), int((frame.partition == "holdout").sum())) != expected_counts:
        raise ValueError("Frozen B paired counts changed")
    for col in ("initial_path", "retake_path"):
        frame[col] = frame[col].map(lambda p:Path(p).relative_to(folder).as_posix())
    frame.to_csv(folder / "trials.csv", index=False)
    finish_cache(folder, signature)
    return folder


def absolute_trials(folder, partition):
    frame = pd.read_csv(Path(folder) / "trials.csv")
    frame = frame[frame.partition == partition].copy().reset_index(drop=True)
    for col in ("initial_path", "retake_path"):
        frame[col] = frame[col].map(lambda p:str(Path(folder) / p))
    return frame


def extra_pairs(selected, base, seed=42):
    """Original pair sampler, uncapped ceil(n/2); existing same-ID/class anchor for singleton additions."""
    extra = selected[~selected.relative_path.isin(base.relative_path)]
    rng = np.random.default_rng(seed)
    for subject in sorted(extra.subject_id.unique()):
        for cls in ("real", "spoof"):
            group = extra[(extra.subject_id == subject) & (extra.label == cls)]
            if group.empty:
                continue
            paths = group.sort_values(["split", "relative_path"], key=lambda col:col.map({"training":0,"development":1}) if col.name == "split" else col).relative_path.tolist()
            if len(paths) == 1:
                anchors = base[(base.subject_id == subject) & (base.label == cls)].relative_path.sort_values().tolist()
                if not anchors:
                    raise ValueError("Unpairable singleton addition")
                paths.append(anchors[0])
            n_trials = math.ceil(len(paths) / 2)
            for condition in CONDITIONS:
                # Yield the shared generator so the caller consumes identical degradation draws
                # BETWEEN pair sampling calls, exactly as the original preparation loop does.
                for trial, (initial, retake) in enumerate(_sample_distinct_pairs(paths, n_trials, rng), 1):
                    yield dict(subject_id=subject, label="live" if cls == "real" else "replay", condition=condition,
                        trial_id=f"extra_{trial}", initial_source_path=initial, retake_source_path=retake,
                        component_id=group.component_id.iloc[0]), rng


def cache_features(folder, base_frame, selected, base, raw_root, signature, base_cache=None):
    """Cache float64 NORMAL initial LBP vectors and all-condition initial qualities, no raw images."""
    folder = Path(folder)
    if verified_cache(folder, signature):
        print("Reused verified feature cache:", folder.name, flush=True)
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    quality, fit_rows, pair_rows = [], [], []
    added = selected[~selected.relative_path.isin(base.relative_path)]
    additional_rows = sum(math.ceil(max(2,len(g))/2) for _,g in added.groupby(["subject_id","label"]))
    expected_rows = int((base_frame.condition == "normal_light").sum()) + additional_rows
    vectors = np.lib.format.open_memmap(folder / "features.npy", mode="w+",dtype=np.float64,shape=(expected_rows,531))
    def record(image, row):
        face, _, _ = detect_and_normalize_face(image, pre_cropped=PRE_CROPPED)
        q = compute_quality_metrics(face)
        quality.append(dict(condition=row["condition"], **q))
        if row["condition"] == "normal_light":
            vectors[len(fit_rows)] = extract_lbp_features(face, mode="block")
            fit_rows.append(dict(row))
    if base_cache is not None:
        old = np.load(Path(base_cache) / "features.npy",mmap_mode="r",allow_pickle=False)
        vectors[:len(old)] = old
        quality = read_quality(base_cache).to_dict("records")
        fit_rows = pd.read_csv(Path(base_cache) / "fit_rows.csv").to_dict("records")
        pair_rows = pd.read_csv(Path(base_cache) / "training_pair_sources.csv").to_dict("records")
        del old
    else:
        for row in base_frame.to_dict("records"):
            image = cv2.imread(row["initial_path"])
            if image is None:
                raise ValueError("Frozen B0 image unreadable")
            record(image, row)
            pair_rows.append({k:v for k,v in row.items() if not k.endswith("_path") or "source" in k})
    lookup = selected.set_index("relative_path").to_dict("index")
    for p, row in base.set_index("relative_path").to_dict("index").items():
        lookup.setdefault(p, row)
    for number, (row, rng) in enumerate(extra_pairs(selected, base), 1):
        initial = checked_image(raw_root, dict(lookup[row["initial_source_path"]], relative_path=row["initial_source_path"]))
        retake = checked_image(raw_root, dict(lookup[row["retake_source_path"]], relative_path=row["retake_source_path"]))
        initial_out = _degrade_image(initial, row["condition"], rng)
        retake_condition = "normal_light" if row["condition"] == "normal_light" or rng.random() < .90 else row["condition"]
        # Retake transforms consume the original RNG draws even though training fits initial frames only.
        retake_out = _degrade_image(retake, retake_condition, rng)
        record(jpeg_roundtrip(initial_out), row)
        pair_rows.append(dict(row, retake_condition=retake_condition))
        del initial, retake, initial_out, retake_out
        if number % 200 == 0:
            print(f"Additional training trials {number}; RSS {peak_memory()['rss_bytes']/2**20:.0f} MiB", flush=True)
    if len(fit_rows) != expected_rows:
        raise ValueError("Feature cache sample count differs from pairing plan")
    vectors.flush()
    del vectors
    fit = pd.DataFrame(fit_rows)
    fit[["subject_id", "label", "condition", "trial_id", "component_id", "initial_source_path", "retake_source_path"]].to_csv(folder / "fit_rows.csv", index=False)
    pd.DataFrame(quality).to_csv(folder / "quality.csv", index=False, float_format="%.17g")
    write_json(folder / "quality.json", quality)
    pd.DataFrame(pair_rows).to_csv(folder / "training_pair_sources.csv", index=False)
    finish_cache(folder, signature)
    return folder


def calibrate_cached(quality):
    """Identical percentile arithmetic to original calibrate_quality_thresholds; parity-tested."""
    normal = quality[quality.condition == "normal_light"]
    dim = quality[quality.condition == "dim_light"]
    blur = quality[quality.condition == "mild_blur"]
    if normal.empty or dim.empty or blur.empty:
        raise ValueError("Original three-condition calibration requires all conditions")
    brightness = .5 * (float(np.percentile(dim.brightness,90)) + float(np.percentile(normal.brightness,10)))
    sharpness = .5 * (float(np.percentile(blur.sharpness,90)) + float(np.percentile(normal.sharpness,10)))
    return round(brightness,2), round(sharpness,2)


def run_scaling_worker(config_path):
    config = json.loads(Path(config_path).read_text())
    if config["level"] not in LEVELS or config.get("final_evaluation", False):
        raise ValueError("Only B0-B3 internal validation is supported")
    cv2.setNumThreads(2)
    out = Path(config["output_dir"])
    plan = Path(config["plan_dir"])
    started = time.perf_counter()
    selected = pd.read_csv(plan / f"{config['level']}_training_sources.csv", keep_default_na=False)
    base = pd.read_csv(plan / "B0_training_sources.csv", keep_default_na=False)
    training = absolute_trials(config["frozen_pairs"], "training")
    validation = absolute_trials(config["frozen_pairs"], "holdout")
    feature_root = Path(config["cache_dir"]) / "features"
    # Every level starts with the exact B0 trials; the current cache is independently bound to its manifest.
    feature_key = digest_value(dict(context=config["context"], level=config["level"], sources=file_digest(plan / f"{config['level']}_training_sources.csv")))
    cache = feature_root / feature_key
    with ProgressMonitor(f"{config['level']} feature preparation", out / "execution_progress.csv"):
        base_key=digest_value(dict(context=config["context"],level="B0",sources=file_digest(plan / "B0_training_sources.csv")))
        base_folder=feature_root / base_key
        cache_features(base_folder,training,base,base,config["dataset_root"],base_key)
        if config["level"] != "B0":
            cache_features(cache, training, selected, base, config["dataset_root"], feature_key, base_cache=base_folder)
    feature_seconds = time.perf_counter()-started
    X = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
    fit = pd.read_csv(cache / "fit_rows.csv")
    quality = read_quality(cache)
    y = np.asarray([LABEL_TO_INT[v] for v in fit.label], dtype=int)
    if X.shape != (len(fit),531) or set(y) != {0,1}:
        raise ValueError("Original 531-feature / two-class fitting contract changed")
    if set(fit.component_id) & set(validation.component_id):
        raise ValueError("Validation component entered classifier training")
    begin = time.perf_counter()
    brightness, sharpness = calibrate_cached(quality)
    calibration_s = time.perf_counter()-begin
    folds, groups = cv_membership(fit, "B")
    folds.to_csv(out / "inner_cv_membership.csv", index=False)
    write_json(out / "calibration.json", dict(brightness=brightness, sharpness=sharpness,
        method="Original percentile calibration on ALL outer-training initial conditions; normal-only classifier fitting.",
        training_initial_frames=len(quality), validation_used=False))
    model = ReplayClassifier(lbp_mode="block", pre_cropped=PRE_CROPPED,
                             brightness_threshold=brightness, sharpness_threshold=sharpness)
    print(f"Fitting {config['level']}: {len(fit)} normal initial frames, original component GroupKFold C search", flush=True)
    begin, cpu = time.perf_counter(), time.process_time()
    model.fit_cv(X, y, groups)
    fit_s, fit_cpu_s = time.perf_counter()-begin, time.process_time()-cpu
    feature_bytes = X.nbytes
    del X, y, quality, folds, groups
    gc.collect()
    model.save(str(out / "replay_svm.joblib"))
    from src.evaluate import evaluate_paired, plot_comparison
    begin = time.perf_counter()
    trials, summary = evaluate_paired(model, validation, brightness_threshold=brightness, sharpness_threshold=sharpness)
    inference_s = time.perf_counter()-begin
    trials["component_id"] = validation.component_id.to_numpy()
    trials.to_csv(out / "trial_decisions.csv", index=False)
    summary.to_csv(out / "metrics_summary.csv", index=False)
    metrics = detailed_metrics(trials)
    metrics.to_csv(out / "metrics_detailed.csv", index=False)
    metrics[["condition","method","tn_live_correct","fp_live_rejected","fn_spoof_accepted","tp_spoof_rejected"]].to_csv(out / "confusion_matrices.csv",index=False)
    plot_comparison(summary, str(out / "comparison_plot.png"))
    plot_confusions(metrics, out / "confusion_matrices_plot.png")
    pair_sources = pd.read_csv(cache / "training_pair_sources.csv")
    used = set(pair_sources.initial_source_path) | set(pair_sources.retake_source_path)
    if used != set(selected.relative_path):
        raise ValueError("Not all selected source paths were used by pairing")
    resources = dict(level=config["level"], source_images=len(selected), unique_sources_used=len(used),
        distinct_decoded_images=selected.pixels_sha256.nunique(), genuine_sources=int((selected.label=="real").sum()),
        spoof_sources=int((selected.label=="spoof").sum()), classifier_training_samples=len(fit),
        classifier_unique_initial_sources=fit.initial_source_path.nunique(), identity_components=selected.component_id.nunique(),
        classifier_training_components=fit.component_id.nunique(), preparation_and_cache_seconds=feature_seconds,
        calibration_seconds=calibration_s, training_duration_seconds=fit_s, training_cpu_seconds=fit_cpu_s,
        inference_wall_seconds=inference_s, worker_wall_seconds=time.perf_counter()-started,
        feature_matrix_bytes=int(feature_bytes), selected_c=float(model.c_value), model_size_bytes=(out / "replay_svm.joblib").stat().st_size,
        memory=peak_memory(), pre_cropped=True, haar_detection_used=False, cpu_threads=2,
        latency_scope="Original complete predict_image / predict_with_optional_retake timers including preprocessing/LBP; disk reads excluded, no warmup.")
    write_json(out / "resources.json", resources)
    shutil.copyfile(cache / "training_pair_sources.csv", out / "training_pair_sources.csv")
    return resources


def bootstrap_comparison(decisions, repeats=1000, seed=42):
    """Identical component-resampling weights across levels, methods and conditions."""
    base = decisions["B0"]
    keys = ["subject_id","condition","trial_id","ground_truth","component_id"]
    for frame in decisions.values():
        if frame[keys].to_dict("records") != base[keys].to_dict("records"):
            raise ValueError("Cannot pair uncertainty estimates: validation trials differ")
    components = sorted(base.component_id.unique())
    weights = np.random.default_rng(seed).multinomial(len(components), np.full(len(components),1/len(components)),size=repeats)
    results, differences, draws = [], [], {}
    for level, frame in decisions.items():
        for condition in (*CONDITIONS,"overall"):
            part = frame if condition == "overall" else frame[frame.condition == condition]
            for method, column in (("Baseline (No Retake)","baseline_pred"),("One Optional Retake","retake_pred")):
                counts = []
                for component in components:
                    p = part[part.component_id == component]
                    live, spoof = p.ground_truth == "live", p.ground_truth == "replay"
                    counts.append([int(live.sum()),int(spoof.sum()),int((live & (p[column]=="replay")).sum()),int((spoof & (p[column]=="live")).sum())])
                total = weights @ np.asarray(counts)
                with np.errstate(divide="ignore",invalid="ignore"):
                    bpcer,apcer = 100*total[:,2]/total[:,0],100*total[:,3]/total[:,1]
                for metric, values in {"apcer_pct":apcer,"bpcer_pct":bpcer,"acer_pct":(apcer+bpcer)/2,"balanced_accuracy_pct":100-(apcer+bpcer)/2}.items():
                    draws[(level,condition,method,metric)] = values
                    valid = values[np.isfinite(values)]
                    low, high = np.percentile(valid,[2.5,97.5]) if len(valid) else (float("nan"),float("nan"))
                    results.append(dict(level=level,condition=condition,method=method,metric=metric,low=low,high=high,valid_replicates=len(valid),components=len(components)))
                    if level != "B0":
                        delta = values-draws[("B0",condition,method,metric)]
                        valid = delta[np.isfinite(delta)]
                        low, high = np.percentile(valid,[2.5,97.5]) if len(valid) else (float("nan"),float("nan"))
                        differences.append(dict(level=level,reference="B0",condition=condition,method=method,metric=metric,low=low,high=high,valid_replicates=len(valid)))
    return pd.DataFrame(results), pd.DataFrame(differences)


def aggregate_scaling(run):
    import matplotlib.pyplot as plt
    run = Path(run)
    context_path = run / "run_context.json"
    context = json.loads(context_path.read_text())["context"] if context_path.exists() else None
    frames, decisions = [], {}
    for level in LEVELS:
        folder = run / level
        if not (folder / "completed.json").exists():
            continue
        if context is not None and not checkpoint_valid(folder,context,"scaling",level):
            continue
        metrics = pd.read_csv(folder / "metrics_detailed.csv")
        resource = json.loads((folder / "resources.json").read_text())
        for k in ("source_images","unique_sources_used","classifier_training_samples","identity_components","model_size_bytes","training_duration_seconds","inference_wall_seconds"):
            metrics[k] = resource[k]
        metrics["peak_rss_bytes"] = resource["memory"]["peak_rss_bytes"]
        metrics.insert(0,"level",level)
        frames.append(metrics)
        decisions[level] = pd.read_csv(folder / "trial_decisions.csv")
    if not frames:
        return
    combined = pd.concat(frames,ignore_index=True)
    combined.to_csv(run / "data_scaling_comparison.csv",index=False)
    if "B0" in decisions:
        intervals, deltas = bootstrap_comparison(decisions)
        intervals.to_csv(run / "component_bootstrap.csv",index=False)
        point = combined.merge(combined[combined.level=="B0"],on=["condition","method"],suffixes=("","_B0"))
        for metric in ("apcer_pct","bpcer_pct","acer_pct","balanced_accuracy_pct"):
            point[f"{metric}_difference_vs_B0"] = point[metric]-point[f"{metric}_B0"]
        point.to_csv(run / "paired_point_differences_vs_B0.csv",index=False)
        deltas.to_csv(run / "paired_component_uncertainty_vs_B0.csv",index=False)
    for x in ("unique_sources_used","classifier_training_samples"):
        fig,axes = plt.subplots(2,4,figsize=(17,7))
        for col,condition in enumerate((*CONDITIONS,"overall")):
            for row,metric in enumerate(("acer_pct","balanced_accuracy_pct")):
                ax=axes[row,col]
                for method,part in combined[combined.condition==condition].groupby("method",sort=False):
                    ax.plot(part[x],part[metric],marker="o",label=method)
                ax.set(title=condition,xlabel=x.replace("_"," "),ylabel=metric.replace("_"," "))
                ax.grid(alpha=.3)
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run / f"learning_{x}_plot.png",dpi=125)
        plt.close(fig)


def run_scaling(root, project, workspace, cache, prior_audit, bundle_hashes, zip_path):
    root,project,workspace,cache = (Path(p).resolve() for p in (root,project,workspace,cache))
    for protected in (root, Path("/kaggle/input").resolve()):
        if workspace.is_relative_to(protected) or protected.is_relative_to(workspace):
            raise ValueError("Scaling output workspace overlaps read-only inputs")
    if Path("/kaggle/input").is_dir() and not workspace.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Kaggle scaling outputs must stay in /kaggle/working")
    plan = project / "phase2/manifests"
    pool = pd.read_csv(plan / "pool_eligibility.csv",keep_default_na=False)
    sources,_ = validate_frozen_protocol(pool, project / "protocols")
    context = digest_value(dict(bundle_hashes=bundle_hashes,versions=versions(),root=str(root),threads=2,seed=42,pre_cropped=True))
    pointer = workspace / "active_scaling_run.json"
    saved = json.loads(pointer.read_text()) if pointer.exists() else {}
    if saved.get("context") == context:
        run=Path(saved["run"])
        if not run.resolve().is_relative_to(workspace / "runs") or not run.is_dir():
            raise ValueError("Invalid scaling run pointer")
    else:
        run=new_run(workspace / "runs",root,project)
        atomic_json(pointer,dict(context=context,run=str(run)))
    (run / "manifests").mkdir(exist_ok=True)
    for p in plan.iterdir():
        if p.is_file(): shutil.copyfile(p,run / "manifests" / p.name)
    for name in bundle_hashes:
        path=run / "source" / name
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(project / name,path)
    write_json(run / "run_context.json",dict(context=context,versions=versions(),licensing="Kaggle mirror license Unknown; informational only",pre_cropped=True,
        validation="570 frozen B sources / 855 original trials; no official evaluation scoring",
        uncertainty="Paired component bootstrap, 1000 draws, seed42. Conditional on fitted models; not training-seed uncertainty or biometric independence."))
    with ProgressMonitor("source verification",run / "execution_progress.csv"):
        verify_pool(root,pool,cache,prior_audit)
    completed=[]
    try:
        pending=[l for l in LEVELS if not checkpoint_valid(run / l,context,"scaling",l)]
        if pending:
            trace=pd.read_csv(plan / "historical_pair_trace.csv")
            with ProgressMonitor("frozen B trial preparation/cache",run / "execution_progress.csv"):
                frozen=frozen_pairs(root,cache,pool,sources,trace,context)
            val=absolute_trials(frozen,"holdout")
            for col in ("initial_path","retake_path"):
                val[col+"_sha256"]=val[col].map(file_digest)
                val[col]=val[col].map(lambda p:Path(p).relative_to(frozen).as_posix())
            val.to_csv(run / "frozen_validation_trials.csv",index=False)
        for level in LEVELS:
            out=run / level
            if checkpoint_valid(out,context,"scaling",level):
                completed.append(level)
                print("Reusing complete",level,flush=True)
                continue
            if out.exists():
                retained=run / "incomplete_attempts" / f"{level}_{uuid.uuid4().hex[:8]}"
                retained.parent.mkdir(exist_ok=True)
                out.rename(retained)
            out.mkdir()
            config=dict(level=level,context=context,output_dir=str(out),dataset_root=str(root),plan_dir=str(plan),
                        cache_dir=str(cache),frozen_pairs=str(frozen),final_evaluation=False)
            write_json(out / "configuration.json",config)
            env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8",MPLBACKEND="Agg")
            for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
                env[n]="2"
            with (out / "worker.log").open("w",encoding="utf-8") as log, ProgressMonitor(level,run / "execution_progress.csv",worker_log=out / "worker.log"):
                subprocess.run([sys.executable,"-B","-m","src.scaling_runtime","--worker-config",str(out / "configuration.json")],
                    cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            save_checkpoint(out,context,"scaling",level)
            completed.append(level)
            atomic_json(run / "progress.json",dict(completed=completed,total=4))
            aggregate_scaling(run)
            publish_results(run,zip_path)
    finally:
        aggregate_scaling(run)
        publish_results(run,zip_path)
    return run


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker-config",required=True)
    run_scaling_worker(parser.parse_args().worker_config)
