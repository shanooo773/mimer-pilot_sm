"""Separate Phase 3 CPU workflow using the frozen Phase 2 B2 protocol."""
from __future__ import annotations
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
from src.feature_comparison import CONFIGURATIONS, C_GRID, FeatureClassifier, descriptor
from src.features import detect_and_normalize_face, compute_quality_metrics
from src.model import LABEL_TO_INT
from src.evaluate import evaluate_paired, plot_comparison
from src.kaggle_baseline import new_run, write_json
from src.paired_baseline import (cv_membership, detailed_metrics, peak_memory, plot_confusions,
                                 validate_frozen_protocol)
from src.prepare_lcc_fasd import _degrade_image
from src.scaling_runtime import (absolute_trials, bootstrap_comparison, calibrate_cached, checked_image,
    digest_value, extra_pairs, finish_cache, frozen_pairs, jpeg_roundtrip, read_quality,
    verified_cache, verify_pool, versions)
from src.training_runtime import (ProgressMonitor, atomic_json, checkpoint_valid, file_digest,
                                  publish_results, save_checkpoint)

SUPPLIED_REFERENCE = dict(training_source_paths=3200, classifier_training_samples=1616,
    validation_source_paths=570, validation_trials=855, before_acer_pct=31.66,
    after_acer_pct=23.76, after_balanced_accuracy_pct=76.24, after_apcer_pct=34.59,
    after_bpcer_pct=12.94, approximate_retake_ms=9.52, approximate_model_kb=18.4)


def training_images(base_frame, selected, base, raw_root):
    """Exact Phase 2 sequence, including unused retake RNG draws and JPEG-95 roundtrip."""
    for row in base_frame.to_dict("records"):
        image = cv2.imread(row["initial_path"])
        if image is None:
            raise ValueError("Frozen B0 initial image unreadable")
        yield row, image
    lookup = selected.set_index("relative_path").to_dict("index")
    for path, row in base.set_index("relative_path").to_dict("index").items():
        lookup.setdefault(path, row)
    for row, rng in extra_pairs(selected, base):
        initial = checked_image(raw_root, dict(lookup[row["initial_source_path"]], relative_path=row["initial_source_path"]))
        retake = checked_image(raw_root, dict(lookup[row["retake_source_path"]], relative_path=row["retake_source_path"]))
        initial_out = _degrade_image(initial, row["condition"], rng)
        retake_condition = "normal_light" if row["condition"] == "normal_light" or rng.random() < .90 else row["condition"]
        _degrade_image(retake, retake_condition, rng)
        yield dict(row, retake_condition=retake_condition), jpeg_roundtrip(initial_out)


def feature_cache(folder, configuration, base_frame, selected, base, raw_root, signature,
                  expected_rows=1616):
    folder = Path(folder)
    if verified_cache(folder, signature):
        print("Reusing verified", configuration, "feature cache", flush=True)
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    dimension = CONFIGURATIONS[configuration]["dimensions"]
    matrix = np.lib.format.open_memmap(folder / "features.npy", mode="w+", dtype=np.float64,
                                      shape=(expected_rows, dimension))
    fit, qualities, pairs = [], [], []
    for number, (row, image) in enumerate(training_images(base_frame, selected, base, raw_root), 1):
        gray, _, _ = detect_and_normalize_face(image, pre_cropped=True)
        qualities.append(dict(condition=row["condition"], **compute_quality_metrics(gray)))
        if row["condition"] == "normal_light":
            vector = descriptor(image, configuration, gray)
            if vector.shape != (dimension,) or not np.isfinite(vector).all() or len(fit) >= expected_rows:
                raise ValueError("Feature contract differs from fixed protocol")
            matrix[len(fit)] = vector
            fit.append(dict(row))
        pairs.append({k:v for k,v in row.items() if not k.endswith("_path") or "source" in k})
        if number % 200 == 0:
            print(f"{configuration}: {number} training trials; RSS {peak_memory()['rss_bytes']/2**20:.0f} MiB", flush=True)
    if len(fit) != expected_rows:
        raise ValueError(f"Expected {expected_rows} normal samples; got {len(fit)}")
    matrix.flush()
    del matrix
    columns = ["subject_id","label","condition","trial_id","component_id","initial_source_path","retake_source_path"]
    pd.DataFrame(fit)[columns].to_csv(folder / "fit_rows.csv", index=False)
    pd.DataFrame(pairs).to_csv(folder / "training_pair_sources.csv", index=False)
    write_json(folder / "quality.json", qualities)
    finish_cache(folder, signature)
    return folder


def roc_analysis(trials, out):
    """Replay-positive decision scores; validation curves are descriptive, never selected thresholds."""
    import matplotlib.pyplot as plt
    rows, aucs = [], []
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for condition in ("normal_light","dim_light","mild_blur","overall"):
        part = trials if condition == "overall" else trials[trials.condition == condition]
        for method, score in (("Baseline (No Retake)","baseline_score_full_precision"),("One Optional Retake","retake_score_full_precision")):
            y = (part.ground_truth == "replay").astype(int)
            fpr, tpr, thresholds = roc_curve(y, part[score], drop_intermediate=False)
            aucs.append(dict(condition=condition,method=method,auc=roc_auc_score(y,part[score])))
            rows.extend(dict(condition=condition,method=method,threshold=float(t),
                             bpcer_pct=100*f, apcer_pct=100*(1-r),tpr=float(r),fpr=float(f),
                             threshold_selected=False) for f,r,t in zip(fpr,tpr,thresholds))
            if condition == "overall":
                axes[0].plot(fpr,tpr,label=method)
                axes[1].plot(100*fpr,100*(1-tpr),label=method)
    axes[0].set(xlabel="BPCER / false positive rate",ylabel="Spoof detection true positive rate",title="ROC (replay positive)")
    axes[1].set(xlabel="BPCER (%)",ylabel="APCER (%)",title="Descriptive threshold trade-off")
    for ax in axes:
        ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(out)/"roc_tradeoff_plot.png",dpi=125); plt.close(fig)
    pd.DataFrame(rows).to_csv(Path(out)/"roc_tradeoffs.csv",index=False)
    pd.DataFrame(aucs).to_csv(Path(out)/"auc.csv",index=False)


def worker(config_path, expected_counts=(3200,1616,855)):
    config = json.loads(Path(config_path).read_text())
    configuration = config["configuration"]
    if configuration not in CONFIGURATIONS or config.get("final_evaluation",False):
        raise ValueError("Only F0-F3 frozen internal validation is supported")
    cv2.setNumThreads(2)
    out, plan = Path(config["output_dir"]), Path(config["plan_dir"])
    started = time.perf_counter()
    selected = pd.read_csv(plan/"B2_training_sources.csv",keep_default_na=False)
    base = pd.read_csv(plan/"B0_training_sources.csv",keep_default_na=False)
    training = absolute_trials(config["frozen_pairs"],"training")
    validation = absolute_trials(config["frozen_pairs"],"holdout")
    if len(selected) != expected_counts[0] or len(validation) != expected_counts[2]:
        raise ValueError("Frozen B2 source/validation counts differ")
    key = digest_value(dict(context=config["context"], configuration=configuration,
                            manifest=file_digest(plan/"B2_training_sources.csv")))
    folder = Path(config["cache_dir"])/"features"/key
    with ProgressMonitor(configuration+" features",out/"execution_progress.csv"):
        feature_cache(folder,configuration,training,selected,base,config["dataset_root"],key,expected_rows=expected_counts[1])
    preparation_s = time.perf_counter()-started
    fit = pd.read_csv(folder/"fit_rows.csv")
    if set(fit.component_id) & set(validation.component_id):
        raise ValueError("Validation component entered training")
    if not set(fit.initial_source_path).issubset(set(selected.relative_path)):
        raise ValueError("Source outside B2 entered classifier fitting")
    quality = read_quality(folder)
    brightness, sharpness = calibrate_cached(quality)
    write_json(out/"calibration.json",dict(brightness=brightness,sharpness=sharpness,
        training_initial_frames=len(quality),validation_used=False,source="All B2 training initial conditions, original percentile formula"))
    folds, groups = cv_membership(fit,"B")
    folds.to_csv(out/"inner_cv_membership.csv",index=False)
    X = np.load(folder/"features.npy",mmap_mode="r",allow_pickle=False)
    y = np.asarray([LABEL_TO_INT[label] for label in fit.label])
    model = FeatureClassifier(configuration,brightness_threshold=brightness,sharpness_threshold=sharpness)
    begin = time.perf_counter()
    with ProgressMonitor(configuration+" SVM CV/refit",out/"execution_progress.csv"):
        model.fit_cv(X,y,groups,c_grid=C_GRID)
    fit_s = time.perf_counter()-begin
    feature_bytes = X.nbytes
    del X, y, groups, quality
    gc.collect()
    # Save before evaluation so transient timing records are not serialized into model size.
    model.save(str(out/"replay_svm.joblib"))
    with ProgressMonitor(configuration+" evaluation",out/"execution_progress.csv"):
        trials, summary = evaluate_paired(model,validation,brightness_threshold=brightness,sharpness_threshold=sharpness)
    trials["component_id"] = validation.component_id.to_numpy()
    trials["baseline_score_full_precision"] = [r["score"] for r in model.timings[::2]]
    trials["retake_score_full_precision"] = [r["score"] for r in model.timings[1::2]]
    trials.to_csv(out/"trial_decisions.csv",index=False)
    summary.to_csv(out/"metrics_summary.csv",index=False)
    metrics = detailed_metrics(trials)
    metrics.to_csv(out/"metrics_detailed.csv",index=False)
    metrics[["condition","method","tn_live_correct","fp_live_rejected","fn_spoof_accepted","tp_spoof_rejected"]].to_csv(out/"confusion_matrices.csv",index=False)
    plot_confusions(metrics,out/"confusion_matrices_plot.png")
    plot_comparison(summary,str(out/"comparison_plot.png"))
    timing = pd.DataFrame(model.timings)
    if len(timing) != 2*len(validation):
        raise ValueError("Inference timing records differ from validation trials")
    timing["condition"] = np.repeat(validation.condition.to_numpy(),2)
    timing.to_csv(out/"latency_trials.csv",index=False)
    latency = []
    for condition in ("normal_light","dim_light","mild_blur","overall"):
        part = timing if condition == "overall" else timing[timing.condition == condition]
        for method, group in part.groupby("method",sort=False):
            for scope in ("feature_ms","classifier_ms","complete_ms"):
                latency.append(dict(condition=condition,method=method,scope=scope,mean_ms=group[scope].mean(),
                                    median_ms=group[scope].median(),p95_ms=group[scope].quantile(.95)))
    pd.DataFrame(latency).to_csv(out/"latency_summary.csv",index=False)
    roc_analysis(trials,out)
    pairs = pd.read_csv(folder/"training_pair_sources.csv")
    if set(pairs.initial_source_path)|set(pairs.retake_source_path) != set(selected.relative_path):
        raise ValueError("B2 source pairing coverage differs")
    shutil.copyfile(folder/"training_pair_sources.csv",out/"training_pair_sources.csv")
    resources = dict(configuration=configuration,dimensions=CONFIGURATIONS[configuration]["dimensions"],
        source_images=len(selected),classifier_training_samples=len(fit),identity_components=selected.component_id.nunique(),
        classifier_training_components=fit.component_id.nunique(),feature_matrix_bytes=feature_bytes,
        training_duration_seconds=fit_s,preparation_and_cache_seconds=preparation_s,
        worker_wall_seconds=time.perf_counter()-started,selected_c=float(model.c_value),
        model_size_bytes=(out/"replay_svm.joblib").stat().st_size,memory=peak_memory(),
        cpu_threads=2,pre_cropped=True,official_evaluation=False,
        latency_scope="No disk I/O or warmup; feature=descriptor only; classifier=scaler+decision_function+predict; complete=preprocessing+quality+descriptor+classifier; retake includes initial quality and selected final frame, not acquisition delay")
    write_json(out/"resources.json",resources)
    return resources


def fairness_check(reference, current):
    """Descriptors may differ; source pairing, group folds and quality thresholds may not."""
    for name in ("training_pair_sources.csv","inner_cv_membership.csv","calibration.json"):
        if file_digest(Path(reference)/name) != file_digest(Path(current)/name):
            raise ValueError("Feature protocol differs from F0: "+name)


def reference_check(run, phase2_dir=None):
    """Never mistake user-supplied rounded values for saved experimental evidence."""
    run = Path(run)
    result = dict(supplied_reference=SUPPLIED_REFERENCE, saved_phase2_verified=False,
                  status="saved_results_unavailable", interpretation="Provisional; no superiority claims until saved B2 reproduction is verified")
    metrics = pd.read_csv(run/"F0/metrics_detailed.csv")
    observed = {}
    for method, prefix in (("Baseline (No Retake)","before"),("One Optional Retake","after")):
        row = metrics[(metrics.condition=="overall") & (metrics.method==method)].iloc[0]
        for metric in ("acer_pct","balanced_accuracy_pct","apcer_pct","bpcer_pct"):
            observed[prefix+"_"+metric] = float(row[metric])
    result["observed_f0"] = observed
    result["matches_supplied_rounded_metrics"] = all(abs(observed[k]-v)<=.011 for k,v in SUPPLIED_REFERENCE.items() if k in observed)
    if phase2_dir:
        folder = Path(phase2_dir)
        if (folder/"B2").is_dir(): folder = folder/"B2"
        result["saved_phase2_path"] = str(folder)
        mismatches, evidence = [], {}
        saved_metrics = folder/"metrics_detailed.csv"
        if saved_metrics.is_file():
            old = pd.read_csv(saved_metrics).sort_values(["condition","method"]).reset_index(drop=True)
            current = metrics.sort_values(["condition","method"]).reset_index(drop=True)
            columns = ["condition","method","n_trials","tn_live_correct","fp_live_rejected","fn_spoof_accepted","tp_spoof_rejected"]
            if old[columns].to_dict("records") != current[columns].to_dict("records"):
                mismatches.append("Saved B2 condition-wise confusion counts differ")
            evidence["metrics_detailed.csv"] = file_digest(saved_metrics)
            result["saved_b2_overall_metrics"] = old[old.condition=="overall"].to_dict("records")
        else:
            result["missing_evidence"] = "Extracted Phase 2 run with B2/metrics_detailed.csv is required to verify saved B2"
        saved_trials = folder/"trial_decisions.csv"
        if saved_trials.is_file():
            old = pd.read_csv(saved_trials)
            current = pd.read_csv(run/"F0/trial_decisions.csv")
            columns = ["subject_id","condition","trial_id","ground_truth","baseline_pred","retake_pred","retake_triggered","component_id"]
            if old[columns].to_dict("records") != current[columns].to_dict("records"):
                mismatches.append("Saved B2 per-trial order, predictions or retakes differ")
            evidence["trial_decisions.csv"] = file_digest(saved_trials)
        for name in ("inner_cv_membership.csv","calibration.json","training_pair_sources.csv"):
            path = folder/name
            if path.is_file():
                evidence[name] = file_digest(path)
                if path.suffix == ".csv":
                    # Ignore platform line endings, retain all logical rows and ordering.
                    same = pd.read_csv(path).to_dict("records") == pd.read_csv(run/"F0"/name).to_dict("records")
                else:
                    old = json.loads(path.read_text()); new = json.loads((run/"F0"/name).read_text())
                    same = all(old.get(k)==new.get(k) for k in ("brightness","sharpness"))
                if not same: mismatches.append("Saved B2 "+name+" differs")
        result.update(evidence_sha256=evidence,mismatches=mismatches)
        saved_resources = folder/"resources.json"
        if saved_resources.is_file():
            resource = json.loads(saved_resources.read_text())
            evidence["resources.json"] = file_digest(saved_resources)
            result["saved_b2_resources"] = resource
            if "model_size_bytes" in resource:
                result["saved_b2_model_size"] = dict(bytes=resource["model_size_bytes"],
                    decimal_kb=resource["model_size_bytes"]/1000,kib=resource["model_size_bytes"]/1024,
                    note="Supplied approximately 18.4 KB has unspecified units; no exact size reproduction requirement")
        result["verification_scope"] = "Condition-wise confusion counts" + (" and per-trial predictions/retakes/order" if saved_trials.is_file() else "; per-trial saved evidence unavailable")
        if saved_metrics.is_file():
            result.update(saved_phase2_verified=not mismatches,status="mismatch" if mismatches else "reproduced_saved_B2",
                          interpretation="Investigate differences before comparisons" if mismatches else "Saved B2 classification reproduced; compare APCER, BPCER, ACER, resources and paired intervals jointly")
    write_json(run/"F0_reproduction_report.json",result)
    return result


def aggregate(run):
    import matplotlib.pyplot as plt
    run = Path(run)
    context = json.loads((run/"run_context.json").read_text())["context"]
    metrics, resources, latencies, aucs, decisions = [], [], [], [], {}
    for name in CONFIGURATIONS:
        folder = run/name
        if not checkpoint_valid(folder,context,"features",name): continue
        for destination, filename in ((metrics,"metrics_detailed.csv"),(latencies,"latency_summary.csv"),(aucs,"auc.csv")):
            frame = pd.read_csv(folder/filename); frame.insert(0,"configuration",name); destination.append(frame)
        resource = json.loads((folder/"resources.json").read_text())
        resource["peak_rss_bytes"] = resource.pop("memory")["peak_rss_bytes"]
        resources.append(resource)
        decisions[name] = pd.read_csv(folder/"trial_decisions.csv")
    if not metrics: return
    combined = pd.concat(metrics,ignore_index=True); combined.to_csv(run/"feature_metrics_comparison.csv",index=False)
    resource_frame = pd.DataFrame(resources); resource_frame.to_csv(run/"feature_resources_comparison.csv",index=False)
    latency = pd.concat(latencies,ignore_index=True); latency.to_csv(run/"feature_latency_comparison.csv",index=False)
    pd.concat(aucs,ignore_index=True).to_csv(run/"feature_auc_comparison.csv",index=False)
    # Existing tested paired cluster bootstrap; rename keys only, not observations or weights.
    mapped = {"B0" if k=="F0" else k:v for k,v in decisions.items()}
    intervals, differences = bootstrap_comparison(mapped)
    for frame, filename in ((intervals,"component_bootstrap.csv"),(differences,"paired_component_uncertainty_vs_F0.csv")):
        frame.replace({"B0":"F0"}).rename(columns={"level":"configuration"}).to_csv(run/filename,index=False)
    for category, columns in (("performance",("acer_pct","balanced_accuracy_pct")),("security_errors",("apcer_pct","bpcer_pct"))):
        fig,axes = plt.subplots(2,4,figsize=(16,7))
        for col,condition in enumerate(("normal_light","dim_light","mild_blur","overall")):
            for row,metric in enumerate(columns):
                ax = axes[row,col]
                for method, part in combined[combined.condition==condition].groupby("method",sort=False):
                    ax.plot(part.configuration,part[metric],marker="o",label=method)
                ax.set(title=condition,ylabel=metric); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(run/(category+"_comparison_plot.png"),dpi=125); plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    for method,group in latency[(latency.condition=="overall") & (latency.scope=="complete_ms")].groupby("method"):
        axes[0].plot(group.configuration,group.mean_ms,marker="o",label=method)
    axes[0].set(ylabel="Complete latency (ms)"); axes[0].legend(fontsize=7)
    axes[1].bar(resource_frame.configuration,resource_frame.model_size_bytes/1024); axes[1].set(ylabel="Serialized model (KiB)")
    axes[2].bar(resource_frame.configuration,resource_frame.training_duration_seconds); axes[2].set(ylabel="CV + refit (seconds)")
    fig.tight_layout(); fig.savefig(run/"resources_comparison_plot.png",dpi=125); plt.close(fig)
    report_path = run/"F0_reproduction_report.json"
    reproduction = json.loads(report_path.read_text()) if report_path.exists() else {"status":"pending"}
    text = "# Phase 3 feature comparison\n\nF0 reproduction: **"+reproduction["status"]+"**.\n\n"
    text += "Frozen B2: 3,200 source paths, 1,616 normal training rows; 570 validation source paths, 855 trials. Same folds, C grid, original grayscale quality calibration and retake policy. No official evaluation scoring.\n\n"
    text += "Results are exploratory development comparisons: B2 was chosen using earlier development results. No independent test claim or verified biometric subject independence. Validation ROC/trade-offs are descriptive; the SVM threshold remains zero.\n\n"
    text += "Compare APCER and BPCER jointly with ACER, paired component intervals and resource costs. This report does not automatically declare a winner. Bootstrap: 1,000 paired component resamples, seed42, conditional on fitted models; excludes training-seed uncertainty.\n\n"
    text += "Latency excludes disk I/O and physical acquisition delay; no warmup. Instrumentation adds small overhead versus Phase 2. Fresh-process peak RAM includes feature preparation, solver and plotting; model size includes configuration metadata. Kaggle mirror license remains Unknown (informational).\n\n"
    text += "Completed configurations: "+", ".join(decisions)+". See feature_metrics_comparison.csv, feature_resources_comparison.csv, feature_latency_comparison.csv, feature_auc_comparison.csv and per-configuration artifacts for exact values.\n"
    (run/"EXPERIMENT_REPORT.md").write_text(text,encoding="utf-8")


def discover_phase2(explicit=None):
    if explicit:
        return Path(explicit)
    candidates = list(Path("/kaggle/working/ipa_data_scaling/runs").glob("*/B2/metrics_detailed.csv"))
    if Path("/kaggle/input").is_dir():
        candidates += list(Path("/kaggle/input").glob("**/B2/metrics_detailed.csv"))
    # Multiple saved runs are ambiguous; don't silently select by performance or timestamp.
    return candidates[0].parent if len(candidates)==1 else None


def import_pool_receipt(cache, candidates):
    """Copy a prior receipt only; verify_pool still checks root, fingerprint and file state."""
    target = Path(cache)/"verified_pool.json"
    if target.exists(): return
    for folder in candidates:
        if folder is None: continue
        prior = Path(folder)/"verified_pool.json"
        if prior.is_file():
            try:
                record = json.loads(prior.read_text())
                if not {"root","fingerprint","files"} <= set(record): continue
            except (OSError,ValueError,TypeError):
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(target,record)
            print("Imported prior pool receipt for state verification:",prior,flush=True)
            return


def run_features(root, project, workspace, cache, prior_audit, bundle_hashes, zip_path, phase2_dir=None):
    root, project, workspace, cache = (Path(p).resolve() for p in (root,project,workspace,cache))
    for protected in (root,project,Path("/kaggle/input").resolve()):
        if workspace.is_relative_to(protected) or protected.is_relative_to(workspace):
            # Bundled source is deliberately restored under the workspace.
            if protected == project and project.is_relative_to(workspace): continue
            raise ValueError("Feature workspace overlaps protected inputs")
    if cache.is_relative_to(root) or root.is_relative_to(cache):
        raise ValueError("Feature cache overlaps raw dataset")
    if Path("/kaggle/input").is_dir() and not workspace.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Kaggle outputs must stay in /kaggle/working")
    phase2_dir = discover_phase2(phase2_dir)
    evidence = {str(p.relative_to(phase2_dir)):file_digest(p) for p in sorted(Path(phase2_dir).rglob("*"))
                if p.is_file() and p.suffix in (".csv",".json")} if phase2_dir and Path(phase2_dir).is_dir() else {}
    plan = project/"phase2/manifests"
    pool = pd.read_csv(plan/"pool_eligibility.csv",keep_default_na=False)
    sources,_ = validate_frozen_protocol(pool,project/"protocols")
    context = digest_value(dict(bundle_hashes=bundle_hashes,versions=versions(),root=str(root),threads=2,
                                seed=42,reference_evidence=evidence))
    workspace.mkdir(parents=True,exist_ok=True)
    pointer = workspace/"active_feature_run.json"
    saved = json.loads(pointer.read_text()) if pointer.exists() else {}
    if saved.get("context")==context:
        run = Path(saved["run"])
        if not run.resolve().is_relative_to(workspace/"runs") or not run.is_dir():
            raise ValueError("Invalid feature run pointer")
    else:
        run = new_run(workspace/"runs",root,project)
        atomic_json(pointer,dict(context=context,run=str(run)))
    for name in bundle_hashes:
        target = run/"source"/name; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(project/name,target)
    (run/"manifests").mkdir(exist_ok=True)
    for name in ("B2_training_sources.csv","frozen_validation_sources.csv","frozen_validation_trials.csv"):
        shutil.copyfile(plan/name,run/"manifests"/name)
    write_json(run/"feature_configurations.json",dict(configurations=CONFIGURATIONS,c_grid=C_GRID,
        pre_cropped=True,cpu_threads=2,seed=42,scaler="StandardScaler fit inside each training CV fold and final outer training only"))
    write_json(run/"run_context.json",dict(context=context,versions=versions(),licensing="Mirror license Unknown; informational only",
        final_evaluation=False,phase2_reference=str(phase2_dir) if phase2_dir else None,reference_evidence=evidence))
    try:
        pending = [name for name in CONFIGURATIONS if not checkpoint_valid(run/name,context,"features",name)]
        if pending:
            with ProgressMonitor("source verification",run/"execution_progress.csv"):
                import_pool_receipt(cache,(prior_audit,Path("/kaggle/working/ipa_data_scaling/cache")))
                verify_pool(root,pool,cache,prior_audit)
            trace = pd.read_csv(plan/"historical_pair_trace.csv")
            # Stable pair cache key independent of feature or reference choices.
            pair_key = digest_value(dict(protocol=file_digest(project/"protocols/lcc_baseline_v1_sources.csv"),
                trace=file_digest(plan/"historical_pair_trace.csv"),versions=versions(),root=str(root)))
            with ProgressMonitor("frozen B paired images",run/"execution_progress.csv"):
                frozen = frozen_pairs(root,cache,pool,sources,trace,pair_key)
            validation = absolute_trials(frozen,"holdout")
            for column in ("initial_path","retake_path"):
                validation[column+"_sha256"] = validation[column].map(file_digest)
                validation[column] = validation[column].map(lambda p:Path(p).relative_to(frozen).as_posix())
            validation.to_csv(run/"frozen_validation_image_hashes.csv",index=False)
        completed = []
        for name in CONFIGURATIONS:
            out = run/name
            if not checkpoint_valid(out,context,"features",name):
                if out.exists():
                    retained = run/"incomplete_attempts"/(name+"_"+uuid.uuid4().hex[:8]); retained.parent.mkdir(exist_ok=True)
                    out.rename(retained)
                out.mkdir()
                config = dict(configuration=name,context=context,output_dir=str(out),plan_dir=str(plan),
                              dataset_root=str(root),cache_dir=str(cache),frozen_pairs=str(frozen),final_evaluation=False)
                write_json(out/"configuration.json",config)
                env = dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8",MPLBACKEND="Agg")
                for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
                    env[variable]="2"
                with (out/"worker.log").open("w",encoding="utf-8") as log, ProgressMonitor(name,run/"execution_progress.csv",worker_log=out/"worker.log"):
                    subprocess.run([sys.executable,"-B","-m","src.feature_runtime","--worker-config",str(out/"configuration.json")],
                        cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                if name != "F0": fairness_check(run/"F0",out)
                save_checkpoint(out,context,"features",name)
            else:
                print("Reusing completed",name,flush=True)
            completed.append(name)
            if name=="F0":
                check = reference_check(run,phase2_dir)
                if check["status"]=="mismatch" or not check["matches_supplied_rounded_metrics"]:
                    write_json(run/"reproduction_discrepancy.json",dict(reason="F0 differs from saved B2 or supplied rounded reference. Inspect manifests, pairing, calibration, CV, environment and per-trial predictions before interpreting F1-F3."))
                    raise RuntimeError("F0 reproduction discrepancy; report exported before further feature comparisons")
            atomic_json(run/"progress.json",dict(completed=completed,total=4))
            aggregate(run); publish_results(run,zip_path)
    finally:
        aggregate(run); publish_results(run,zip_path)
    return run


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--worker-config",required=True)
    worker(parser.parse_args().worker_config)
