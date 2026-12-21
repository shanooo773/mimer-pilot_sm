"""Read an exported audit ZIP; write metadata-only tracing reports. No training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.dataset_audit import classify_duplicates
from src.historical_trace import (read_audit_archive, trace_historical_selection,
                                  duplicate_impact, propose_internal_partition)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def run(results_zip, output_dir):
    out = Path(output_dir).resolve()
    for protected in (ROOT / "outputs", ROOT / "data", ROOT / "data_lcc", ROOT / "LCC-FASD", ROOT / "src"):
        if out.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(out):
            raise ValueError(f"Report destination overlaps protected path: {protected}")
    out.mkdir(parents=True, exist_ok=False)
    index, old, input_evidence, raw_inventory, raw_report = read_audit_archive(results_zip)
    # Preserve the original evidence byte-for-byte. Metadata only, no image contents.
    (out / "original_integrity_report.json").write_bytes(raw_report)
    (out / "original_dataset_inventory.csv").write_bytes(raw_inventory)
    save_json(out / "input_evidence.json", input_evidence)
    classification = classify_duplicates(index)
    new = dict(old)
    new.update(classification)
    new["reclassification_note"] = "Derived solely from the supplied inventory; no images redecoded locally. Original report retained separately."
    save_json(out / "reclassified_integrity_report.json", new)
    print("Reclassified duplicate groups; tracing original RNG schedule from dimensions...", flush=True)
    manifest, selected, pool = trace_historical_selection(index)
    manifest.to_csv(out / "historical_pair_source_manifest.csv", index=False)
    selected.to_csv(out / "historical_selected_sources.csv", index=False)
    pool.to_csv(out / "historical_pool_roles.csv", index=False)
    groups, impact = duplicate_impact(index, selected, pool, classification)
    save_json(out / "duplicate_impact.json", dict(summary=impact, groups=groups))
    duplicate_members = []
    for group in groups:
        for member in group["members"]:
            duplicate_members.append(dict(member, pixels_sha256=group["pixels_sha256"],
                selected=member["relative_path"] in set(selected.relative_path),
                label_conflict=group["label_conflict"], known_id_disagreement=group["known_id_disagreement"],
                missing_identity=group["missing_identity"], cross_split=group["cross_split"]))
    pd.DataFrame(duplicate_members).to_csv(out / "duplicate_members_reclassified.csv", index=False)
    mapping, proposal_pairs, proposal = propose_internal_partition(pool, selected, manifest)
    mapping.to_csv(out / "proposed_pool_components.csv", index=False)
    proposal_pairs.to_csv(out / "proposed_pair_partition.csv", index=False)
    save_json(out / "proposed_partition_summary.json", proposal)
    historical_evidence = {}
    for experiment in ("lcc_fasd", "lcc_fasd_clean_train", "lcc_fasd_image"):
        saved = pd.read_csv(ROOT / "outputs" / experiment / "trial_decisions.csv").rename(columns={"ground_truth": "label"})
        keys = ["subject_id", "condition", "trial_id", "label"]
        reconstructed = manifest[manifest.historical_partition == "holdout"][keys].reset_index(drop=True)
        matches = reconstructed.equals(saved[keys])
        if not matches:
            raise ValueError(f"Reconstructed holdout keys differ from {experiment}")
        import joblib
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = joblib.load(ROOT / "outputs" / experiment / "replay_svm.joblib")
        fit_count = int(model.pipeline.named_steps["scaler"].n_samples_seen_)
        count = int(manifest.normal_only_fit.sum() if experiment == "lcc_fasd_clean_train" else manifest.all_condition_fit.sum())
        if fit_count != count:
            raise ValueError(f"Training row count differs from saved scaler: {experiment}")
        historical_evidence[experiment] = dict(holdout_keys_match=matches, holdout_rows=len(saved),
            fitted_rows=fit_count, target_size=list(model.target_size), lbp_mode=model.lbp_mode, c_value=model.c_value,
            warnings=sorted(set(str(w.message) for w in caught)))
    evaluation = index[index.split == "evaluation"]
    summary = dict(seed=42, max_pairs_per_condition=3, numpy_version=np.__version__,
        trace_method="Original pair sampler and RNG draw schedule replayed using audited dimensions; no pixels loaded.",
        reconstruction_limits=["Candidate reconstruction, not a recovered original preparation manifest.",
            "All saved holdout keys and scaler fitting counts match; source orientation/transform parameters require a Kaggle image-level check.",
            "Historical NumPy/OpenCV versions and original generated JPEG bytes are unavailable."],
        selected_sources=len(selected), selected_unique_pixel_hashes=int(selected.pixels_sha256.nunique()),
        pool_sources=len(pool), pool_filename_ids=int(pool.subject_id.nunique()),
        paired_trials=len(manifest), generated_jpeg_files=2*len(manifest),
        selected_source_split_counts={f"{s}/{c}":int(n) for (s,c), n in selected.groupby(["split", "label"]).size().items()},
        historical_partitions={role: dict(filename_ids=int(selected.loc[selected.historical_partition == role, "subject_id"].nunique()),
            selected_sources=int((selected.historical_partition == role).sum()),
            paired_trials=int((manifest.historical_partition == role).sum()),
            prepared_jpeg_files=int(2*(manifest.historical_partition == role).sum()),
            unique_initial_source_paths=int(selected.loc[(selected.historical_partition == role) & (selected.initial_uses > 0), "relative_path"].nunique()),
            selected_real=int(((selected.historical_partition == role) & (selected.label == "real")).sum()),
            selected_spoof=int(((selected.historical_partition == role) & (selected.label == "spoof")).sum())) for role in ("training", "holdout")},
        fit_rows=dict(all_conditions=int(manifest.all_condition_fit.sum()), normal_only=int(manifest.normal_only_fit.sum())),
        retake_conditions=manifest.groupby(["condition", "retake_condition"]).size().rename_axis(["initial", "retake"]).to_dict().__repr__(),
        evaluation=dict(images=len(evaluation), subject_ids_recovered=0,
            all_names_match_class_counter=bool(all(Path(r.relative_path).stem.startswith(r.label+"_") and Path(r.relative_path).stem[len(r.label)+1:].isdigit() for r in evaluation.itertuples())),
            inference_performed=False, used_for_internal_grouping=False),
        duplicate_impact=impact, historical_evidence=historical_evidence,
        proposed_partition=proposal,
        permission_status="UNRESOLVED. No training performed; confirmation and evidence remain required.")
    save_json(out / "historical_trace_summary.json", summary)
    report = f"""# Historical source-selection investigation

This is metadata-only analysis of the exported Kaggle audit. No image was downloaded,
modified or generated; no model was fitted or evaluated. Historical files are untouched.

## Historical reconstruction

- Selected source paths: **{len(selected)}**; unique decoded-pixel hashes: **{selected.pixels_sha256.nunique()}**.
- Filename-ID groups: **{pool.subject_id.nunique()}**; pool files: **{len(pool)}**.
- Paired trials: **{len(manifest)}**; implied prepared JPEGs: **{2*len(manifest)}**.
- All three saved holdout trial-key sets and scaler fitting counts match.
- Trace replays the original sampler and transformation RNG schedule using recorded dimensions.
  It records source roles and transform parameters without reading pixels. Image-level verification
  of those candidate parameters must run later in Kaggle; exact historical JPEG reproduction is unproven.

## Reclassified duplicates

- Exact-pixel duplicate groups: **{impact['total_groups']}**.
- Actual class-label conflict groups: **{impact['label_conflict_groups']}**.
- Known filename-ID disagreement groups: **{impact['known_id_disagreement_groups']}**.
- Groups involving missing IDs: **{impact['missing_identity_groups']}**.
- Groups touching a selected source: **{impact['groups_touching_selected']}**.
- Groups with multiple selected members: **{impact['groups_with_multiple_selected']}**.
- Selected exact-duplicate crossings of historical training/holdout: **{impact['groups_crossing_selected_internal_boundary']}**.
- Full-pool exact-duplicate crossings under historical ID assignments: **{impact['groups_crossing_full_pool_historical_boundary']}**.
- Selected sources duplicated in official evaluation: **{impact['selected_evaluation_overlap_groups']}**
  ({impact['training_selected_evaluation_overlap_sources']} training-preparation sources,
  {impact['holdout_selected_evaluation_overlap_sources']} historical holdout-preparation sources).

Missing IDs are unknown, not conflicting identities. These flags are nonexclusive.
The original report and inventory are retained byte-for-byte alongside the reclassification.

## Proposed corrected internal grouping — not activated

Build transitive components from equal known filename IDs OR equal decoded-pixel hashes,
using only training/development. The full pool gives **{proposal['components']}** components.
Merge these filename-ID sets conservatively: `{proposal['merged_filename_id_components']}`.
This links evidence between IDs without claiming verified real-world identity.

Keep the historical 1,370-path selection unchanged. Preserve historical assignments wherever
possible. For components crossing the historical boundary, minimize moved selected paths,
then deviation from 40% validation components, with a deterministic lexical tie-break.
This proposal moves **{proposal['moved_selected_paths']}** selected paths from
`{proposal['moved_filename_ids']}` and **{proposal['moved_pairs']}** paired trials.

```json
{json.dumps(proposal['partitions'], indent=2)}
```

No proposed boundary crosses component IDs, known filename IDs, or selected exact-pixel hashes.
Do not call this proven subject independence: unknown aliases, near-duplicate frames and shared
recording/device sessions remain unresolved. Retain the historical split separately for comparison.
Within-component duplicate weighting has not been changed. More source utilization remains a
separate future experiment; no classifier, feature extraction or retake algorithm changed.

## Official evaluation and permissions

Evaluation filenames are class counters, not verified subject identities. Evaluation is excluded
from internal components, pair creation, fitting, calibration, feature selection and model selection.
Its overlap annotations do not affect the proposed internal assignment. The raw official split is
preserved, but it cannot currently be claimed to be a duplicate-free independent benchmark.

Usage permission remains unresolved. No training is authorized by this report. The notebook
permission confirmation/evidence checks and disabled training/evaluation defaults remain intact.

## Files

- `historical_pair_source_manifest.csv`: original source roles, transforms, output names and historical partitions.
- `historical_selected_sources.csv`: the 1,370 source paths, hashes, dimensions and role/fit usage counts.
- `duplicate_impact.json`: complete duplicate classification and selected/pool overlap evidence.
- `proposed_pool_components.csv`, `proposed_pair_partition.csv`: review-only partition proposals.
- `historical_trace_summary.json`: machine-readable findings and saved-artifact validation.
- `input_evidence.json`: archive/input hashes and archive verification count.
"""
    (out / "INVESTIGATION_REPORT.md").write_text(report, encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()}
    save_json(out / "report_sha256.json", hashes)
    print(json.dumps({k: summary[k] for k in ("selected_sources", "selected_unique_pixel_hashes", "historical_partitions", "duplicate_impact", "proposed_partition")}, indent=2))
    print(f"Reports: {out}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "kaggle_runs" / ("historical_trace_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
    args = parser.parse_args()
    run(args.results_zip, args.output_dir)
