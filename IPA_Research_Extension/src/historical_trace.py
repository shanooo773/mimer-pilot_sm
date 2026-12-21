"""Metadata-only historical tracing and partition proposals. Never fits a model."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import io
import itertools
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.dataset_audit import classify_duplicates
from src.prepare_lcc_fasd import CONDITIONS, ID_PATTERN, _sample_distinct_pairs

POOL_SPLITS = ("training", "development")


def read_audit_archive(path):
    """Read only CSV/JSON metadata; do not extract or execute archived source."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        def read_unique(suffix):
            matches = [n for n in archive.namelist() if n == suffix or n.endswith("/" + suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one {suffix}; found {len(matches)}")
            name = matches[0]
            if archive.getinfo(name).file_size > 32 * 1024 * 1024:
                raise ValueError("Unexpected metadata member size")
            return archive.read(name)

        raw_inventory = read_unique("dataset_inventory.csv")
        raw_report = read_unique("integrity_report.json")
        checks = json.loads(read_unique("artifact_sha256.json"))
        verified = 0
        for name, expected in checks.items():
            if archive.getinfo(name).file_size > 32 * 1024 * 1024:
                raise ValueError("Unexpected archived artifact size")
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Archive artifact checksum mismatch: {name}")
            verified += 1
    inventory = pd.read_csv(io.BytesIO(raw_inventory), keep_default_na=False)
    report = json.loads(raw_report)
    validate_inventory(inventory)
    counts = {s: {c: int(((inventory.split == s) & (inventory.label == c)).sum()) for c in ("real", "spoof")}
              for s in ("training", "development", "evaluation")}
    if counts != report["counts"] or len(inventory) != report["total_images"]:
        raise ValueError("Inventory and original report counts disagree")
    if int(inventory.bytes.sum()) != report["bytes"]:
        raise ValueError("Inventory and original report byte sizes disagree")
    evidence = dict(archive_path=str(path.resolve()), archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    inventory_sha256=hashlib.sha256(raw_inventory).hexdigest(),
                    original_report_sha256=hashlib.sha256(raw_report).hexdigest(), verified_artifact_checksums=verified,
                    note="Checksums establish internal archive consistency, not official dataset provenance.")
    return inventory, report, evidence, raw_inventory, raw_report


def validate_inventory(index):
    required = {"split", "label", "subject_id", "relative_path", "bytes", "sha256", "pixels_sha256", "readable", "height", "width"}
    if not required <= set(index.columns) or index.relative_path.duplicated().any():
        raise ValueError("Invalid inventory columns or duplicate paths")
    for row in index.itertuples(index=False):
        path = PurePosixPath(row.relative_path)
        if (path.is_absolute() or len(path.parts) != 3 or ".." in path.parts
                or row.split not in (*POOL_SPLITS, "evaluation") or row.label not in ("real", "spoof")
                or path.parts[:2] != (f"LCC_FASD_{row.split}", row.label)):
            raise ValueError(f"Invalid inventory path or class: {row.relative_path}")
        for digest in (row.sha256, row.pixels_sha256):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid hash: {row.relative_path}")
        if str(row.readable).lower() != "true" or min(int(row.height), int(row.width), int(row.bytes)) <= 0:
            raise ValueError(f"Unreadable image or missing dimensions: {row.relative_path}")
        match = ID_PATTERN.search(path.name)
        parsed = f"lcc_{int(match.group(1)[2:]):03d}" if match else ""
        if row.subject_id != parsed:
            raise ValueError(f"Inventory/parser disagreement: {row.relative_path}")


def _trace_degradation(condition, row, rng):
    """Consume the original RNG draws without loading pixels or allocating full images.

    Normal noise draw count depends on shape, not pixel values. Chunked draws are
    tested against the original preparation function; the NumPy version is recorded.
    """
    if condition == "normal_light":
        return {}
    if condition == "mild_blur":
        return dict(sigma=float(rng.uniform(2.0, 2.8)))
    if condition != "dim_light":
        raise ValueError(condition)
    exposure = float(rng.uniform(0.30, 0.42))
    iso_sigma = float(rng.uniform(8.0, 12.0))
    remaining = int(row.height) * int(row.width) * 3  # Original cv2.imread produces BGR.
    while remaining:
        count = min(remaining, 262144)
        rng.normal(0.0, iso_sigma, size=count)
        remaining -= count
    return dict(exposure=exposure, iso_sigma=iso_sigma)


def trace_historical_selection(index, seed=42, trials=3):
    """Reproduce selection, orientation and transform parameters from metadata only."""
    if trials < 1:
        raise ValueError("trials must be positive")
    pool = index[index.split.isin(POOL_SPLITS)].copy()
    if pool.empty or (pool.subject_id == "").any():
        raise ValueError("Historical pool is empty or has unparsed IDs")
    lookup = {row.relative_path: row for row in pool.itertuples(index=False)}
    subjects = defaultdict(lambda: {"live": [], "replay": []})
    for split in POOL_SPLITS:
        for cls, label in (("real", "live"), ("spoof", "replay")):
            # Same split order and filename lexicographic ordering as the original collector.
            for row in pool[(pool.split == split) & (pool.label == cls)].sort_values("relative_path").itertuples(index=False):
                subjects[row.subject_id][label].append(row.relative_path)
    rng = np.random.default_rng(seed)
    records = []
    for subject in sorted(subjects):
        for label in ("live", "replay"):
            paths = subjects[subject][label]
            if len(paths) < 2:
                continue
            n_trials = min(trials, max(1, len(paths) // 2))
            for condition in CONDITIONS:
                pairs = _sample_distinct_pairs(paths, n_trials, rng)
                for trial_id, (initial, retake) in enumerate(pairs, 1):
                    initial_params = _trace_degradation(condition, lookup[initial], rng)
                    retake_condition = "normal_light" if condition == "normal_light" or rng.random() < .90 else condition
                    retake_params = _trace_degradation(retake_condition, lookup[retake], rng)
                    stem = f"{condition}_{trial_id:02d}"
                    records.append(dict(subject_id=subject, label=label, condition=condition, trial_id=trial_id,
                                        initial_source_path=initial, retake_source_path=retake,
                                        initial_pixels_sha256=lookup[initial].pixels_sha256,
                                        retake_pixels_sha256=lookup[retake].pixels_sha256,
                                        initial_output_path=f"{subject}/{label}/{stem}_initial.jpg",
                                        retake_output_path=f"{subject}/{label}/{stem}_retake.jpg",
                                        retake_condition=retake_condition,
                                        initial_transform_json=json.dumps(initial_params, sort_keys=True),
                                        retake_transform_json=json.dumps(retake_params, sort_keys=True)))
    manifest = pd.DataFrame(records)
    if manifest.empty:
        raise ValueError("No eligible pairs")
    train, holdout = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed).split(manifest, groups=manifest.subject_id))
    manifest["historical_partition"] = ""
    manifest.loc[train, "historical_partition"] = "training"
    manifest.loc[holdout, "historical_partition"] = "holdout"
    manifest["all_condition_fit"] = manifest.historical_partition == "training"
    manifest["normal_only_fit"] = manifest.all_condition_fit & (manifest.condition == "normal_light")
    role_counts = {role: Counter(manifest[f"{role}_source_path"]) for role in ("initial", "retake")}
    selected_paths = set(role_counts["initial"]) | set(role_counts["retake"])
    selected = pool[pool.relative_path.isin(selected_paths)].copy().sort_values("relative_path")
    partitions = manifest.groupby("subject_id").historical_partition.first().to_dict()
    selected["historical_partition"] = selected.subject_id.map(partitions)
    for role in role_counts:
        selected[f"{role}_uses"] = selected.relative_path.map(role_counts[role]).fillna(0).astype(int)
    for mode, mask in (("all_condition", manifest.all_condition_fit), ("normal_only", manifest.normal_only_fit)):
        counts = Counter(manifest.loc[mask, "initial_source_path"])
        selected[f"{mode}_fit_uses"] = selected.relative_path.map(counts).fillna(0).astype(int)
    return manifest, selected, pool.assign(historical_partition=pool.subject_id.map(partitions).fillna("unused"))


def duplicate_impact(index, selected, pool, classification):
    chosen = set(selected.relative_path)
    partition = pool.set_index("relative_path").historical_partition.to_dict()
    rows = []
    for group in classification["duplicate_groups"]:
        selected_members = [p for p in group["files"] if p in chosen]
        selected_roles = sorted({partition[p] for p in selected_members})
        pool_roles = sorted({partition[p] for p in group["files"] if p in partition})
        entry = dict(group)
        entry.update(selected_paths=selected_members, selected_members=len(selected_members),
                     selected_partitions=selected_roles, pool_historical_partitions=pool_roles,
                     selected_internal_crossing={"training", "holdout"} <= set(selected_roles),
                     pool_internal_crossing={"training", "holdout"} <= set(pool_roles),
                     selected_evaluation_overlap=bool(selected_members) and "evaluation" in group["splits"])
        rows.append(entry)
    summary = dict(total_groups=len(rows),
                   group_size_counts={str(k): v for k, v in sorted(Counter(g["size"] for g in rows).items())},
                   label_conflict_groups=sum(g["label_conflict"] for g in rows),
                   known_id_disagreement_groups=sum(g["known_id_disagreement"] for g in rows),
                   missing_identity_groups=sum(g["missing_identity"] for g in rows),
                   groups_touching_selected=sum(g["selected_members"] > 0 for g in rows),
                   groups_with_multiple_selected=sum(g["selected_members"] > 1 for g in rows),
                   groups_crossing_selected_internal_boundary=sum(g["selected_internal_crossing"] for g in rows),
                   groups_crossing_full_pool_historical_boundary=sum(g["pool_internal_crossing"] for g in rows),
                   selected_evaluation_overlap_groups=sum(g["selected_evaluation_overlap"] for g in rows),
                   split_combinations=dict(Counter("|".join(g["splits"]) for g in rows)))
    for role in ("training", "holdout"):
        summary[f"{role}_selected_evaluation_overlap_sources"] = sum(
            sum(partition[p] == role for p in g["selected_paths"]) for g in rows if g["selected_evaluation_overlap"])
    overlapping = {p for g in rows if g["selected_evaluation_overlap"] for p in g["selected_paths"]}
    for mode in ("all_condition", "normal_only"):
        summary[f"{mode}_fit_evaluation_overlap_source_paths"] = int(
            (selected.relative_path.isin(overlapping) & (selected[f"{mode}_fit_uses"] > 0)).sum())
    return rows, summary


def propose_internal_partition(pool, selected, manifest):
    """Dry-run proposal only: connect full-pool IDs and exact hashes, excluding evaluation.

    Preserve historical assignments where possible. For mixed components minimize moved
    selected paths, then distance from a 40% validation-component target, then lexical order.
    No labels, scores, evaluation images or evaluation identities enter this decision.
    """
    if not set(pool.split) <= set(POOL_SPLITS):
        raise ValueError("Evaluation must never enter internal grouping")
    parents = {p: p for p in pool.relative_path}

    def find(p):
        while parents[p] != p:
            parents[p] = parents[parents[p]]
            p = parents[p]
        return p

    def union(paths):
        paths = list(paths)
        first = find(paths[0])
        for p in paths[1:]:
            other = find(p)
            low, high = sorted((first, other))
            parents[high] = low
            first = low

    for _, group in pool[pool.subject_id != ""].groupby("subject_id"):
        union(group.relative_path)
    for _, group in pool.groupby("pixels_sha256"):
        union(group.relative_path)
    components = defaultdict(list)
    for path in parents:
        components[find(path)].append(path)
    by_path = pool.set_index("relative_path")
    path_component = {}
    for paths in components.values():
        ids = sorted(set(by_path.loc[paths, "subject_id"]) - {""})
        component = "component_" + (ids[0] if ids else hashlib.sha256(min(paths).encode()).hexdigest()[:16])
        path_component.update({p: component for p in paths})
    mapping = pool.copy()
    mapping["component_id"] = mapping.relative_path.map(path_component)
    selected_map = selected.copy()
    selected_map["component_id"] = selected_map.relative_path.map(path_component)
    fixed, mixed = {}, []
    for component, group in selected_map.groupby("component_id", sort=True):
        roles = set(group.historical_partition)
        if len(roles) == 1:
            fixed[component] = next(iter(roles))
        else:
            mixed.append(component)
    if len(mixed) > 20:
        raise ValueError("Too many ambiguous components for exhaustive proposal review")
    target = int(np.ceil(.4 * (len(fixed) + len(mixed))))
    best = None
    for choices in itertools.product(("training", "holdout"), repeat=len(mixed)):
        assignments = dict(fixed, **dict(zip(mixed, choices)))
        proposed = selected_map.component_id.map(assignments)
        moved = int((proposed != selected_map.historical_partition).sum())
        validation_components = sum(v == "holdout" for v in assignments.values())
        score = (moved, abs(validation_components - target), choices)
        if best is None or score < best[0]:
            best = score, assignments
    assignments = best[1]
    # Pool-only components not represented in the frozen subset remain unassigned.
    mapping["proposed_partition"] = mapping.component_id.map(assignments).fillna("not_in_historical_subset")
    selected_map["proposed_partition"] = selected_map.component_id.map(assignments)
    mapping["selected_historically"] = mapping.relative_path.isin(selected.relative_path)
    for field in ("component_id", "pixels_sha256", "subject_id"):
        if selected_map.groupby(field).proposed_partition.nunique().max() > 1:
            raise AssertionError(f"Proposed selected boundary crosses {field}")
        assigned = mapping[mapping.proposed_partition != "not_in_historical_subset"]
        if assigned.groupby(field).proposed_partition.nunique().max() > 1:
            raise AssertionError(f"Proposed full-pool boundary crosses {field}")
    for role in ("training", "holdout"):
        if set(selected_map.loc[selected_map.proposed_partition == role, "label"]) != {"real", "spoof"}:
            raise ValueError(f"Proposed {role} partition lacks a class; do not select a new seed using model outcomes")
    changed = selected_map[selected_map.proposed_partition != selected_map.historical_partition]
    selected_hashes = {r: set(selected_map.loc[selected_map.proposed_partition == r, "pixels_sha256"]) for r in ("training", "holdout")}
    if selected_hashes["training"] & selected_hashes["holdout"]:
        raise AssertionError("Duplicate crossing")
    subject_assignment = selected_map.groupby("subject_id").proposed_partition.first().to_dict()
    planned_pairs = manifest.copy()
    planned_pairs["proposed_partition"] = planned_pairs.subject_id.map(subject_assignment)
    summary = dict(status="PROPOSAL ONLY: not activated; no fitting or model selection performed",
                   grouping_uses="training and development only; same known ID OR exact-pixel hash; transitive components",
                   components=len(components), mixed_historical_components=mixed,
                   merged_filename_id_components=[sorted(g.subject_id.unique()) for _, g in mapping.groupby("component_id") if g.subject_id.nunique() > 1],
                   moved_selected_paths=len(changed), moved_filename_ids=sorted(changed.subject_id.unique()),
                   moved_pairs=int((planned_pairs.proposed_partition != planned_pairs.historical_partition).sum()),
                   objective="Minimize moved historical selected paths; then closest 40% validation components; lexical tie-break",
                   partitions={role: dict(selected_sources=int((selected_map.proposed_partition == role).sum()),
                        filename_ids=int(selected_map.loc[selected_map.proposed_partition == role, "subject_id"].nunique()),
                        components=int(selected_map.loc[selected_map.proposed_partition == role, "component_id"].nunique()),
                        paired_trials=int((planned_pairs.proposed_partition == role).sum())) for role in ("training", "holdout")},
                   limitations=["Filename and exact-duplicate connectivity does not prove real subject/session independence.",
                                "No evaluation-derived information is used to choose the proposed boundary.",
                                "Duplicates retained within components; no new source paths or classifier changes."])
    return mapping, planned_pairs, summary
