"""Phase 2 metadata-only eligibility and deterministic nested source selection."""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.paired_baseline import validate_frozen_protocol
from src.kaggle_baseline import write_json

SEED = 42
LEVELS = ("B0", "B1", "B2", "B3")


def connected_pool(index):
    """Same known filename ID OR exact decoded-pixel hash, transitively; no evaluation."""
    pool = index[index.split.isin(["training", "development"])].copy()
    if pool.relative_path.duplicated().any() or (pool.pixels_sha256 == "").any():
        raise ValueError("Missing hashes or duplicate inventory paths")
    parent = {p: p for p in pool.relative_path}
    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p
    def union(paths):
        paths = list(paths)
        for p in paths[1:]:
            a, b = sorted((find(paths[0]), find(p)))
            parent[b] = a
    for _, group in pool[pool.subject_id != ""].groupby("subject_id"):
        union(group.relative_path)
    for _, group in pool.groupby("pixels_sha256"):
        union(group.relative_path)
    groups = defaultdict(list)
    for p in parent:
        groups[find(p)].append(p)
    by_path = pool.set_index("relative_path")
    mapping = {}
    for paths in groups.values():
        ids = sorted(set(by_path.loc[paths, "subject_id"]) - {""})
        name = "component_" + (ids[0] if ids else hashlib.sha256(min(paths).encode()).hexdigest()[:16])
        mapping.update({p: name for p in paths})
    pool["component_id"] = pool.relative_path.map(mapping)
    return pool


def eligibility(index, frozen):
    pool = connected_pool(index)
    lookup = pool.set_index("relative_path")
    observed = frozen.relative_path.map(lookup.component_id)
    if observed.isna().any() or observed.tolist() != frozen.component_id.tolist():
        raise ValueError("Frozen B component mapping changed")
    validation = frozen[frozen.corrected_partition == "holdout"].copy()
    base = frozen[frozen.corrected_partition == "training"].copy()
    val_components = set(validation.component_id)
    conflicts = set(pool.loc[pool.groupby("pixels_sha256").label.transform("nunique") > 1, "component_id"])
    pool["exclusion_reason"] = "eligible"
    pool.loc[pool.component_id.isin(val_components), "exclusion_reason"] = "frozen_validation_component"
    pool.loc[(pool.exclusion_reason == "eligible") & pool.component_id.isin(conflicts), "exclusion_reason"] = "label_conflict_component"
    pool.loc[(pool.exclusion_reason == "eligible") & (pool.subject_id == ""), "exclusion_reason"] = "missing_filename_identity"
    available = pool[pool.exclusion_reason == "eligible"]
    sizes = available.groupby(["subject_id", "label"]).size()
    pairable = set(sizes[sizes >= 2].index)
    mask = np.asarray([(s, c) not in pairable for s, c in zip(pool.subject_id, pool.label)], dtype=bool)
    pool.loc[(pool.exclusion_reason == "eligible") & mask, "exclusion_reason"] = "fewer_than_two_same_id_class_sources"
    eligible = pool[pool.exclusion_reason == "eligible"].copy()
    if not set(base.relative_path) <= set(eligible.relative_path):
        raise ValueError("B0 is not compatible with Phase 2 exclusions; do not silently alter B0")
    if set(eligible.component_id) & val_components or set(eligible.pixels_sha256) & set(validation.pixels_sha256):
        raise ValueError("Validation connectivity crosses eligibility boundary")
    report = dict(seed=SEED, pool_images=len(pool), official_evaluation_excluded=int((index.split == "evaluation").sum()),
        validation_source_images=len(validation), validation_components=len(val_components),
        eligible_training_images=len(eligible), eligible_genuine=int((eligible.label == "real").sum()),
        eligible_spoof=int((eligible.label == "spoof").sum()), eligible_components=eligible.component_id.nunique(),
        eligible_distinct_decoded_images=eligible.pixels_sha256.nunique(),
        exclusions=pool[pool.exclusion_reason != "eligible"].groupby(["exclusion_reason", "label"]).size().rename("images").reset_index().to_dict("records"),
        limitations=["Filename IDs and decoded-pixel components do not establish biometric subject/session independence.",
                     "Naturally repeated decoded images within training components remain in the source pool; distinct-pixel counts are reported separately.",
                     "Official evaluation neither connects components nor selects sources or model settings."])
    return pool, eligible, base, validation, report


def nested_subsets(eligible, base, targets=(1600, 3200), seed=SEED):
    """Round-robin over seeded identity/class queues, favoring the smaller source class.

    A newly introduced identity/class contributes at least two sources for distinct pairing.
    No image path is duplicated to fill a target. B0 is retained exactly.
    """
    eligible = eligible.sort_values("relative_path").copy()
    selected = set(base.relative_path)
    if len(selected) != len(base) or not selected <= set(eligible.relative_path):
        raise ValueError("Invalid B0 source membership")
    rng = np.random.default_rng(seed)
    queues, rotation = {}, {"real": deque(), "spoof": deque()}
    for label in ("real", "spoof"):
        groups = []
        for subject, group in eligible[eligible.label == label].groupby("subject_id", sort=True):
            extras = sorted(set(group.relative_path) - selected)
            if extras:
                queues[(subject, label)] = deque(np.asarray(extras, dtype=object)[rng.permutation(len(extras))].tolist())
                groups.append((subject, label))
        rotation[label].extend([groups[i] for i in rng.permutation(len(groups))])
    result = {"B0": eligible[eligible.relative_path.isin(selected)].copy()}
    counts = base.label.value_counts().to_dict()
    represented_groups = set(zip(base.subject_id,base.label))
    for name, requested in (("B1", targets[0]), ("B2", targets[1]), ("B3", len(eligible))):
        target = min(max(int(requested), len(selected)), len(eligible))
        while len(selected) < target:
            progressed = False
            for label in sorted(("real", "spoof"), key=lambda c: (counts.get(c, 0), c)):
                for _ in range(len(rotation[label])):
                    key = rotation[label].popleft()
                    queue = queues[key]
                    take = 1 if key in represented_groups else 2
                    if len(queue) >= take and len(selected) + take <= target:
                        selected.update(queue.popleft() for _ in range(take))
                        counts[label] = counts.get(label,0) + take
                        represented_groups.add(key)
                        progressed = True
                    if queue:
                        rotation[label].append(key)
                    if progressed:
                        break
                if progressed:
                    break
            if not progressed:
                break
        result[name] = eligible[eligible.relative_path.isin(selected)].copy()
    if len(result["B3"]) != len(eligible):
        raise ValueError("Maximum eligible subset was not reachable")
    return result


def write_plan(index, protocol_dir, output_dir):
    sources, spec = validate_frozen_protocol(index, protocol_dir)
    pool, eligible, base, validation, report = eligibility(index, sources)
    subsets = nested_subsets(eligible, base)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool.to_csv(out / "pool_eligibility.csv", index=False)
    validation.to_csv(out / "frozen_validation_sources.csv", index=False)
    rows = []
    for name, frame in subsets.items():
        frame.to_csv(out / f"{name}_training_sources.csv", index=False)
        additions = frame[~frame.relative_path.isin(base.relative_path)]
        normal_samples = int(base.groupby(["subject_id","label"]).size().floordiv(2).sum())
        normal_samples += sum(int(np.ceil(max(2,len(g))/2)) for _,g in additions.groupby(["subject_id","label"]))
        rows.append(dict(level=name, requested_sources={"B0":800, "B1":1600, "B2":3200, "B3":len(eligible)}[name],
            source_images=len(frame), genuine=int((frame.label == "real").sum()), spoof=int((frame.label == "spoof").sum()),
            distinct_decoded_images=frame.pixels_sha256.nunique(), filename_ids=frame.subject_id.nunique(),
            identity_components=frame.component_id.nunique(), planned_normal_classifier_samples=normal_samples))
    pd.DataFrame(rows).to_csv(out / "scaling_source_counts.csv", index=False)
    report.update(levels=rows, frozen_protocol=spec, pairing_change=(
        "B0 and validation retain original cap=3 and original shared RNG stream. Expanded levels append pairs from added sources, "
        "using the original distinct-pair helper with ceil(n/2) trials per condition (cap removed). Odd additions reuse one existing "
        "same-ID/class partner; no artificial source files or source counts. Expanded training transform draws can differ across levels."))
    write_json(out / "eligibility_report.json", report)
    return subsets, validation, report
