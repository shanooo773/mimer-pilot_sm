"""Classify inventory evidence without inferring identities from missing values."""
from __future__ import annotations

import pandas as pd


def classify_duplicates(index: pd.DataFrame) -> dict:
    """Return independent, nonexclusive flags for each exact-pixel duplicate group.

    A missing ID is unknown, not an identity and not a disagreement with a known ID.
    Multiple known tokens are a filename disagreement, not verified distinct people.
    """
    groups = []
    valid = index[index.pixels_sha256.fillna("") != ""]
    for digest, frame in valid.groupby("pixels_sha256", sort=True):
        if len(frame) < 2:
            continue
        frame = frame.sort_values("relative_path")
        known = sorted(set(frame.subject_id.fillna("")) - {""})
        labels = sorted(frame.label.unique())
        splits = sorted(frame.split.unique())
        missing = int((frame.subject_id.fillna("") == "").sum())
        groups.append(dict(
            pixels_sha256=digest, size=len(frame), files=frame.relative_path.tolist(),
            splits=splits, labels=labels, subjects=known,
            label_conflict=len(labels) > 1, known_id_disagreement=len(known) > 1,
            missing_identity=missing > 0, missing_identity_members=missing,
            cross_split=len(splits) > 1,
            legacy_conflict=(len(labels) > 1 or len(known) + int(missing > 0) > 1),
            members=frame[["relative_path", "split", "label", "subject_id"]].fillna("").to_dict("records"),
        ))
    conflicts = [g for g in groups if g["label_conflict"] or g["known_id_disagreement"]]
    return dict(
        audit_schema_version=2,
        duplicate_groups=groups,
        conflicting_duplicate_groups=conflicts,
        label_conflict_duplicate_groups=[g for g in groups if g["label_conflict"]],
        known_id_disagreement_duplicate_groups=[g for g in groups if g["known_id_disagreement"]],
        missing_identity_duplicate_groups=[g for g in groups if g["missing_identity"]],
        cross_split_duplicate_groups=[g for g in groups if g["cross_split"]],
        legacy_conflict_group_count=sum(g["legacy_conflict"] for g in groups),
        duplicate_classification_note=("Flags are nonexclusive. Missing identity is not a conflicting identity. "
                                       "Known filename IDs are not verified real-world subjects."),
    )
