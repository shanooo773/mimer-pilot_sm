"""Convert local LCC-FASD dataset into subject-disjoint paired trials for evaluation."""

from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

CONDITIONS: tuple[str, ...] = ("normal_light", "dim_light", "mild_blur")
ID_PATTERN = re.compile(r"_(id\d+)_")


def _collect_subjects(lcc_root: str) -> dict[str, dict[str, list[str]]]:
    """Group LCC-FASD training + development frames by raw subject identity (idN)."""
    by_subject: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"live": [], "replay": []})

    for split_dir in ("LCC_FASD_training", "LCC_FASD_development"):
        for src_cls, dst_label in (("real", "live"), ("spoof", "replay")):
            cls_dir = os.path.join(lcc_root, split_dir, src_cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                match = ID_PATTERN.search(fname)
                if not match:
                    continue
                raw_id = match.group(1)  # e.g., id147
                num = int(raw_id[2:])
                subject_id = f"lcc_{num:03d}"
                by_subject[subject_id][dst_label].append(os.path.join(cls_dir, fname))

    return dict(by_subject)


def _degrade_image(img_bgr: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    """Apply symmetric low-light or defocus blur degradation to a real LCC-FASD frame."""
    if condition == "normal_light":
        return img_bgr

    if condition == "dim_light":
        exposure = float(rng.uniform(0.30, 0.42))
        iso_sigma = float(rng.uniform(8.0, 12.0))
        dark = img_bgr.astype(np.float32) * exposure + rng.normal(
            0.0, iso_sigma, size=img_bgr.shape
        ).astype(np.float32)
        return np.clip(dark, 0, 255).astype(np.uint8)

    if condition == "mild_blur":
        sigma = float(rng.uniform(2.0, 2.8))
        blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return blurred

    raise ValueError(f"Unknown condition '{condition}'.")


def _sample_distinct_pairs(
    paths: list[str], n_trials: int, rng: np.random.Generator
) -> list[tuple[str, str]]:
    """Sample distinct (initial, retake) frame pairs from the same subject & class."""
    n = len(paths)
    if n < 2:
        return []
    indices = np.linspace(0, n - 1, num=min(n, n_trials * 2), dtype=int)
    unique_idx = list(dict.fromkeys(int(i) for i in indices))
    pairs: list[tuple[str, str]] = []
    for t in range(n_trials):
        i_init = unique_idx[(2 * t) % len(unique_idx)]
        i_ret = unique_idx[(2 * t + 1) % len(unique_idx)]
        if i_ret == i_init:
            i_ret = (i_init + max(1, n // 2)) % n
        if rng.random() < 0.5:
            i_init, i_ret = i_ret, i_init
        pairs.append((paths[i_init], paths[i_ret]))
    return pairs


def prepare_lcc_fasd(
    lcc_root: str = r"LCC-FASD\LCC_FASD",
    output_dir: str = "data_lcc",
    max_trials_per_condition: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Create paired data_lcc/ directory and manifest.csv from extracted LCC-FASD."""
    if not os.path.isdir(lcc_root):
        raise FileNotFoundError(f"LCC-FASD root not found: {lcc_root}")

    rng = np.random.default_rng(seed)
    by_subject = _collect_subjects(lcc_root)
    os.makedirs(output_dir, exist_ok=True)
    records: list[dict[str, object]] = []

    for subject_id in sorted(by_subject.keys()):
        class_map = by_subject[subject_id]
        for label in ("live", "replay"):
            paths = class_map[label]
            if len(paths) < 2:
                continue
            n_trials = min(max_trials_per_condition, max(1, len(paths) // 2))
            class_dir = os.path.join(output_dir, subject_id, label)
            os.makedirs(class_dir, exist_ok=True)

            for condition in CONDITIONS:
                pairs = _sample_distinct_pairs(paths, n_trials, rng)
                for trial_idx, (init_src, ret_src) in enumerate(pairs, start=1):
                    init_bgr = cv2.imread(init_src)
                    ret_bgr = cv2.imread(ret_src)
                    if init_bgr is None or ret_bgr is None:
                        continue

                    init_out = _degrade_image(init_bgr, condition, rng)
                    if condition == "normal_light":
                        retake_cond = "normal_light"
                    else:
                        retake_cond = "normal_light" if rng.random() < 0.90 else condition
                    ret_out = _degrade_image(ret_bgr, retake_cond, rng)

                    stem = f"{condition}_{trial_idx:02d}"
                    init_dst = os.path.join(class_dir, f"{stem}_initial.jpg")
                    ret_dst = os.path.join(class_dir, f"{stem}_retake.jpg")
                    cv2.imwrite(init_dst, init_out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cv2.imwrite(ret_dst, ret_out, [cv2.IMWRITE_JPEG_QUALITY, 95])

                    records.append(
                        {
                            "subject_id": subject_id,
                            "label": label,
                            "condition": condition,
                            "trial_id": trial_idx,
                            "initial_path": os.path.relpath(init_dst, output_dir),
                            "retake_path": os.path.relpath(ret_dst, output_dir),
                        }
                    )

    manifest_df = pd.DataFrame(records)
    manifest_path = os.path.join(output_dir, "manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)
    return manifest_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paired LCC-FASD benchmark in data_lcc/.")
    parser.add_argument("--lcc-root", default=r"LCC-FASD\LCC_FASD", help="Extracted LCC-FASD folder.")
    parser.add_argument("--output-dir", default="data_lcc", help="Destination dataset directory.")
    parser.add_argument("--trials", type=int, default=3, help="Max trials per condition/class/subject.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = prepare_lcc_fasd(
        lcc_root=args.lcc_root,
        output_dir=args.output_dir,
        max_trials_per_condition=args.trials,
        seed=args.seed,
    )
    print(
        f"Prepared {len(df)} real paired trials across {df['subject_id'].nunique()} subjects "
        f"(live={(df['label'] == 'live').sum()}, replay={(df['label'] == 'replay').sum()}) in '{args.output_dir}'."
    )


if __name__ == "__main__":
    main()
