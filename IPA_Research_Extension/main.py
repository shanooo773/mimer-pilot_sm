"""End-to-end runner for the IPA course project: Selfie Retake Replay Detection."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from src.evaluate import (
    calibrate_quality_thresholds,
    evaluate_paired,
    load_dataset_manifest,
    plot_comparison,
    subject_disjoint_split,
)
from src.features import detect_and_normalize_face, extract_lbp_features
from src.generate_sample_data import generate_dataset
from src.model import LABEL_TO_INT, ReplayClassifier


def _is_data_empty(data_dir: str) -> bool:
    """Return True if data_dir does not exist or contains no image/manifest files."""
    if not os.path.isdir(data_dir):
        return True
    if os.path.exists(os.path.join(data_dir, "manifest.csv")):
        return False
    for _, _, files in os.walk(data_dir):
        if any(f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) for f in files):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IPA Project: Does one selfie retake improve phone-screen replay detection?"
    )
    parser.add_argument("--data-dir", default="data", help="Dataset directory.")
    parser.add_argument("--output-dir", default="outputs", help="Outputs directory.")
    parser.add_argument(
        "--lbp-mode",
        choices=("block", "image"),
        default="block",
        help="LBP feature mode: 'block' (3x3 concatenated, default) or 'image' (whole face).",
    )
    parser.add_argument("--brightness-thresh", type=float, default=None, help="Optional brightness threshold override.")
    parser.add_argument("--sharpness-thresh", type=float, default=None, help="Optional sharpness threshold override.")
    parser.add_argument("--pre-cropped", action="store_true", help="Skip face bbox crop (for pre-cropped benchmarks like LCC-FASD).")
    parser.add_argument("--tune-c", action="store_true", help="Select LinearSVC C via GroupKFold CV on training subjects.")
    parser.add_argument(
        "--train-conditions",
        choices=("all", "normal_light"),
        default="all",
        help="Training condition subset ('all' or 'normal_light').",
    )
    parser.add_argument("--regenerate-data", action="store_true", help="Regenerate synthetic dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Generate synthetic dataset if data/ is empty or regeneration is requested
    if args.regenerate_data or _is_data_empty(args.data_dir):
        print(f"[1/5] Generating paired dataset in '{args.data_dir}'...")
        generate_dataset(output_dir=args.data_dir, seed=args.seed)
    else:
        print(f"[1/5] Using existing dataset in '{args.data_dir}'.")

    # 2. Load manifest and perform subject-disjoint split
    df = load_dataset_manifest(args.data_dir)
    if df.empty:
        raise RuntimeError(f"No trials found in '{args.data_dir}'.")

    train_df, test_df = subject_disjoint_split(df, test_size=0.4, random_state=args.seed)
    train_subjects = sorted(train_df["subject_id"].unique().tolist())
    test_subjects = sorted(test_df["subject_id"].unique().tolist())
    print(
        f"[2/5] Subject-disjoint split: "
        f"{len(train_subjects)} train subjects ({len(train_df)} trials) | "
        f"{len(test_subjects)} held-out test subjects ({len(test_df)} trials)"
    )

    # 3. Calibrate quality thresholds from training data only (unless overridden)
    auto_b, auto_s = calibrate_quality_thresholds(train_df, pre_cropped=args.pre_cropped)
    b_thresh = auto_b if args.brightness_thresh is None else float(args.brightness_thresh)
    s_thresh = auto_s if args.sharpness_thresh is None else float(args.sharpness_thresh)
    print(f"[3/5] Quality Gate Thresholds: brightness >= {b_thresh:.2f}, sharpness >= {s_thresh:.2f}")

    # 4. Extract LBP features and train LinearSVC on training subjects
    fit_df = (
        train_df[train_df["condition"] == "normal_light"].reset_index(drop=True)
        if args.train_conditions == "normal_light"
        else train_df
    )
    X_train: list[np.ndarray] = []
    y_train: list[int] = []
    groups_train: list[str] = []
    for row in fit_df.itertuples(index=False):
        img = cv2.imread(str(row.initial_path))
        if img is None:
            raise FileNotFoundError(f"Could not read training image: {row.initial_path}")
        face_gray, _, _ = detect_and_normalize_face(img, pre_cropped=args.pre_cropped)
        feats = extract_lbp_features(face_gray, mode=args.lbp_mode)
        X_train.append(feats)
        y_train.append(LABEL_TO_INT[str(row.label)])
        groups_train.append(str(row.subject_id))

    X_mat = np.vstack(X_train)
    y_vec = np.asarray(y_train, dtype=int)
    print(f"[4/5] Training LinearSVC on LBP ({args.lbp_mode}) features: shape={X_mat.shape}")

    clf = ReplayClassifier(
        lbp_mode=args.lbp_mode,
        brightness_threshold=b_thresh,
        sharpness_threshold=s_thresh,
        pre_cropped=args.pre_cropped,
    )
    if args.tune_c:
        clf.fit_cv(X_mat, y_vec, groups_train)
        print(f"      GroupKFold CV selected C={clf.c_value}")
    else:
        clf.fit(X_mat, y_vec)
    model_path = os.path.join(args.output_dir, "replay_svm.joblib")
    clf.save(model_path)

    # 5. Paired evaluation on held-out subjects + save artifacts
    print("[5/5] Running paired evaluation on held-out test subjects...")
    trials_df, metrics_df = evaluate_paired(
        clf, test_df, brightness_threshold=b_thresh, sharpness_threshold=s_thresh
    )

    trials_path = os.path.join(args.output_dir, "trial_decisions.csv")
    metrics_path = os.path.join(args.output_dir, "metrics_summary.csv")
    plot_path = os.path.join(args.output_dir, "comparison_plot.png")

    trials_df.to_csv(trials_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    plot_comparison(metrics_df, plot_path)

    print("\n" + "=" * 86)
    print("IPA PROJECT SUMMARY REPORT: DOES ONE SELFIE RETAKE IMPROVE REPLAY DETECTION?")
    print("=" * 86)
    print(f"LBP Mode            : {args.lbp_mode} ({X_mat.shape[1]} features, C={clf.c_value})")
    if len(train_subjects) <= 20:
        print(f"Train Subjects ({len(train_subjects):2d}) : {', '.join(train_subjects)}")
        print(f"Test Subjects  ({len(test_subjects):2d}) : {', '.join(test_subjects)}")
    else:
        print(f"Train Subjects      : {len(train_subjects)} subjects")
        print(f"Test Subjects       : {len(test_subjects)} held-out subjects")
    print(f"Quality Thresholds  : Brightness >= {b_thresh:.2f} | Sharpness (Laplacian var) >= {s_thresh:.2f}")
    print("-" * 86)
    display_df = metrics_df.rename(
        columns={
            "condition": "Condition",
            "method": "Method",
            "n_trials": "Trials",
            "apcer_pct": "APCER (%)",
            "bpcer_pct": "BPCER (%)",
            "acer_pct": "ACER (%)",
            "live_retry_rate_pct": "Live Retry (%)",
            "avg_time_ms": "Avg Time (ms)",
        }
    )
    print(display_df.to_string(index=False))
    print("-" * 86)
    print(f"Saved model          : {model_path}")
    print(f"Saved trial decisions: {trials_path}")
    print(f"Saved metrics summary: {metrics_path}")
    print(f"Saved comparison plot: {plot_path}")
    print("=" * 86)


if __name__ == "__main__":
    main()
