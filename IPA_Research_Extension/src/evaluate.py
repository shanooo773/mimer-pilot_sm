"""Subject-disjoint evaluation, threshold calibration, paired comparison, and plotting."""

from __future__ import annotations

import os
from typing import Iterable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.features import (
    DEFAULT_FACE_SIZE,
    compute_quality_metrics,
    detect_and_normalize_face,
)
from src.model import ReplayClassifier

CONDITION_ORDER: tuple[str, ...] = ("normal_light", "dim_light", "mild_blur")
METHOD_BASELINE: str = "Baseline (No Retake)"
METHOD_RETAKE: str = "One Optional Retake"


def load_dataset_manifest(data_dir: str = "data") -> pd.DataFrame:
    """Load data/manifest.csv or auto-discover subject/<live|replay>/*_initial.* files."""
    manifest_path = os.path.join(data_dir, "manifest.csv")
    if os.path.exists(manifest_path):
        df = pd.read_csv(manifest_path)
        df["initial_path"] = df["initial_path"].apply(
            lambda p: p if os.path.isabs(p) else os.path.join(data_dir, p)
        )
        df["retake_path"] = df["retake_path"].apply(
            lambda p: p if (pd.isna(p) or os.path.isabs(str(p))) else os.path.join(data_dir, str(p))
        )
        return df

    records: list[dict[str, object]] = []
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp")
    if not os.path.isdir(data_dir):
        return pd.DataFrame()

    for subject_id in sorted(os.listdir(data_dir)):
        subj_dir = os.path.join(data_dir, subject_id)
        if not os.path.isdir(subj_dir):
            continue
        for label in ("live", "replay"):
            label_dir = os.path.join(subj_dir, label)
            if not os.path.isdir(label_dir):
                continue
            for fname in sorted(os.listdir(label_dir)):
                lower = fname.lower()
                if not lower.endswith(valid_exts) or "_retake" in lower:
                    continue
                init_path = os.path.join(label_dir, fname)
                stem, ext = os.path.splitext(fname)
                if stem.endswith("_initial"):
                    base_stem = stem[: -len("_initial")]
                    retake_candidate = os.path.join(label_dir, f"{base_stem}_retake{ext}")
                else:
                    base_stem = stem
                    retake_candidate = ""
                retake_path = retake_candidate if os.path.exists(retake_candidate) else ""
                condition = "unknown"
                for cond in CONDITION_ORDER:
                    if base_stem.startswith(cond):
                        condition = cond
                        break
                records.append(
                    {
                        "subject_id": subject_id,
                        "label": label,
                        "condition": condition,
                        "trial_id": base_stem,
                        "initial_path": init_path,
                        "retake_path": retake_path,
                    }
                )
    return pd.DataFrame(records)


def subject_disjoint_split(
    df: pd.DataFrame,
    test_size: float = 0.4,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into subject-disjoint train and test DataFrames."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["subject_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_subjects = set(train_df["subject_id"])
    test_subjects = set(test_df["subject_id"])
    assert train_subjects.isdisjoint(test_subjects), "Train and test subjects must be disjoint!"
    return train_df, test_df


def calibrate_quality_thresholds(
    train_df: pd.DataFrame,
    target_size: tuple[int, int] = DEFAULT_FACE_SIZE,
    pre_cropped: bool = False,
) -> tuple[float, float]:
    """Calibrate brightness and sharpness thresholds using training initial frames only."""
    brightness_by_cond: dict[str, list[float]] = {}
    sharpness_by_cond: dict[str, list[float]] = {}

    for row in train_df.itertuples(index=False):
        img = cv2.imread(str(row.initial_path))
        if img is None:
            continue
        face, _, _ = detect_and_normalize_face(
            img, target_size=target_size, pre_cropped=pre_cropped
        )
        q = compute_quality_metrics(face)
        cond = str(row.condition)
        brightness_by_cond.setdefault(cond, []).append(q["brightness"])
        sharpness_by_cond.setdefault(cond, []).append(q["sharpness"])

    normal_b = brightness_by_cond.get("normal_light", [])
    dim_b = brightness_by_cond.get("dim_light", [])
    if normal_b and dim_b:
        b_low = float(np.percentile(dim_b, 90))
        b_high = float(np.percentile(normal_b, 10))
        brightness_threshold = 0.5 * (b_low + b_high)
    elif normal_b:
        brightness_threshold = float(np.percentile(normal_b, 5)) * 0.85
    else:
        all_b = [v for vals in brightness_by_cond.values() for v in vals]
        brightness_threshold = float(np.percentile(all_b, 20)) if all_b else 75.0

    normal_s = sharpness_by_cond.get("normal_light", [])
    blur_s = sharpness_by_cond.get("mild_blur", [])
    if normal_s and blur_s:
        s_low = float(np.percentile(blur_s, 90))
        s_high = float(np.percentile(normal_s, 10))
        sharpness_threshold = 0.5 * (s_low + s_high)
    elif normal_s:
        sharpness_threshold = float(np.percentile(normal_s, 5)) * 0.70
    else:
        all_s = [v for vals in sharpness_by_cond.values() for v in vals]
        sharpness_threshold = float(np.percentile(all_s, 20)) if all_s else 85.0

    return round(float(brightness_threshold), 2), round(float(sharpness_threshold), 2)


def _compute_condition_metrics(
    sub_df: pd.DataFrame,
    condition_name: str,
) -> list[dict[str, object]]:
    """Compute APCER, BPCER, live-user retry rate, and avg time for both methods."""
    rows: list[dict[str, object]] = []
    live_mask = sub_df["ground_truth"] == "live"
    replay_mask = sub_df["ground_truth"] == "replay"
    n_trials = int(len(sub_df))

    for method_name, pred_col, time_col, is_retake_method in (
        (METHOD_BASELINE, "baseline_pred", "baseline_time_ms", False),
        (METHOD_RETAKE, "retake_pred", "retake_time_ms", True),
    ):
        apcer = (
            100.0 * float((sub_df.loc[replay_mask, pred_col] == "live").mean())
            if replay_mask.any()
            else 0.0
        )
        bpcer = (
            100.0 * float((sub_df.loc[live_mask, pred_col] == "replay").mean())
            if live_mask.any()
            else 0.0
        )
        acer = 0.5 * (apcer + bpcer)
        if is_retake_method and live_mask.any():
            live_retry_rate = 100.0 * float(sub_df.loc[live_mask, "retake_triggered"].mean())
        else:
            live_retry_rate = 0.0
        avg_time_ms = float(sub_df[time_col].mean()) if n_trials > 0 else 0.0

        rows.append(
            {
                "condition": condition_name,
                "method": method_name,
                "n_trials": n_trials,
                "apcer_pct": round(apcer, 2),
                "bpcer_pct": round(bpcer, 2),
                "acer_pct": round(acer, 2),
                "live_retry_rate_pct": round(live_retry_rate, 2),
                "avg_time_ms": round(avg_time_ms, 3),
            }
        )
    return rows


def evaluate_paired(
    clf: ReplayClassifier,
    test_df: pd.DataFrame,
    brightness_threshold: float,
    sharpness_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired evaluation on held-out participants starting from identical initial frames."""
    trial_rows: list[dict[str, object]] = []

    for row in test_df.itertuples(index=False):
        init_bgr = cv2.imread(str(row.initial_path))
        if init_bgr is None:
            raise FileNotFoundError(f"Could not read initial image: {row.initial_path}")

        retake_bgr = None
        if pd.notna(row.retake_path) and str(row.retake_path).strip():
            retake_bgr = cv2.imread(str(row.retake_path))

        base_res = clf.predict_image(init_bgr)
        retake_res = clf.predict_with_optional_retake(
            init_bgr,
            retake_bgr=retake_bgr,
            brightness_threshold=brightness_threshold,
            sharpness_threshold=sharpness_threshold,
        )

        trial_rows.append(
            {
                "subject_id": row.subject_id,
                "condition": row.condition,
                "trial_id": row.trial_id,
                "ground_truth": row.label,
                "initial_brightness": round(base_res["quality"]["brightness"], 2),
                "initial_sharpness": round(base_res["quality"]["sharpness"], 2),
                "retake_triggered": bool(retake_res["retake_triggered"]),
                "retake_reasons": "|".join(retake_res["retake_reasons"]) if retake_res["retake_reasons"] else "none",
                "baseline_pred": base_res["decision"],
                "baseline_score": round(base_res["score"], 4),
                "baseline_time_ms": round(base_res["time_ms"], 3),
                "retake_pred": retake_res["decision"],
                "retake_score": round(retake_res["score"], 4),
                "retake_time_ms": round(retake_res["time_ms"], 3),
            }
        )

    trials_df = pd.DataFrame(trial_rows)

    present_conditions: list[str] = [c for c in CONDITION_ORDER if c in set(trials_df["condition"])]
    extra_conditions: Iterable[str] = sorted(set(trials_df["condition"]) - set(CONDITION_ORDER))
    present_conditions.extend(extra_conditions)

    summary_rows: list[dict[str, object]] = []
    for cond in present_conditions:
        summary_rows.extend(_compute_condition_metrics(trials_df[trials_df["condition"] == cond], cond))
    summary_rows.extend(_compute_condition_metrics(trials_df, "overall"))

    metrics_df = pd.DataFrame(summary_rows)
    return trials_df, metrics_df


def plot_comparison(metrics_df: pd.DataFrame, output_path: str) -> None:
    """Save a 4-panel bar chart comparing APCER, BPCER, ACER, and Live-User Retry Rate."""
    conditions = list(dict.fromkeys(metrics_df["condition"].tolist()))
    x = np.arange(len(conditions))
    width = 0.36

    base_df = metrics_df[metrics_df["method"] == METHOD_BASELINE].set_index("condition").loc[conditions]
    retake_df = metrics_df[metrics_df["method"] == METHOD_RETAKE].set_index("condition").loc[conditions]

    fig, axes = plt.subplots(1, 4, figsize=(19, 5), dpi=150)
    panels = [
        ("APCER (%) — Missed Replays (↓)", "apcer_pct"),
        ("BPCER (%) — Live Rejection (↓)", "bpcer_pct"),
        ("ACER (%) — Overall Error (↓)", "acer_pct"),
        ("Live-User Retry Rate (%)", "live_retry_rate_pct"),
    ]

    for ax, (title, col) in zip(axes, panels):
        bars_base = ax.bar(
            x - width / 2,
            base_df[col].to_numpy(),
            width,
            label=METHOD_BASELINE,
            color="#4C72B0",
            edgecolor="#2A3F5F",
        )
        bars_retake = ax.bar(
            x + width / 2,
            retake_df[col].to_numpy(),
            width,
            label=METHOD_RETAKE,
            color="#55A868",
            edgecolor="#2F5E39",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=15, ha="right")
        ax.set_ylabel("Percentage (%)")
        ymax = max(10.0, float(max(base_df[col].max(), retake_df[col].max())) * 1.24)
        ax.set_ylim(0, min(124.0, ymax))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        legend_loc = "upper left" if col == "live_retry_rate_pct" else "upper right"
        ax.legend(fontsize=8, loc=legend_loc)

        for bar in list(bars_base) + list(bars_retake):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        "Paired Comparison: Immediate Decision vs. One Optional Retake (Held-Out Subjects)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
