"""Linear SVM replay classifier with optional one-retake quality gate."""

from __future__ import annotations

import os
import time
from typing import Any

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features import (
    DEFAULT_FACE_SIZE,
    DEFAULT_GRID_SIZE,
    compute_quality_metrics,
    detect_and_normalize_face,
    extract_lbp_features,
    needs_retake,
)

LABEL_TO_INT: dict[str, int] = {"live": 0, "replay": 1}
INT_TO_LABEL: dict[int, str] = {0: "live", 1: "replay"}


class ReplayClassifier:
    """StandardScaler + LinearSVC anti-spoofing classifier on LBP features."""

    def __init__(
        self,
        lbp_mode: str = "block",
        grid_size: tuple[int, int] = DEFAULT_GRID_SIZE,
        target_size: tuple[int, int] = DEFAULT_FACE_SIZE,
        brightness_threshold: float = 80.0,
        sharpness_threshold: float = 80.0,
        c_value: float = 1.0,
        pre_cropped: bool = False,
    ) -> None:
        self.lbp_mode = lbp_mode
        self.grid_size = grid_size
        self.target_size = target_size
        self.brightness_threshold = float(brightness_threshold)
        self.sharpness_threshold = float(sharpness_threshold)
        self.c_value = float(c_value)
        self.pre_cropped = bool(pre_cropped)
        self.pipeline: Pipeline = self._build_pipeline(self.c_value)

    @staticmethod
    def _build_pipeline(c_value: float) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    LinearSVC(
                        C=float(c_value),
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=42,
                    ),
                ),
            ]
        )

    def fit(self, features: np.ndarray, labels: np.ndarray) -> ReplayClassifier:
        """Fit the StandardScaler + LinearSVC pipeline on LBP feature vectors."""
        y = np.asarray(labels, dtype=int)
        self.pipeline = self._build_pipeline(self.c_value)
        self.pipeline.fit(features, y)
        return self

    def fit_cv(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray | list[str],
        c_grid: tuple[float, ...] = (0.001, 0.005, 0.02, 0.1, 1.0),
    ) -> ReplayClassifier:
        """Select C via subject-disjoint GroupKFold CV on training subjects, then refit."""
        y = np.asarray(labels, dtype=int)
        grp = np.asarray(groups)
        n_splits = min(3, len(np.unique(grp)))
        if n_splits < 2:
            return self.fit(features, y)

        gkf = GroupKFold(n_splits=n_splits)
        best_c = self.c_value
        best_acer = float("inf")

        for c_val in c_grid:
            fold_acers: list[float] = []
            for tr_idx, va_idx in gkf.split(features, y, groups=grp):
                y_tr, y_va = y[tr_idx], y[va_idx]
                if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
                    continue
                pipe = self._build_pipeline(c_val)
                pipe.fit(features[tr_idx], y_tr)
                preds = pipe.predict(features[va_idx])
                apcer = float((preds[y_va == 1] == 0).mean())
                bpcer = float((preds[y_va == 0] == 1).mean())
                fold_acers.append(0.5 * (apcer + bpcer))
            if fold_acers:
                mean_acer = float(np.mean(fold_acers))
                if mean_acer < best_acer:
                    best_acer = mean_acer
                    best_c = float(c_val)

        self.c_value = best_c
        return self.fit(features, y)

    def predict_features(self, features: np.ndarray) -> tuple[str, float, float]:
        """Predict label ('live'/'replay'), raw SVM score, and inference latency (ms)."""
        start = time.perf_counter()
        feat_2d = np.asarray(features, dtype=np.float64).reshape(1, -1)
        score = float(self.pipeline.decision_function(feat_2d)[0])
        pred_int = int(self.pipeline.predict(feat_2d)[0])
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return INT_TO_LABEL[pred_int], score, elapsed_ms

    def _run_single_frame(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Extract face, quality metrics, LBP features, and classify one frame."""
        face_gray, bbox, cascade_detected = detect_and_normalize_face(
            image_bgr, target_size=self.target_size, pre_cropped=self.pre_cropped
        )
        quality = compute_quality_metrics(face_gray)
        feats = extract_lbp_features(
            face_gray, mode=self.lbp_mode, grid_size=self.grid_size
        )
        decision, score, _ = self.predict_features(feats)
        return {
            "decision": decision,
            "score": score,
            "quality": quality,
            "bbox": bbox,
            "cascade_detected": cascade_detected,
        }

    def predict_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Run full single-frame classification and report end-to-end latency in ms."""
        start = time.perf_counter()
        result = self._run_single_frame(image_bgr)
        result["time_ms"] = (time.perf_counter() - start) * 1000.0
        return result

    def predict_with_optional_retake(
        self,
        initial_bgr: np.ndarray,
        retake_bgr: np.ndarray | None = None,
        brightness_threshold: float | None = None,
        sharpness_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate quality on initial frame and use at most one retake if degraded."""
        b_thresh = self.brightness_threshold if brightness_threshold is None else float(brightness_threshold)
        s_thresh = self.sharpness_threshold if sharpness_threshold is None else float(sharpness_threshold)

        start = time.perf_counter()
        init_face, init_bbox, init_detected = detect_and_normalize_face(
            initial_bgr, target_size=self.target_size, pre_cropped=self.pre_cropped
        )
        init_quality = compute_quality_metrics(init_face)
        should_retake, reasons = needs_retake(init_quality, b_thresh, s_thresh)

        if should_retake and retake_bgr is not None:
            final_res = self._run_single_frame(retake_bgr)
            retake_triggered = True
        else:
            feats = extract_lbp_features(
                init_face, mode=self.lbp_mode, grid_size=self.grid_size
            )
            decision, score, _ = self.predict_features(feats)
            final_res = {
                "decision": decision,
                "score": score,
                "quality": init_quality,
                "bbox": init_bbox,
                "cascade_detected": init_detected,
            }
            retake_triggered = False

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "decision": final_res["decision"],
            "score": final_res["score"],
            "retake_triggered": retake_triggered,
            "retake_reasons": reasons,
            "initial_quality": init_quality,
            "final_quality": final_res["quality"],
            "bbox": final_res["bbox"],
            "cascade_detected": final_res["cascade_detected"],
            "time_ms": elapsed_ms,
        }

    def save(self, path: str) -> None:
        """Persist classifier and thresholds via joblib."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> ReplayClassifier:
        """Load a saved ReplayClassifier from disk."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ReplayClassifier in '{path}', got {type(obj).__name__}.")
        return obj
