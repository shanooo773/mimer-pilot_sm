"""Phase 3 descriptors and classifier; original Phase 1/2 modules remain unchanged."""
from __future__ import annotations
import time
import cv2
import numpy as np
from skimage.feature import hog
from src.features import (detect_and_normalize_face, extract_lbp_features,
                          compute_quality_metrics, needs_retake)
from src.model import ReplayClassifier

CONFIGURATIONS = {
    "F0": {"name": "Original grayscale spatial LBP", "dimensions": 531, "normalization": "Original per-cell L1 histograms; unchanged"},
    "F1": {"name": "YCbCr spatial LBP", "dimensions": 1593, "normalization": "Original per-cell L1; each channel L2 normalized; concatenated / sqrt(3)"},
    "F2": {"name": "HOG", "dimensions": 8100, "normalization": "9 bins, 8x8 pixels/cell, 2x2 cells/block, L2-Hys, transform_sqrt=False"},
    "F3": {"name": "Grayscale LBP + HOG", "dimensions": 8631, "normalization": "Independently L2-normalize original LBP and HOG; concatenate / sqrt(2)"},
}
C_GRID = (0.001, 0.005, 0.02, 0.1, 1.0)


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector.copy()


def descriptor(image, configuration, gray=None):
    """BGR input. Grayscale path is byte-for-byte original pre_cropped=True."""
    if configuration not in CONFIGURATIONS:
        raise ValueError("Unknown feature configuration")
    if gray is None:
        gray, _, _ = detect_and_normalize_face(image, pre_cropped=True)
    if configuration == "F0":
        return extract_lbp_features(gray, mode="block")
    if configuration == "F1":
        height, width = image.shape[:2]
        interpolation = cv2.INTER_AREA if height > 128 or width > 128 else cv2.INTER_LINEAR
        color = cv2.resize(image, (128,128), interpolation=interpolation)
        # OpenCV YCrCb storage order is explicitly reordered to Y, Cb, Cr.
        ycrcb = cv2.cvtColor(color, cv2.COLOR_BGR2YCrCb)
        return np.concatenate([unit(extract_lbp_features(ycrcb[:,:,i], mode="block"))
                               for i in (0,2,1)]) / np.sqrt(3)
    h = np.asarray(hog(gray, orientations=9, pixels_per_cell=(8,8),
                       cells_per_block=(2,2), block_norm="L2-Hys", transform_sqrt=False,
                       feature_vector=True, channel_axis=None), dtype=np.float64)
    if configuration == "F2":
        return h
    return np.concatenate([unit(extract_lbp_features(gray, mode="block")), unit(h)]) / np.sqrt(2)


class FeatureClassifier(ReplayClassifier):
    """Inherited, unchanged scaler, LinearSVC and training-only C selection."""
    def __init__(self, configuration="F0", **kwargs):
        super().__init__(pre_cropped=True, **kwargs)
        self.configuration = configuration
        self.timings = []

    def _classify(self, image, gray):
        start = time.perf_counter()
        vector = descriptor(image, self.configuration, gray)
        feature_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        decision, score, _ = self.predict_features(vector)
        classifier_ms = (time.perf_counter()-start)*1000
        return decision, score, feature_ms, classifier_ms

    def predict_image(self, image_bgr):
        start = time.perf_counter()
        gray, bbox, detected = detect_and_normalize_face(image_bgr, pre_cropped=True)
        quality = compute_quality_metrics(gray)
        decision, score, feature_ms, classifier_ms = self._classify(image_bgr, gray)
        elapsed = (time.perf_counter()-start)*1000
        self.timings.append(dict(method="Baseline (No Retake)", score=score, feature_ms=feature_ms,
                                 classifier_ms=classifier_ms, complete_ms=elapsed))
        return dict(decision=decision, score=score, quality=quality, bbox=bbox,
                    cascade_detected=detected, time_ms=elapsed)

    def predict_with_optional_retake(self, initial_bgr, retake_bgr=None,
                                     brightness_threshold=None, sharpness_threshold=None):
        start = time.perf_counter()
        gray, bbox, detected = detect_and_normalize_face(initial_bgr, pre_cropped=True)
        quality = compute_quality_metrics(gray)
        b = self.brightness_threshold if brightness_threshold is None else brightness_threshold
        s = self.sharpness_threshold if sharpness_threshold is None else sharpness_threshold
        should, reasons = needs_retake(quality, b, s)
        triggered = bool(should and retake_bgr is not None)
        final_quality = quality
        image = initial_bgr
        if triggered:
            image = retake_bgr
            gray, bbox, detected = detect_and_normalize_face(image, pre_cropped=True)
            final_quality = compute_quality_metrics(gray)
        decision, score, feature_ms, classifier_ms = self._classify(image, gray)
        elapsed = (time.perf_counter()-start)*1000
        self.timings.append(dict(method="One Optional Retake", score=score, feature_ms=feature_ms,
                                 classifier_ms=classifier_ms, complete_ms=elapsed))
        return dict(decision=decision, score=score, retake_triggered=triggered, retake_reasons=reasons,
                    initial_quality=quality, final_quality=final_quality, bbox=bbox,
                    cascade_detected=detected, time_ms=elapsed)
