"""Face detection, quality metrics, and LBP feature extraction (Chingovska et al., 2012)."""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

DEFAULT_FACE_SIZE: tuple[int, int] = (128, 128)
LBP_POINTS: int = 8
LBP_RADIUS: int = 1
LBP_METHOD: str = "nri_uniform"
LBP_N_BINS: int = 59
DEFAULT_GRID_SIZE: tuple[int, int] = (3, 3)


@lru_cache(maxsize=1)
def _get_face_cascade() -> cv2.CascadeClassifier | None:
    """Return OpenCV's frontal face Haar cascade if available, else None."""
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    data_mod = getattr(cv2, "data", None)
    cascades_dir = getattr(data_mod, "haarcascades", "") if data_mod is not None else ""
    cascade_path = os.path.join(cascades_dir, "haarcascade_frontalface_default.xml")
    if not cascade_path or not os.path.exists(cascade_path):
        return None
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return None
    return cascade


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale image to contiguous uint8 grayscale."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = np.squeeze(image)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def detect_and_normalize_face(
    image_bgr: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_FACE_SIZE,
    pre_cropped: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """Detect the largest face via Haar cascade (with central ROI fallback) and resize."""
    gray = _to_grayscale(image_bgr)
    height, width = gray.shape[:2]

    if pre_cropped:
        interp = (
            cv2.INTER_AREA
            if (height > target_size[1] or width > target_size[0])
            else cv2.INTER_LINEAR
        )
        face_gray = cv2.resize(gray, target_size, interpolation=interp)
        return face_gray, (0, 0, width, height), True

    cascade = _get_face_cascade()
    detected_by_cascade = False
    bbox = (0, 0, width, height)

    if cascade is not None and min(height, width) >= 40:
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
            bbox = (int(x), int(y), int(w), int(h))
            detected_by_cascade = True

    if not detected_by_cascade:
        x0 = int(0.20 * width)
        x1 = max(x0 + 1, int(0.80 * width))
        y0 = int(0.15 * height)
        y1 = max(y0 + 1, int(0.85 * height))
        bbox = (x0, y0, x1 - x0, y1 - y0)

    x, y, w, h = bbox
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(width, x + w)
    y1 = min(height, y + h)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        crop = gray

    interp = cv2.INTER_AREA if (crop.shape[0] > target_size[1] or crop.shape[1] > target_size[0]) else cv2.INTER_LINEAR
    face_gray = cv2.resize(crop, target_size, interpolation=interp)
    return face_gray, bbox, detected_by_cascade


def compute_quality_metrics(face_gray: np.ndarray) -> dict[str, float]:
    """Measure mean intensity (brightness) and Laplacian variance (sharpness)."""
    brightness = float(np.mean(face_gray))
    sharpness = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
    return {"brightness": brightness, "sharpness": sharpness}


def needs_retake(
    quality: dict[str, float],
    brightness_threshold: float,
    sharpness_threshold: float,
) -> tuple[bool, list[str]]:
    """Determine whether a capture fails brightness or sharpness thresholds."""
    reasons: list[str] = []
    if quality["brightness"] < brightness_threshold:
        reasons.append("low_brightness")
    if quality["sharpness"] < sharpness_threshold:
        reasons.append("low_sharpness")
    return (len(reasons) > 0, reasons)


def _lbp_histogram(patch: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute an L1-normalized LBP histogram over integer bin edges [0, n_bins]."""
    hist, _ = np.histogram(patch.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    hist_f = hist.astype(np.float64)
    return hist_f / (hist_f.sum() + 1e-7)


def extract_lbp_features(
    face_gray: np.ndarray,
    mode: str = "block",
    grid_size: tuple[int, int] = DEFAULT_GRID_SIZE,
    radius: int = LBP_RADIUS,
    n_points: int = LBP_POINTS,
) -> np.ndarray:
    """Extract uniform LBP histogram features ('image' for 59-dim, 'block' for 3x3=531-dim)."""
    lbp = local_binary_pattern(face_gray, P=n_points, R=radius, method=LBP_METHOD)
    n_bins = n_points * (n_points - 1) + 3 if LBP_METHOD == "nri_uniform" else LBP_N_BINS

    if mode == "image":
        return _lbp_histogram(lbp, n_bins)

    if mode == "block":
        rows, cols = grid_size
        row_edges = np.linspace(0, lbp.shape[0], rows + 1, dtype=int)
        col_edges = np.linspace(0, lbp.shape[1], cols + 1, dtype=int)
        blocks = [
            _lbp_histogram(lbp[row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]], n_bins)
            for r in range(rows)
            for c in range(cols)
        ]
        return np.concatenate(blocks, axis=0)

    raise ValueError(f"Unknown LBP mode '{mode}'. Expected 'block' or 'image'.")
