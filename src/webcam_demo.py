"""Interactive OpenCV webcam demo for selfie capture with at-most-one retake."""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.features import compute_quality_metrics, detect_and_normalize_face, needs_retake
from src.model import ReplayClassifier


def _draw_overlay(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    quality: dict[str, float],
    b_thresh: float,
    s_thresh: float,
    status_lines: list[tuple[str, tuple[int, int, int]]],
) -> np.ndarray:
    """Render face bounding box, quality indicators, and prompt/decision banner."""
    canvas = frame.copy()
    x, y, w, h = bbox
    bright_ok = quality["brightness"] >= b_thresh
    sharp_ok = quality["sharpness"] >= s_thresh
    box_color = (60, 200, 60) if (bright_ok and sharp_ok) else (0, 165, 255)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 105), (25, 25, 25), -1)
    q_text = (
        f"Brightness: {quality['brightness']:.1f} (min {b_thresh:.1f})   |   "
        f"Sharpness: {quality['sharpness']:.1f} (min {s_thresh:.1f})"
    )
    cv2.putText(canvas, q_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    for idx, (text, color) in enumerate(status_lines[:2]):
        cv2.putText(
            canvas,
            text,
            (12, 56 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_single_image(
    clf: ReplayClassifier,
    image_path: str,
    b_thresh: float,
    s_thresh: float,
) -> None:
    """Evaluate a single static image without opening a webcam."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    res = clf.predict_with_optional_retake(
        img, retake_bgr=None, brightness_threshold=b_thresh, sharpness_threshold=s_thresh
    )
    print(
        f"Image: {image_path} | Decision: {res['decision'].upper()} (score={res['score']:+.3f}) | "
        f"Brightness={res['initial_quality']['brightness']:.1f}, "
        f"Sharpness={res['initial_quality']['sharpness']:.1f} | "
        f"Reasons={res['retake_reasons']} | Time={res['time_ms']:.2f} ms"
    )


def run_webcam(
    clf: ReplayClassifier,
    camera_index: int,
    b_thresh: float,
    s_thresh: float,
) -> None:
    """Run interactive webcam capture loop with at most one optional retake."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")

    state = "READY"  # READY -> RETAKE_PROMPT -> RESULT
    initial_frame: np.ndarray | None = None
    last_result: dict | None = None
    retake_guidance: str = ""

    print("Webcam Demo Controls: [SPACE] Capture / Retake | [R] Reset | [Q / ESC] Quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            face_gray, bbox, _ = detect_and_normalize_face(frame, target_size=clf.target_size)
            live_quality = compute_quality_metrics(face_gray)

            if state == "READY":
                status_lines = [
                    ("State: READY - Press [SPACE] to capture selfie", (255, 255, 255)),
                    ("Controls: [R] Reset   [Q/ESC] Quit", (190, 190, 190)),
                ]
            elif state == "RETAKE_PROMPT":
                status_lines = [
                    (f"RETAKE REQUESTED (1 max): {retake_guidance}", (0, 190, 255)),
                    ("Press [SPACE] to capture your 1 retake", (255, 255, 255)),
                ]
            else:
                assert last_result is not None
                dec = last_result["decision"].upper()
                dec_color = (60, 220, 80) if dec == "LIVE" else (60, 60, 240)
                retake_tag = "Retake used" if last_result["retake_triggered"] else "Immediate"
                status_lines = [
                    (
                        f"Decision: {dec} (score={last_result['score']:+.2f}, {retake_tag}, {last_result['time_ms']:.1f} ms)",
                        dec_color,
                    ),
                    ("Press [R] for a new trial or [Q/ESC] to quit", (210, 210, 210)),
                ]

            overlay = _draw_overlay(frame, bbox, live_quality, b_thresh, s_thresh, status_lines)
            cv2.imshow("IPA Selfie Replay Detection (Max 1 Retake)", overlay)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                state = "READY"
                initial_frame = None
                last_result = None
                retake_guidance = ""
                continue

            if key == 32:  # SPACE
                if state == "READY":
                    should_retake, reasons = needs_retake(live_quality, b_thresh, s_thresh)
                    if not should_retake:
                        last_result = clf.predict_with_optional_retake(
                            frame,
                            retake_bgr=None,
                            brightness_threshold=b_thresh,
                            sharpness_threshold=s_thresh,
                        )
                        state = "RESULT"
                    else:
                        initial_frame = frame.copy()
                        hints = []
                        if "low_brightness" in reasons:
                            hints.append("Too dark - add light")
                        if "low_sharpness" in reasons:
                            hints.append("Too blurry - hold steady")
                        retake_guidance = " & ".join(hints)
                        state = "RETAKE_PROMPT"
                elif state == "RETAKE_PROMPT" and initial_frame is not None:
                    last_result = clf.predict_with_optional_retake(
                        initial_frame,
                        retake_bgr=frame.copy(),
                        brightness_threshold=b_thresh,
                        sharpness_threshold=s_thresh,
                    )
                    state = "RESULT"
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive webcam replay detection demo.")
    parser.add_argument("--model", default="outputs/replay_svm.joblib", help="Trained ReplayClassifier path.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--brightness-thresh", type=float, default=None, help="Override brightness threshold.")
    parser.add_argument("--sharpness-thresh", type=float, default=None, help="Override sharpness threshold.")
    parser.add_argument("--image", default=None, help="Optional static image path for non-webcam testing.")
    args = parser.parse_args()

    clf = ReplayClassifier.load(args.model)
    b_thresh = clf.brightness_threshold if args.brightness_thresh is None else args.brightness_thresh
    s_thresh = clf.sharpness_threshold if args.sharpness_thresh is None else args.sharpness_thresh

    if args.image:
        run_single_image(clf, args.image, b_thresh, s_thresh)
    else:
        run_webcam(clf, args.camera, b_thresh, s_thresh)


if __name__ == "__main__":
    main()
