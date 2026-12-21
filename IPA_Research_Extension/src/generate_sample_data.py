"""Synthetic paired dataset generator for phone-screen replay detection experiments."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

CONDITIONS: tuple[str, ...] = ("normal_light", "dim_light", "mild_blur")
CLASSES: tuple[str, ...] = ("live", "replay")


@dataclass(frozen=True)
class SubjectProfile:
    """Subject-specific facial geometry and appearance parameters."""

    skin_bgr: tuple[float, float, float]
    bg_bgr: tuple[float, float, float]
    hair_bgr: tuple[float, float, float]
    rx: float
    ry: float
    eye_dx: float
    eye_y: float
    eye_r: float
    nose_len: float
    mouth_w: float
    mouth_y: float
    brow_thick: int


def _sample_subject_profile(rng: np.random.Generator) -> SubjectProfile:
    """Create a distinct deterministic appearance profile for one participant."""
    tone = rng.uniform(0.65, 1.05)
    skin_bgr = (
        float(np.clip(138 * tone + rng.uniform(-10, 10), 90, 210)),
        float(np.clip(168 * tone + rng.uniform(-10, 10), 110, 225)),
        float(np.clip(208 * tone + rng.uniform(-10, 10), 135, 240)),
    )
    bg_base = rng.uniform(95, 155)
    bg_bgr = (
        float(bg_base + rng.uniform(-15, 15)),
        float(bg_base + rng.uniform(-15, 15)),
        float(bg_base + rng.uniform(-15, 15)),
    )
    hair_shade = rng.uniform(25, 75)
    hair_bgr = (hair_shade, hair_shade + 8.0, hair_shade + 16.0)
    return SubjectProfile(
        skin_bgr=skin_bgr,
        bg_bgr=bg_bgr,
        hair_bgr=hair_bgr,
        rx=float(rng.uniform(56, 65)),
        ry=float(rng.uniform(74, 84)),
        eye_dx=float(rng.uniform(21, 27)),
        eye_y=float(rng.uniform(-18, -12)),
        eye_r=float(rng.uniform(5.5, 7.5)),
        nose_len=float(rng.uniform(22, 29)),
        mouth_w=float(rng.uniform(18, 25)),
        mouth_y=float(rng.uniform(30, 38)),
        brow_thick=int(rng.integers(2, 5)),
    )


def _render_base_face(
    profile: SubjectProfile,
    rng: np.random.Generator,
    size: int = 256,
) -> np.ndarray:
    """Render a 256x256 BGR portrait with natural shading and slight trial pose jitter."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size * 0.5 + float(rng.uniform(-6.0, 6.0))
    cy = size * 0.52 + float(rng.uniform(-6.0, 6.0))
    scale = float(rng.uniform(0.95, 1.05))
    rx = profile.rx * scale
    ry = profile.ry * scale

    # Soft studio background gradient
    bg = np.zeros((size, size, 3), dtype=np.float32)
    grad = 1.0 - 0.18 * (((xx - cx) ** 2 + (yy - cy) ** 2) / ((size * 0.65) ** 2))
    for ch in range(3):
        bg[:, :, ch] = profile.bg_bgr[ch] * np.clip(grad, 0.72, 1.05)

    # Neck/shoulders silhouette
    img = bg.copy()
    cv2.ellipse(
        img,
        (int(round(cx)), int(round(cy + ry * 1.15))),
        (int(round(rx * 1.25)), int(round(ry * 0.65))),
        0,
        0,
        360,
        (75, 85, 105),
        -1,
    )
    cv2.rectangle(
        img,
        (int(round(cx - rx * 0.35)), int(round(cy + ry * 0.65))),
        (int(round(cx + rx * 0.35)), int(round(cy + ry * 1.08))),
        tuple(c * 0.88 for c in profile.skin_bgr),
        -1,
    )

    # Hair crown behind face oval
    cv2.ellipse(
        img,
        (int(round(cx)), int(round(cy - ry * 0.22))),
        (int(round(rx * 1.06)), int(round(ry * 0.92))),
        0,
        0,
        360,
        profile.hair_bgr,
        -1,
    )

    # 3D-like Lambertian shading on skin oval
    nx = (xx - cx) / max(rx, 1.0)
    ny = (yy - cy) / max(ry, 1.0)
    dist2 = nx * nx + ny * ny
    face_mask = np.clip(1.0 - (dist2 - 0.92) / 0.08, 0.0, 1.0)
    light_dir = np.clip(1.04 - 0.22 * dist2 - 0.08 * ny + 0.06 * nx, 0.72, 1.08)

    # Organic fine skin pore micro-texture (zero-mean)
    raw_pores = rng.normal(0.0, 6.0, size=(size, size)).astype(np.float32)
    pores = cv2.GaussianBlur(raw_pores, (3, 3), 0.65)

    for ch in range(3):
        skin_layer = profile.skin_bgr[ch] * light_dir + pores * 0.65
        img[:, :, ch] = img[:, :, ch] * (1.0 - face_mask) + skin_layer * face_mask

    # Eyes, brows, nose, and mouth features
    eye_y = int(round(cy + profile.eye_y * scale))
    for side in (-1.0, 1.0):
        ex = int(round(cx + side * profile.eye_dx * scale))
        er_x = max(4, int(round(profile.eye_r * 1.45 * scale)))
        er_y = max(3, int(round(profile.eye_r * 0.82 * scale)))
        cv2.ellipse(img, (ex, eye_y), (er_x, er_y), 0, 0, 360, (238, 238, 242), -1)
        cv2.circle(img, (ex, eye_y), max(2, int(round(profile.eye_r * 0.55 * scale))), (48, 42, 38), -1)
        cv2.circle(img, (ex - 1, eye_y - 1), 1, (245, 245, 245), -1)
        # Eyebrow
        brow_y = eye_y - max(7, int(round(10 * scale)))
        cv2.line(
            img,
            (ex - er_x - 2, brow_y + 1),
            (ex + er_x + 2, brow_y - 1),
            profile.hair_bgr,
            profile.brow_thick,
            cv2.LINE_AA,
        )

    # Nose bridge & nostrils
    nose_top = int(round(eye_y + 4))
    nose_bot = int(round(eye_y + profile.nose_len * scale))
    nose_color = tuple(c * 0.80 for c in profile.skin_bgr)
    cv2.line(img, (int(round(cx)), nose_top), (int(round(cx)), nose_bot), nose_color, 2, cv2.LINE_AA)
    cv2.ellipse(img, (int(round(cx)), nose_bot + 2), (7, 3), 0, 0, 180, nose_color, 2, cv2.LINE_AA)

    # Mouth
    my = int(round(cy + profile.mouth_y * scale))
    mw = int(round(profile.mouth_w * scale))
    lip_color = (profile.skin_bgr[0] * 0.62, profile.skin_bgr[1] * 0.58, profile.skin_bgr[2] * 0.78)
    cv2.ellipse(img, (int(round(cx)), my), (mw, 5), 0, 0, 360, lip_color, -1, cv2.LINE_AA)
    cv2.line(img, (int(round(cx)) - mw + 2, my), (int(round(cx)) + mw - 2, my), (65, 55, 65), 1, cv2.LINE_AA)

    # Subtle rotation jitter
    angle = float(rng.uniform(-4.0, 4.0))
    mat = cv2.getRotationMatrix2D((size * 0.5, size * 0.5), angle, 1.0)
    img = cv2.warpAffine(img, mat, (size, size), borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(img, 0, 255).astype(np.float32)


def _apply_class_appearance(
    base_img: np.ndarray,
    label: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply either natural live camera grain or phone-screen replay artifacts."""
    h, w = base_img.shape[:2]
    if label == "live":
        # Natural camera micro-texture and organic skin grain (matched sharpness range)
        micro = rng.normal(0.0, 3.8, size=(h, w, 1)).astype(np.float32)
        micro_3 = np.repeat(micro, 3, axis=2)
        out = base_img + micro_3
        return np.clip(out, 0, 255).astype(np.float32)

    if label == "replay":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # 1. Phone screen sub-pixel / moire interference pattern (zero-mean, high-frequency)
        pitch = float(rng.uniform(2.9, 4.1))
        theta = float(rng.uniform(-0.45, 0.45))
        u = xx * np.cos(theta) + yy * np.sin(theta)
        v = -xx * np.sin(theta) + yy * np.cos(theta)
        moire = (
            np.sin(2.0 * np.pi * u / pitch + float(rng.uniform(0, 2 * np.pi)))
            + 0.70 * np.cos(2.0 * np.pi * v / (pitch * 1.12) + float(rng.uniform(0, 2 * np.pi)))
        )
        amp = float(rng.uniform(6.0, 8.5))
        moire_bgr = np.stack(
            [moire * amp * 1.05, moire * amp * 0.90, moire * amp * 1.00], axis=-1
        )

        # 2. Subtle randomized phone-glass reflection (zero-mean, varying angle/position)
        g_angle = float(rng.uniform(0.0, np.pi))
        g_pos = float(rng.uniform(0.25, 0.75)) * h
        glare_coord = (xx * np.cos(g_angle) + yy * np.sin(g_angle) - g_pos) / float(rng.uniform(22.0, 34.0))
        glare = np.exp(-0.5 * glare_coord ** 2) * float(rng.uniform(4.0, 9.0))
        glare_centered = glare - float(np.mean(glare))

        # 3. Mild screen color cast (keep overall brightness aligned with live)
        out = base_img + moire_bgr + glare_centered[:, :, None]
        out[:, :, 0] *= float(rng.uniform(1.01, 1.04))
        out[:, :, 2] *= float(rng.uniform(0.96, 0.99))

        # 4. JPEG re-encoding pass typical of replayed video + screen capture
        enc_u8 = np.clip(out, 0, 255).astype(np.uint8)
        quality = int(rng.integers(45, 65))
        ok, buf = cv2.imencode(".jpg", enc_u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.float32)

    raise ValueError(f"Unknown label '{label}'.")


def _apply_condition(
    img: np.ndarray,
    condition: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply symmetric capture degradation symmetrically to both live and replay."""
    if condition == "normal_light":
        noise = rng.normal(0.0, float(rng.uniform(1.5, 2.5)), size=img.shape).astype(np.float32)
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    if condition == "dim_light":
        # Low exposure reduces brightness below threshold and adds ISO shot/read noise
        exposure = float(rng.uniform(0.27, 0.38))
        iso_sigma = float(rng.uniform(8.5, 12.5))
        dark = img * exposure + rng.normal(0.0, iso_sigma, size=img.shape).astype(np.float32)
        return np.clip(dark, 0, 255).astype(np.uint8)

    if condition == "mild_blur":
        # Optical defocus blur smears fine LBP texture and drops Laplacian variance
        sigma = float(rng.uniform(2.3, 3.1))
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        noise = rng.normal(0.0, float(rng.uniform(3.2, 4.8)), size=img.shape).astype(np.float32)
        return np.clip(blurred + noise, 0, 255).astype(np.uint8)

    raise ValueError(f"Unknown condition '{condition}'.")


def generate_dataset(
    output_dir: str = "data",
    n_subjects: int = 20,
    trials_per_condition: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a subject-structured synthetic paired dataset and save manifest.csv."""
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)
    records: list[dict[str, object]] = []

    for subj_idx in range(1, n_subjects + 1):
        subject_id = f"subject_{subj_idx:02d}"
        profile = _sample_subject_profile(rng)

        for label in CLASSES:
            class_dir = os.path.join(output_dir, subject_id, label)
            os.makedirs(class_dir, exist_ok=True)

            for condition in CONDITIONS:
                for trial_idx in range(1, trials_per_condition + 1):
                    # Initial capture under the trial's condition
                    base_init = _render_base_face(profile, rng)
                    app_init = _apply_class_appearance(base_init, label, rng)
                    init_img = _apply_condition(app_init, condition, rng)

                    # Paired optional retake frame:
                    # For normal_light, another normal_light capture;
                    # For dim/blur, user improves conditions ~88% of the time, ~12% remains degraded
                    base_retake = _render_base_face(profile, rng)
                    app_retake = _apply_class_appearance(base_retake, label, rng)
                    if condition == "normal_light":
                        retake_cond = "normal_light"
                    else:
                        retake_cond = "normal_light" if rng.random() < 0.88 else condition
                    retake_img = _apply_condition(app_retake, retake_cond, rng)

                    stem = f"{condition}_{trial_idx:02d}"
                    init_path = os.path.join(class_dir, f"{stem}_initial.png")
                    retake_path = os.path.join(class_dir, f"{stem}_retake.png")
                    cv2.imwrite(init_path, init_img)
                    cv2.imwrite(retake_path, retake_img)

                    records.append(
                        {
                            "subject_id": subject_id,
                            "label": label,
                            "condition": condition,
                            "trial_id": trial_idx,
                            "initial_path": os.path.relpath(init_path, output_dir),
                            "retake_path": os.path.relpath(retake_path, output_dir),
                        }
                    )

    manifest_df = pd.DataFrame(records)
    manifest_path = os.path.join(output_dir, "manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)
    return manifest_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paired synthetic replay dataset.")
    parser.add_argument("--output-dir", default="data", help="Output dataset directory.")
    parser.add_argument("--subjects", type=int, default=20, help="Number of subjects.")
    parser.add_argument("--trials", type=int, default=6, help="Trials per class/condition/subject.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = generate_dataset(
        output_dir=args.output_dir,
        n_subjects=args.subjects,
        trials_per_condition=args.trials,
        seed=args.seed,
    )
    print(f"Generated {len(df)} paired trials across {args.subjects} subjects in '{args.output_dir}'.")


if __name__ == "__main__":
    main()
