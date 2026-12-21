"""Lightweight numpy-only image quality diagnostics (no OpenCV dependency)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .schemas import ImageQualityReport


def analyze_image_quality(
    image: Image.Image,
    blur_warn_threshold: float = 120.0,
    blur_severe_threshold: float = 35.0,
    contrast_warn_threshold: float = 32.0,
) -> ImageQualityReport:
    """Estimate sharpness, contrast, exposure, and clipping on a document scan."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape

    # 3x3 discrete Laplacian (pure numpy)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    blur_score = float(np.var(lap)) if lap.size else 0.0
    contrast_std = float(np.std(gray))
    mean_brightness = float(np.mean(gray))
    clipped_ratio = float(np.mean((gray <= 5) | (gray >= 250)))

    warnings: list[str] = []
    # Normalize component scores to [0, 1]
    sharpness_norm = min(1.0, blur_score / max(blur_warn_threshold * 2.5, 1.0))
    contrast_norm = min(1.0, contrast_std / 55.0)
    exposure_norm = max(0.0, 1.0 - abs(mean_brightness - 220.0) / 160.0)

    if blur_score < blur_severe_threshold:
        warnings.append(f"Severe blur detected (Laplacian var={blur_score:.1f})")
    elif blur_score < blur_warn_threshold:
        warnings.append(f"Moderate blur detected (Laplacian var={blur_score:.1f})")

    if contrast_std < contrast_warn_threshold:
        warnings.append(f"Low contrast / faded scan (std={contrast_std:.1f})")

    if mean_brightness < 110.0:
        warnings.append(f"Underexposed/dark scan (mean={mean_brightness:.1f})")

    if w < 450 or h < 450:
        warnings.append(f"Low resolution ({w}x{h})")

    quality_score = float(
        np.clip(0.50 * sharpness_norm + 0.30 * contrast_norm + 0.20 * exposure_norm, 0.0, 1.0)
    )

    return ImageQualityReport(
        width=w,
        height=h,
        blur_score=round(blur_score, 2),
        contrast_std=round(contrast_std, 2),
        mean_brightness=round(mean_brightness, 2),
        clipped_ratio=round(clipped_ratio, 4),
        quality_score=round(quality_score, 4),
        warnings=warnings,
    )
