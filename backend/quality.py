import math
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .schemas import QualityMetrics

# Soft-saturation constant for Laplacian variance normalization.
KAPPA = 150.0
# Working width for deterministic CV scoring (long edge).
WORKING_WIDTH = 1024

# Default auto-flag thresholds.
BLUR_THRESHOLD = 60.0
OVEREXPOSED_HIGHLIGHT_RATIO = 0.15
UNDEREXPOSED_SHADOW_RATIO = 0.25


def _load_grayscale(image_path: str) -> np.ndarray:
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")
    return np.array(img)


def _resize_long_edge(img: np.ndarray, max_width: int = WORKING_WIDTH) -> np.ndarray:
    h, w = img.shape[:2]
    if max(w, h) <= max_width:
        return img
    scale = max_width / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _laplacian_variance_tiled(gray: np.ndarray) -> Tuple[float, float]:
    """Full-frame Laplacian variance plus tiled top-2 average (bokeh-safe)."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    full_var = float(lap.var())

    h, w = gray.shape
    gh, gw = max(1, h // 3), max(1, w // 3)
    tile_vars = []
    for y in range(0, h, gh):
        for x in range(0, w, gw):
            tile = lap[y:y + gh, x:x + gw]
            if tile.size > 0:
                tile_vars.append(float(tile.var()))
    tile_vars.sort(reverse=True)
    top2_avg = float(np.mean(tile_vars[:2])) if tile_vars else full_var
    return full_var, top2_avg


def _exposure_ratios(gray: np.ndarray) -> Tuple[float, float]:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    if total == 0:
        return 0.0, 0.0
    shadow_ratio = float(hist[0:6].sum() / total)
    highlight_ratio = float(hist[250:256].sum() / total)
    return shadow_ratio, highlight_ratio


def _rms_contrast(gray: np.ndarray) -> float:
    norm = gray.astype(np.float64) / 255.0
    return float(norm.std())


def score_image(image_path: str) -> QualityMetrics:
    gray = _load_grayscale(image_path)
    gray = _resize_long_edge(gray)

    full_var, top2_var = _laplacian_variance_tiled(gray)
    shadow_ratio, highlight_ratio = _exposure_ratios(gray)
    contrast = _rms_contrast(gray)

    # Normalize sharpness with soft saturation so noise doesn't dominate.
    sharpness_norm = top2_var / (top2_var + KAPPA)
    sharpness_norm = min(1.0, max(0.0, sharpness_norm))

    clip_penalty = min(1.0, shadow_ratio + highlight_ratio)
    contrast_norm = min(1.0, contrast)

    composite = 100.0 * (
        0.60 * sharpness_norm
        + 0.25 * (1.0 - clip_penalty)
        + 0.15 * contrast_norm
    )
    composite = min(100.0, max(0.0, composite))

    return QualityMetrics(
        laplacian_var=full_var,
        sharpness_norm=sharpness_norm,
        shadow_clip_ratio=shadow_ratio,
        highlight_clip_ratio=highlight_ratio,
        rms_contrast=contrast_norm,
        composite_score=composite,
        is_blurry=full_var < BLUR_THRESHOLD,
        is_overexposed=highlight_ratio > OVEREXPOSED_HIGHLIGHT_RATIO,
        is_underexposed=shadow_ratio > UNDEREXPOSED_SHADOW_RATIO,
    )
