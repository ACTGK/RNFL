"""Sliding Top-5 localized evidence aggregation.

The detected region (probability map thresholded at 0.5) is sampled with
fixed-size 64x64 windows at a stride of 32 pixels over its bounding box.
Windows with non-zero overlap are measured, ranked in ascending order of
narrow-ring relative reflectance (ties broken by overlap, then y, then x),
and the five highest-ranked windows are aggregated with a NaN-aware
element-wise median.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .biomarkers import FEATURE_COLUMNS, _nan_median, _polar_valid_mask, crop_square, measure_region
from .preprocessing import ImageContext

WINDOW_SIZE = 64
STRIDE = 32
TOP_K = 5

# Prespecified per-window ranking measurement. It is used only to select
# windows and never as a classifier output; a stable geometry tie-break makes
# reruns reproducible.
RANK_FEATURE = "relative_reflectance"


def decode_mask(raw: np.ndarray) -> np.ndarray:
    """Binary 0/1 masks stay binary; 8-bit hard masks use >= 128 (rejects JPEG halos)."""
    if raw is None or raw.ndim != 2:
        raise ValueError("Missing or non-grayscale mask")
    if raw.max(initial=0) <= 1:
        return raw > 0
    return raw >= 128


def _geometry(mask: np.ndarray, image_id: str) -> dict:
    """Compute bounding box, centroid and connected-component statistics."""
    binary = (mask > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    ys, xs = np.nonzero(binary)
    if not len(xs):
        return {
            "image_id": image_id, "area": 0, "centroid_x": float("nan"),
            "centroid_y": float("nan"), "bbox_x0": float("nan"),
            "bbox_y0": float("nan"), "bbox_x1": float("nan"),
            "bbox_y1": float("nan"), "component_count": 0,
            "largest_component_area": 0,
        }
    return {
        "image_id": image_id, "area": len(xs),
        "centroid_x": float(xs.mean()), "centroid_y": float(ys.mean()),
        "bbox_x0": int(xs.min()), "bbox_y0": int(ys.min()),
        "bbox_x1": int(xs.max()) + 1, "bbox_y1": int(ys.max()) + 1,
        "component_count": count - 1,
        "largest_component_area": int(stats[1:, cv2.CC_STAT_AREA].max()),
    }


def _window_positions(start: int, stop: int, dimension: int) -> list[int]:
    """Cover a mask's extent with fixed-size windows, including its far edge."""
    if dimension <= WINDOW_SIZE:
        return [0]
    low = max(0, min(start, dimension - WINDOW_SIZE))
    high = max(0, min(stop - WINDOW_SIZE, dimension - WINDOW_SIZE))
    positions = list(range(low, high + 1, STRIDE))
    if not positions or positions[-1] != high:
        positions.append(high)
    return positions


def _windows(mask: np.ndarray, geometry: dict) -> list[dict]:
    """Retain only 64x64 windows with nonzero segmentation overlap."""
    rows = []
    for y in _window_positions(geometry["bbox_y0"], geometry["bbox_y1"], mask.shape[0]):
        for x in _window_positions(geometry["bbox_x0"], geometry["bbox_x1"], mask.shape[1]):
            overlap = int(np.count_nonzero(mask[y:y + WINDOW_SIZE, x:x + WINDOW_SIZE]))
            if overlap:
                rows.append({
                    "x": x, "y": y, "overlap_pixels": overlap,
                    "overlap_fraction": overlap / (WINDOW_SIZE * WINDOW_SIZE),
                })
    return rows


def window_features(context: ImageContext, mask: np.ndarray, polar_valid: np.ndarray,
                    columns: list[str] = list(FEATURE_COLUMNS)) -> list[dict]:
    """Measure overlapping windows against the prepared full-frame fundus."""
    source = (mask > 0).astype(np.uint8)
    if not np.any(source):
        raise ValueError("Cannot extract windows from an empty source mask")
    geometry = _geometry(source, "")
    windows = _windows(source, geometry)
    if not windows:
        raise ValueError("Non-empty source mask produced no overlapping windows")
    results = []
    for window in windows:
        x, y = int(window["x"]), int(window["y"])
        local = np.zeros_like(source)
        local[y:y + WINDOW_SIZE, x:x + WINDOW_SIZE] = source[
            y:y + WINDOW_SIZE, x:x + WINDOW_SIZE
        ]
        patch = crop_square(local, x + WINDOW_SIZE // 2, y + WINDOW_SIZE // 2, WINDOW_SIZE)
        if not np.any(patch):
            raise ValueError("Overlapping window has an empty measurement patch")
        values = measure_region(
            context, local, patch, x + WINDOW_SIZE // 2, y + WINDOW_SIZE // 2,
            WINDOW_SIZE, polar_valid,
        )
        results.append({
            "x": x, "y": y, "overlap_pixels": int(window["overlap_pixels"]),
            "features": {name: float(values.get(name, float("nan"))) for name in columns},
        })
    return results


def rank_windows(windows: list[dict]) -> list[dict]:
    """Ascending narrow-ring relative reflectance; missing values rank last.

    Ties are broken by larger overlap with the detected region, then by the
    window position in the sampling grid (y, then x).
    """
    ranked = sorted(windows, key=lambda w: (
        not math.isfinite(w["features"][RANK_FEATURE]),
        w["features"][RANK_FEATURE] if math.isfinite(w["features"][RANK_FEATURE]) else math.inf,
        -w["overlap_pixels"], w["y"], w["x"],
    ))
    for rank, window in enumerate(ranked, 1):
        window["rank"] = rank
    return ranked


def aggregate_top_k(windows: list[dict], columns: list[str] = list(FEATURE_COLUMNS),
                    k: int = TOP_K) -> dict[str, float]:
    """NaN-aware element-wise median over the ``k`` highest-ranked windows."""
    selected = rank_windows(list(windows))[:k]
    for window in selected:
        window["selected"] = True
    return {
        feature: _nan_median(row["features"][feature] for row in selected)
        for feature in columns
    }


def aggregate_regions(vectors: list[dict[str, float]],
                      columns: list[str] = list(FEATURE_COLUMNS)) -> dict[str, float]:
    """Combine several region vectors of one image with a NaN-aware median."""
    return {column: _nan_median(row[column] for row in vectors) for column in columns}


def image_feature_vector(context: ImageContext, mask: np.ndarray,
                         columns: list[str] = list(FEATURE_COLUMNS)) -> tuple[dict[str, float], list[dict]]:
    """Full Sliding Top-5 pipeline for one image and one detected region mask.

    Returns the aggregated feature vector and the list of all measured windows
    (each carrying ``rank`` and, for the retained ones, ``selected``).
    """
    polar_valid = _polar_valid_mask(context)
    windows = window_features(context, mask, polar_valid, columns)
    vector = aggregate_top_k(windows, columns)
    return vector, windows
