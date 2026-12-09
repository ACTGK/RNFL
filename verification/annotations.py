"""Expert RNFL-defect annotation loading (polygon JSON -> binary masks) and
connected-component lesion centres used to build training samples.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class ShapeAnnotation:
    """Validated RNFL shape with stable identity and rasterized mask."""

    shape_index: int
    label: str
    mask: np.ndarray


@dataclass(frozen=True)
class AnnotationLoadResult:
    """Shape-level annotation output plus non-fatal integrity findings."""

    union_mask: np.ndarray
    shapes: tuple[ShapeAnnotation, ...]
    issues: tuple[dict[str, Any], ...]
    annotation_dimensions: tuple[int, int] | None


def is_rnfl_defect_label(label: str) -> bool:
    """Return whether an annotation label identifies an RNFL defect polygon."""

    normalized = label.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized.startswith("rnfld") or normalized == "rnfl_defect"


def load_annotations(annotation_path: Path, image_shape: tuple[int, int]) -> AnnotationLoadResult:
    """Load validated RNFL shapes, their union mask, and integrity findings."""

    height, width = image_shape
    union_mask = np.zeros((height, width), dtype=np.uint8)
    issues: list[dict[str, Any]] = []

    try:
        with annotation_path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        issues.append(
            {
                "type": "annotation_unreadable",
                "annotation_path": str(annotation_path),
                "error": str(error),
            }
        )
        return AnnotationLoadResult(union_mask, tuple(), tuple(issues), None)

    declared_width = annotation.get("imageWidth")
    declared_height = annotation.get("imageHeight")
    annotation_dimensions = None
    if isinstance(declared_width, int) and isinstance(declared_height, int):
        annotation_dimensions = (declared_width, declared_height)
        if annotation_dimensions != (width, height):
            issues.append(
                {
                    "type": "image_annotation_dimension_mismatch",
                    "annotation_path": str(annotation_path),
                    "annotation_dimensions": [declared_width, declared_height],
                    "image_dimensions": [width, height],
                }
            )
    elif declared_width is not None or declared_height is not None:
        issues.append(
            {
                "type": "invalid_annotation_dimensions",
                "annotation_path": str(annotation_path),
            }
        )

    raw_shapes = annotation.get("shapes")
    if not isinstance(raw_shapes, list):
        issues.append(
            {
                "type": "missing_or_invalid_shapes",
                "annotation_path": str(annotation_path),
            }
        )
        return AnnotationLoadResult(union_mask, tuple(), tuple(issues), annotation_dimensions)

    shapes: list[ShapeAnnotation] = []
    for shape_index, shape in enumerate(raw_shapes):
        if not isinstance(shape, dict):
            issues.append({"type": "invalid_shape_record", "shape_index": shape_index})
            continue

        label = str(shape.get("label", "")).strip()
        if not label:
            issues.append({"type": "missing_label", "shape_index": shape_index})
            continue
        if not is_rnfl_defect_label(label):
            continue

        points = shape.get("points")
        if not isinstance(points, list) or len(points) < 3:
            issues.append(
                {
                    "type": "invalid_polygon",
                    "shape_index": shape_index,
                    "label": label,
                }
            )
            continue

        try:
            polygon = np.asarray(points, dtype=np.float32)
        except (TypeError, ValueError):
            polygon = np.empty((0, 2), dtype=np.float32)

        if polygon.ndim != 2 or polygon.shape[1] != 2 or not np.isfinite(polygon).all():
            issues.append(
                {
                    "type": "invalid_polygon_coordinates",
                    "shape_index": shape_index,
                    "label": label,
                }
            )
            continue

        clipped = polygon.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0, width - 1)
        clipped[:, 1] = np.clip(clipped[:, 1], 0, height - 1)
        if float(cv2.contourArea(clipped)) <= 0:
            issues.append(
                {
                    "type": "zero_area_polygon",
                    "shape_index": shape_index,
                    "label": label,
                }
            )
            continue

        shape_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(shape_mask, [np.round(clipped).astype(np.int32)], 255)
        if not np.any(shape_mask):
            issues.append(
                {
                    "type": "empty_rasterized_polygon",
                    "shape_index": shape_index,
                    "label": label,
                }
            )
            continue

        union_mask = cv2.bitwise_or(union_mask, shape_mask)
        shapes.append(ShapeAnnotation(shape_index, label, shape_mask))

    return AnnotationLoadResult(
        union_mask,
        tuple(shapes),
        tuple(issues),
        annotation_dimensions,
    )


def lesion_centers(mask: np.ndarray) -> Iterable[tuple[int, int, int]]:
    """Yield connected-defect region centers and their pixel areas."""

    component_count, _, statistics, centroids = cv2.connectedComponentsWithStats(mask)
    for component_index in range(1, component_count):
        area = int(statistics[component_index, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        center_x, center_y = centroids[component_index]
        yield int(round(center_x)), int(round(center_y)), area
