"""Training-sample construction for the RNFL defect verifier.

Defect-positive samples use the expert-annotated RNFL defect mask of a
photograph. Defect-negative samples are generated on healthy photographs by
lesion-mask transplantation: a donor lesion mask is placed at the anatomically
corresponding disc-relative pose (laterality-adjusted angle, disc-radius-scaled
distance). Both kinds of mask are then passed through the identical
Sliding Top-5 measurement so that positives and negatives are evaluated within
regions of comparable size, shape and location.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .annotations import lesion_centers, load_annotations
from .biomarkers import FEATURE_COLUMNS, crop_square
from .preprocessing import ImageContext, prepare_image
from .sliding_top5 import aggregate_regions, image_feature_vector
from .transplant import LesionTemplate, paste_mask, place_template

# Square crop (pixels) used for the donor lesion template and the measurement
# frame of each transplanted region.
TEMPLATE_PATCH_SIZE = 256
# Transplanted regions measured per healthy photograph.
REGIONS_PER_HEALTHY_IMAGE = 2
# Seed of the deterministic donor-template permutation.
DONOR_ASSIGNMENT_SEED = 42


def _normalize_angle_to_right_eye(angle_degrees: float, laterality: str) -> float:
    """Mirror a disc-relative angle into the right-eye convention."""
    if laterality == "left":
        return float((180.0 - angle_degrees) % 360.0)
    return float(angle_degrees % 360.0)


def lesion_templates(context: ImageContext, defect_mask: np.ndarray,
                     patch_size: int = TEMPLATE_PATCH_SIZE) -> list[LesionTemplate]:
    """Build one donor template per connected annotated lesion."""
    disc = context.disc
    templates = []
    for lesion_index, (center_x, center_y, _area) in enumerate(lesion_centers(defect_mask), 1):
        mask_patch = crop_square(defect_mask, center_x, center_y, patch_size)
        if not np.any(mask_patch):
            continue
        distance = math.hypot(center_x - disc.center_x, center_y - disc.center_y)
        angle = math.degrees(math.atan2(center_y - disc.center_y, center_x - disc.center_x))
        templates.append(LesionTemplate(
            donor_image_id=context.image_id, lesion_index=lesion_index,
            radius_ratio=distance / float(disc.radius_px),
            angle_degrees=_normalize_angle_to_right_eye(angle, disc.laterality),
            mask_patch=mask_patch.astype(np.uint8, copy=True),
        ))
    return templates


def defect_sample(image_path: Path, annotation_path: Path,
                  columns: list[str] = list(FEATURE_COLUMNS)) -> tuple[dict | None, list[LesionTemplate]]:
    """Image-level feature vector (label 1) and donor templates of one defect photograph.

    Returns ``(None, [])`` when the image is unreadable, has no RNFL defect
    annotation, or its optic-disc radius is unavailable.
    """
    context = prepare_image(Path(image_path))
    if context is None or context.disc.radius_px <= 0:
        return None, []
    defect_mask = load_annotations(Path(annotation_path), context.image.shape[:2]).union_mask
    if not np.any(defect_mask):
        return None, []
    vector, _ = image_feature_vector(context, defect_mask, columns)
    row = {"image_id": context.image_id, "label": 1, **vector}
    return row, lesion_templates(context, defect_mask)


def healthy_sample(image_path: Path, templates: list[LesionTemplate],
                   columns: list[str] = list(FEATURE_COLUMNS),
                   patch_size: int = TEMPLATE_PATCH_SIZE) -> dict | None:
    """Image-level feature vector (label 0) of one healthy photograph.

    Each assigned donor template is transplanted at its anatomical pose; the
    per-region Top-5 vectors are combined with an element-wise median.
    """
    context = prepare_image(Path(image_path))
    if context is None or context.disc.radius_px <= 0:
        return None
    vectors = []
    for template in templates:
        placement = place_template(context, template, patch_size)
        if placement is None:
            continue
        mask = paste_mask(context.image.shape[:2], template.mask_patch, *placement)
        vector, _ = image_feature_vector(context, mask, columns)
        vectors.append(vector)
    if not vectors:
        return None
    return {"image_id": context.image_id, "label": 0, **aggregate_regions(vectors, columns)}


def assign_templates(templates: list[LesionTemplate], healthy_count: int,
                     regions_per_image: int = REGIONS_PER_HEALTHY_IMAGE,
                     seed: int = DONOR_ASSIGNMENT_SEED) -> list[list[LesionTemplate]]:
    """Deterministic round-robin assignment of a permuted donor pool to healthy images."""
    if not templates:
        raise ValueError("No donor lesion templates available")
    order = list(np.random.default_rng(seed).permutation(len(templates)))
    assigned, cursor = [], 0
    for _ in range(healthy_count):
        group = []
        for _ in range(max(1, regions_per_image)):
            group.append(templates[order[cursor % len(order)]])
            cursor += 1
        assigned.append(group)
    return assigned
