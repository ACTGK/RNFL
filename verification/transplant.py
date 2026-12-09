"""Lesion-mask transplantation used to create defect-negative training regions
on healthy photographs: a donor lesion mask is placed at the anatomically
corresponding disc-relative angle and radius.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .biomarkers import RING_CONTEXT_MARGIN_PX, crop_square
from .preprocessing import ImageContext


PLACEMENT_ANGLE_OFFSETS_DEGREES = (0.0, 12.0, -12.0, 25.0, -25.0, 40.0, -40.0)


PLACEMENT_RADIUS_SCALES = (1.0, 0.9, 1.1, 0.8, 1.2)


MIN_RETINA_COVERAGE = 0.97


MIN_DISC_CLEARANCE_SCALE = 1.25


@dataclass(frozen=True)
class LesionTemplate:
    """A donor lesion mask plus its laterality-normalized disc-relative pose.

    Attributes:
        donor_image_id: Image the lesion polygon was annotated on.
        lesion_index: One-based lesion index within the donor image.
        radius_ratio: Lesion-centre distance from the disc, in disc radii.
        angle_degrees: Disc-relative angle after laterality normalization
            (expressed in right-eye convention).
        mask_patch: ``uint8`` patch-sized crop of the donor lesion mask.
    """

    donor_image_id: str
    lesion_index: int
    radius_ratio: float
    angle_degrees: float
    mask_patch: np.ndarray


def _denormalize_angle_from_right_eye(angle_degrees: float, laterality: str) -> float:
    """Map a right-eye-convention angle back onto a target eye."""

    if laterality == "left":
        return float((180.0 - angle_degrees) % 360.0)
    return float(angle_degrees % 360.0)


def paste_mask(shape: tuple[int, int], mask_patch: np.ndarray, center_x: int, center_y: int) -> np.ndarray:
    """Place a patch-sized mask into a full-image frame at a given centre.

    A whole-image mask is required by
    :func:`build_ring_context`, which measures the
    surrounding ring beyond the fixed crop.

    Args:
        shape: ``(height, width)`` of the target image.
        mask_patch: Square ``uint8`` mask crop.
        center_x: Target centre column.
        center_y: Target centre row.

    Returns:
        A ``uint8`` whole-image mask containing the pasted patch.
    """

    full = np.zeros(shape, dtype=np.uint8)
    size = int(mask_patch.shape[0])
    half = size // 2
    top = int(center_y) - half
    left = int(center_x) - half
    source_top = max(0, -top)
    source_left = max(0, -left)
    target_top = max(0, top)
    target_left = max(0, left)
    target_bottom = min(shape[0], top + size)
    target_right = min(shape[1], left + size)
    if target_bottom <= target_top or target_right <= target_left:
        return full
    height = target_bottom - target_top
    width = target_right - target_left
    full[target_top:target_bottom, target_left:target_right] = mask_patch[
        source_top : source_top + height, source_left : source_left + width
    ]
    return full


def _placement_is_usable(
    context: ImageContext,
    center_x: int,
    center_y: int,
    patch_size: int,
) -> bool:
    """Return ``True`` when a candidate region sits on usable retinal tissue."""

    height, width = context.image.shape[:2]
    margin = patch_size // 2 + RING_CONTEXT_MARGIN_PX
    if not (margin <= center_x < width - margin and margin <= center_y < height - margin):
        return False
    disc = context.disc
    clearance = math.hypot(center_x - disc.center_x, center_y - disc.center_y)
    if clearance < MIN_DISC_CLEARANCE_SCALE * float(disc.radius_px):
        return False
    retina_crop = crop_square(context.retina_mask, center_x, center_y, patch_size)
    coverage = float(np.count_nonzero(retina_crop) / max(1, retina_crop.size))
    return coverage >= MIN_RETINA_COVERAGE


def place_template(
    context: ImageContext,
    template: LesionTemplate,
    patch_size: int,
) -> tuple[int, int] | None:
    """Find the healthy-image centre that reproduces a donor lesion's pose.

    The donor's disc-relative angle is de-mirrored onto the target eye and its
    radius is rescaled by the target disc radius, so the transplanted region
    lands in the anatomically equivalent location. Small angular and radial
    offsets are tried only when the preferred location is not usable retina.

    Args:
        context: Target image preprocessing context.
        template: Donor lesion template.
        patch_size: Square crop side length.

    Returns:
        ``(center_x, center_y)`` or ``None`` when no usable placement exists.
    """

    disc = context.disc
    base_angle = _denormalize_angle_from_right_eye(template.angle_degrees, disc.laterality)
    for radius_scale in PLACEMENT_RADIUS_SCALES:
        radius = template.radius_ratio * radius_scale * float(disc.radius_px)
        for angle_offset in PLACEMENT_ANGLE_OFFSETS_DEGREES:
            angle = math.radians(base_angle + angle_offset)
            center_x = int(round(disc.center_x + radius * math.cos(angle)))
            center_y = int(round(disc.center_y + radius * math.sin(angle)))
            if _placement_is_usable(context, center_x, center_y, patch_size):
                return center_x, center_y
    return None
