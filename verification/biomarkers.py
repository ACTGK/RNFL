"""Image-derived RNFL biomarkers.

Patch, region, relative (reference-ring) and polar (disc-centred) reference
frames; ``compute_features`` and ``compute_polar_profile_features`` implement
the individual measurements, ``measure_region`` evaluates one analysis window,
and ``FEATURE_COLUMNS`` fixes the 37-column feature vector consumed by the
verifier.  Features that cannot be measured validly are ``NaN``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable

import cv2
import numpy as np

from .preprocessing import ImageContext, illumination_correct


PRIMARY_FEATURES = (
    "corrected_reflectance",
    "tissue_contrast",
    "gabor_along_fiber",
    "gabor_across_fiber",
    "gabor_orientation_disruption",
    "fiber_coherence",
    "ring_contrast",
    "relative_reflectance",
    "region_texture_contrast",
    "region_orientation_disruption",
    # Family A: ring-referenced versions of the existing region measurements.
    "relative_reflectance_wide_ring",
    "relative_texture_energy",
    "relative_local_contrast",
    "relative_coherence",
    "relative_lbp_uniformity",
    "relative_gabor_along",
    "relative_gabor_across",
    # Family B: colour-channel (wavelength differential) contrast.
    "green_relative_reflectance",
    "red_relative_reflectance",
    "green_red_relative_difference",
    # Family C: angular profile shape from the disc-centred polar unwrap.
    "angular_dip_depth",
    "angular_dip_width_degrees",
    "angular_shoulder_slope_mean",
    "angular_shoulder_asymmetry",
    # Family D: radial persistence and wedge widening.
    "radial_persistence",
    "radial_sign_concordance",
    "radial_width_slope",
)


INVALID_FEATURE_VALUE = float("nan")


MIN_RING_PIXEL_COUNT = 1


MIN_WIDE_RING_PIXEL_COUNT = 1


DEFAULT_RING_WIDTH_PX = 9


DEFAULT_WIDE_RING_WIDTH_PX = 25


RING_CONTEXT_MARGIN_PX = max(DEFAULT_RING_WIDTH_PX, DEFAULT_WIDE_RING_WIDTH_PX) // 2 + 4


RING_CONTEXT_MAX_MARGIN_PX = 64


ARC_REFERENCE_GUARD_DEGREES = 30.0


ARC_REFERENCE_REACH_STEPS_DEGREES = (30.0, 60.0, 90.0, 180.0)


MIN_ARC_REFERENCE_PIXEL_COUNT = 64


RING_FALLBACK_ENV_VAR = "RNFL_RING_FALLBACK_ENABLED"


GABOR_SIGMA_PX = 3.0


GABOR_WAVELENGTH_PX = 6.0


GABOR_ASPECT_RATIO = 0.75


GABOR_KERNEL_SIZE_PX = (
    int(math.ceil(6.0 * max(GABOR_SIGMA_PX, GABOR_SIGMA_PX / GABOR_ASPECT_RATIO))) | 1
)


@dataclass(frozen=True)
class RingContext:
    """Expanded surroundings of a patch used to measure rings beyond the crop.

    ``corrected`` and the masks are crops of the same location as the patch but
    larger by a fixed margin on every side, so the neighbourhood ring of a
    lesion that fills the patch can still be dilated into real tissue.
    """

    corrected: np.ndarray
    defect_mask: np.ndarray
    vessel_mask: np.ndarray
    offset_y: int
    offset_x: int
    color_patch: np.ndarray | None = None

    def encloses(self, patch_shape: tuple[int, int]) -> bool:
        """Return whether this context fully contains a patch of ``patch_shape``."""

        height, width = patch_shape
        if self.corrected.ndim != 2:
            return False
        if self.corrected.shape != self.defect_mask.shape[:2]:
            return False
        if self.corrected.shape != self.vessel_mask.shape[:2]:
            return False
        return (
            self.offset_y >= 0
            and self.offset_x >= 0
            and self.offset_y + height <= self.corrected.shape[0]
            and self.offset_x + width <= self.corrected.shape[1]
        )


@dataclass(frozen=True)
class RingFrame:
    """Frame in which the measurement region and its rings are evaluated."""

    arrays: dict[str, np.ndarray]
    region: np.ndarray
    ring: np.ndarray
    wide_ring: np.ndarray
    color_patch: np.ndarray | None
    expanded: bool


@dataclass(frozen=True)
class RingReference:
    """Resolved reference for one region, plus the provenance of that reference.

    The first six fields mirror :class:`RingFrame` exactly, so every feature
    formula keeps reading the same attribute names and no arithmetic changes;
    only *which* mask is handed to those formulas can differ. ``tier`` records
    which rung of the fallback ladder supplied the reference and ``local_valid``
    preserves the strict "a local neighbourhood ring exists" answer that
    ``ring_valid`` alone can no longer express once non-local tiers exist.
    """

    arrays: dict[str, np.ndarray]
    region: np.ndarray
    ring: np.ndarray
    wide_ring: np.ndarray
    color_patch: np.ndarray | None
    expanded: bool
    tier: str
    source: str
    local_valid: bool


@dataclass(frozen=True)
class RingReferenceContext:
    """Whole-image geometry required by the non-local reference tiers.

    Supplied by the caller (which already holds all of it) instead of being
    re-derived here, so optic-disc handling stays in one place. When it is
    ``None`` the ladder degrades to the two pre-existing local tiers, which is
    exactly the current behaviour.
    """

    corrected_image: np.ndarray
    lesion_mask_full: np.ndarray
    retina_mask: np.ndarray
    vessel_mask: np.ndarray
    color_image: np.ndarray | None
    center_x: int
    center_y: int
    patch_size: int
    disc_center_x: int
    disc_center_y: int
    disc_radius_px: float
    disc_status: str = "unknown"


def crop_square(array: np.ndarray, center_x: int, center_y: int, patch_size: int) -> np.ndarray:
    """Crop a square patch with reflection padding when it reaches an image edge."""

    half_size = patch_size // 2
    top = center_y - half_size
    left = center_x - half_size
    bottom = top + patch_size
    right = left + patch_size
    if (
        top >= 0
        and left >= 0
        and bottom <= array.shape[0]
        and right <= array.shape[1]
    ):
        # Most lesion and matched-control crops are interior to the image.
        # Avoid constructing a reflected border for the entire image when a
        # direct copy produces exactly the same crop.
        return array[top:bottom, left:right].copy()

    padded = cv2.copyMakeBorder(
        array,
        half_size,
        half_size,
        half_size,
        half_size,
        cv2.BORDER_REFLECT_101,
    )
    return padded[center_y : center_y + patch_size, center_x : center_x + patch_size].copy()


def anatomical_sector(
    center_x: int,
    center_y: int,
    disc_x: int,
    disc_y: int,
    laterality: str = "unknown",
) -> str:
    """Classify a patch into a laterality-aware optic-disc-relative sector."""

    angle = math.degrees(math.atan2(center_y - disc_y, center_x - disc_x))
    if laterality == "left":
        angle = (180.0 - angle) % 360.0
    if -45 <= angle < 45:
        return "temporal"
    if 45 <= angle < 135:
        return "inferior"
    if angle >= 135 or angle < -135:
        return "nasal"
    return "superior"


def patch_geometry(
    center_x: int,
    center_y: int,
    disc_x: int,
    disc_y: int,
    laterality: str = "unknown",
) -> tuple[float, float, str]:
    """Return distance, angle, and sector of a patch relative to optic disc center."""

    delta_x = center_x - disc_x
    delta_y = center_y - disc_y
    return (
        float(math.hypot(delta_x, delta_y)),
        float(math.degrees(math.atan2(delta_y, delta_x))),
        anatomical_sector(center_x, center_y, disc_x, disc_y, laterality),
    )


def _lbp_codes(gray: np.ndarray) -> np.ndarray:
    """Return the 8-neighbour LBP code image used by the uniformity measures."""

    padded = np.pad(gray, 1, mode="reflect")
    center = padded[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    for bit_index, (offset_y, offset_x) in enumerate(
        ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    ):
        neighbor = padded[1 + offset_y : 1 + offset_y + gray.shape[0], 1 + offset_x : 1 + offset_x + gray.shape[1]]
        code |= ((neighbor >= center).astype(np.uint8) << bit_index)
    return code


def _lbp_uniformity(code: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Return LBP histogram uniformity over all pixels or a boolean subset."""

    selected = code if valid is None else code[valid]
    if selected.size == 0:
        return 0.0
    histogram = np.bincount(selected.ravel(), minlength=256).astype(np.float64)
    probabilities = histogram / histogram.sum()
    return float(np.sum(probabilities**2))


@lru_cache(maxsize=128)
def _gabor_kernels(
    fiber_angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the along/across quadrature Gabor kernels for one fiber angle.

    The returned tuple is ``(along_even, along_odd, across_even, across_odd)``.

    Each kernel is explicitly DC-free (mean subtracted) and unit-norm. This is
    what makes the along- and across-fibre measurements genuinely orientation
    selective: ``cv2.getGaborKernel`` does *not* zero-mean its output, so an
    even-symmetric (``psi = 0``) cosine Gabor retains a large local-average
    (DC) term that is identical for every orientation. Rectifying such a
    response made ``gabor_along_fiber`` and ``gabor_across_fiber`` track the
    same local brightness and become numerically near-duplicate features, which
    also pinned ``gabor_orientation_disruption`` near a constant 0.5.

    The window is additionally sized to contain the Gaussian envelope
    (``ksize >= 6 * max(sigma_x, sigma_y) + 1``); the previous fixed ``15x15``
    window truncated the envelope before its negative lobes could cancel the
    central lobe, which is what produced the large DC term in the first place.
    """

    fiber_angle = math.radians(fiber_angle_degrees)

    def kernel(theta: float, psi: float) -> np.ndarray:
        """Return one DC-free, unit-norm Gabor kernel."""

        values = cv2.getGaborKernel(
            (GABOR_KERNEL_SIZE_PX, GABOR_KERNEL_SIZE_PX),
            GABOR_SIGMA_PX,
            theta,
            GABOR_WAVELENGTH_PX,
            GABOR_ASPECT_RATIO,
            psi,
            cv2.CV_32F,
        )
        values = values - float(values.mean())
        norm = float(np.linalg.norm(values))
        return (values / norm if norm > 1e-12 else values).astype(np.float32)

    across_angle = fiber_angle + math.pi / 2.0
    return (
        kernel(fiber_angle, 0.0),
        kernel(fiber_angle, math.pi / 2.0),
        kernel(across_angle, 0.0),
        kernel(across_angle, math.pi / 2.0),
    )


def _gabor_energy(normalized: np.ndarray, even: np.ndarray, odd: np.ndarray) -> np.ndarray:
    """Return the phase-invariant Gabor energy of a quadrature kernel pair.

    Using ``sqrt(even^2 + odd^2)`` instead of ``abs(even)`` removes the phase
    dependence of the response, so the measured energy reflects how much
    oriented structure is present rather than where the stripe crests happen to
    fall inside the window.
    """

    return cv2.magnitude(
        cv2.filter2D(normalized, cv2.CV_32F, even),
        cv2.filter2D(normalized, cv2.CV_32F, odd),
    )


def _masked_mean(values: np.ndarray, valid: np.ndarray) -> float:
    """Return a stable masked mean."""

    return float(np.mean(values[valid])) if np.any(valid) else 0.0


def _masked_std(values: np.ndarray, valid: np.ndarray) -> float:
    """Return a stable masked standard deviation."""

    return float(np.std(values[valid])) if np.any(valid) else 0.0


def _masked_coherence(
    magnitude: np.ndarray,
    orientation: np.ndarray,
    valid: np.ndarray,
) -> float:
    """Return gradient-orientation coherence restricted to a boolean mask."""

    cosine = _masked_mean(np.cos(2.0 * orientation) * magnitude, valid)
    sine = _masked_mean(np.sin(2.0 * orientation) * magnitude, valid)
    return float(math.hypot(cosine, sine) / (_masked_mean(magnitude, valid) + 1e-8))


def _dilation_ring(
    defect: np.ndarray,
    tissue: np.ndarray,
    ring_width_px: int,
) -> np.ndarray:
    """Return the tissue-only neighbourhood ring around a region mask.

    The ring width is a tunable parameter because texture statistics need more
    pixels to stabilize than a mean intensity does.
    """

    return _dilation_ring_excluding(defect, defect, tissue, ring_width_px)


def _dilation_ring_excluding(
    seed: np.ndarray,
    excluded: np.ndarray,
    tissue: np.ndarray,
    ring_width_px: int,
) -> np.ndarray:
    """Return the tissue-only ring around ``seed`` with ``excluded`` removed.

    ``excluded`` carries every pixel that must not enter the ring: the measured
    region itself plus any real lesion tissue present in the frame, so a ring
    measured beyond the crop cannot sample a neighbouring defect.
    """

    width = max(3, int(ring_width_px) | 1)
    dilated = cv2.dilate(
        (seed > 0).astype(np.uint8),
        np.ones((width, width), dtype=np.uint8),
        iterations=1,
    )
    return (dilated > 0) & ~(excluded > 0) & tissue


def _derived_arrays(
    corrected: np.ndarray,
    fiber_angle_degrees: float,
) -> dict[str, np.ndarray]:
    """Return the intensity, gradient, Gabor, and LBP arrays of one frame.

    Sharing this helper between the patch frame and the expanded ring frame
    guarantees that a region and its surrounding ring are described by exactly
    the same operators.
    """

    normalized = corrected / 255.0
    gradient_x = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    (
        along_even,
        along_odd,
        across_even,
        across_odd,
    ) = _gabor_kernels(float(fiber_angle_degrees))
    along_response = _gabor_energy(normalized, along_even, along_odd)
    across_response = _gabor_energy(normalized, across_even, across_odd)
    fiber_angle = math.radians(float(fiber_angle_degrees))
    fiber_cosine = math.cos(fiber_angle)
    fiber_sine = math.sin(fiber_angle)
    along_projection = np.abs(gradient_x * fiber_cosine + gradient_y * fiber_sine)
    across_projection = np.abs(gradient_x * (-fiber_sine) + gradient_y * fiber_cosine)
    return {
        "normalized": normalized,
        "squared": normalized**2,
        "magnitude": cv2.magnitude(gradient_x, gradient_y),
        "orientation": np.arctan2(gradient_y, gradient_x),
        "along_weighted": along_response * (1.0 + along_projection),
        "across_weighted": across_response * (1.0 + across_projection),
        "lbp_code": _lbp_codes(np.clip(corrected, 0, 255).astype(np.uint8)),
    }


def _build_ring_frame(
    *,
    corrected: np.ndarray,
    defect: np.ndarray,
    tissue: np.ndarray,
    region: np.ndarray,
    fiber_angle_degrees: float,
    ring_width_px: int,
    wide_ring_width_px: int,
    patch_arrays: dict[str, np.ndarray],
    color_patch: np.ndarray | None,
    ring_context: RingContext | None,
) -> RingFrame:
    """Return the frame in which the region and its neighbourhood rings are measured.

    When ``ring_context`` supplies an expanded crop of the same location, the
    region is placed into that larger frame and the rings are dilated there, so
    a wedge occupying the whole fixed crop still has surrounding tissue. The
    fixed crop is used otherwise, and an unavailable ring remains explicitly
    invalid rather than silently becoming a zero-valued contrast.
    """

    if not np.any(defect):
        empty = np.zeros(tissue.shape, dtype=bool)
        return RingFrame(patch_arrays, region, empty, empty, color_patch, False)

    if ring_context is not None and ring_context.encloses(defect.shape[:2]):
        height, width = defect.shape[:2]
        offset_y, offset_x = ring_context.offset_y, ring_context.offset_x
        placed = np.zeros(ring_context.corrected.shape, dtype=np.uint8)
        placed[offset_y : offset_y + height, offset_x : offset_x + width] = (
            defect > 0
        ).astype(np.uint8)
        context_tissue = ring_context.vessel_mask == 0
        # The ring must avoid the measured region and every real lesion pixel
        # visible in the expanded frame.
        excluded = (placed > 0) | (ring_context.defect_mask > 0)
        ring = _dilation_ring_excluding(
            placed, excluded, context_tissue, ring_width_px
        )
        wide_ring = _dilation_ring_excluding(
            placed, excluded, context_tissue, wide_ring_width_px
        )
        if np.any(ring) or np.any(wide_ring):
            context_corrected = ring_context.corrected.astype(np.float32, copy=True)
            if context_corrected.max(initial=0.0) <= 1.5:
                context_corrected *= 255.0
            return RingFrame(
                _derived_arrays(context_corrected, fiber_angle_degrees),
                (placed > 0) & context_tissue,
                ring,
                wide_ring,
                ring_context.color_patch,
                True,
            )

    return RingFrame(
        patch_arrays,
        region,
        _dilation_ring(defect, tissue, ring_width_px),
        # A wider ring stabilizes the noisier texture/orientation statistics,
        # which need more pixels than a mean intensity does.
        _dilation_ring(defect, tissue, wide_ring_width_px),
        color_patch,
        False,
    )


def _ring_fallback_enabled() -> bool:
    """Return whether the non-local reference tiers may be used.

    The switch is read from the environment on every call; it is enabled by
    default, which is the configuration used for all reported results.
    """

    raw = os.environ.get(RING_FALLBACK_ENV_VAR, "1").strip().lower()
    return raw not in {"0", "false", "no", "off", ""}


def _disc_polar_maps(
    shape: tuple[int, int],
    disc_center_x: float,
    disc_center_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-pixel disc eccentricity (px) and disc-relative angle (degrees)."""

    height, width = int(shape[0]), int(shape[1])
    offset_y = np.arange(height, dtype=np.float32)[:, None] - float(disc_center_y)
    offset_x = np.arange(width, dtype=np.float32)[None, :] - float(disc_center_x)
    radius = np.hypot(offset_x, offset_y)
    angle = np.mod(np.degrees(np.arctan2(offset_y, offset_x)), 360.0)
    return radius, angle


def _mean_angle_degrees(angles: np.ndarray) -> float:
    """Return the circular mean of angular samples, in degrees within [0, 360)."""

    radians = np.radians(np.asarray(angles, dtype=np.float64))
    return float(
        np.mod(
            np.degrees(
                np.arctan2(float(np.mean(np.sin(radians))), float(np.mean(np.cos(radians))))
            ),
            360.0,
        )
    )


def _lesion_angular_span_degrees(angles: np.ndarray) -> float:
    """Return the angular extent of a lesion as the complement of its largest gap."""

    sorted_angles = np.sort(np.asarray(angles, dtype=np.float64))
    if sorted_angles.size < 2:
        return 0.0
    gaps = np.diff(sorted_angles)
    wrap_gap = 360.0 - float(sorted_angles[-1] - sorted_angles[0])
    largest_gap = float(max(gaps.max(initial=0.0), wrap_gap))
    return float(max(0.0, 360.0 - largest_gap))


def _usable_reference_tissue(
    reference_context: RingReferenceContext,
    wide_ring_width_px: int,
) -> np.ndarray:
    """Return same-image tissue that a non-local reference may sample.

    Vessels, non-retina pixels, every annotated lesion pixel and a dilation of
    the lesion are removed, so the reference can neither sample the lesion's own
    shoulders nor another annotated defect in the same eye.
    """

    lesion = (reference_context.lesion_mask_full > 0).astype(np.uint8)
    width = max(3, int(wide_ring_width_px) | 1)
    dilated = cv2.dilate(lesion, np.ones((width, width), dtype=np.uint8), iterations=1)
    return (
        (reference_context.retina_mask > 0)
        & (reference_context.vessel_mask == 0)
        & (dilated == 0)
    )


def _reference_frame_from_mask(
    *,
    reference_context: RingReferenceContext,
    reference_mask: np.ndarray,
    fiber_angle_degrees: float,
    tier: str,
    source: str,
) -> RingReference:
    """Build a measurement frame spanning the lesion and a whole-image reference.

    The frame is the bounding box of the lesion together with its reference, so
    the region and its reference are described by exactly the same operators
    (``_derived_arrays``) while the array cost stays bounded by that box rather
    than by the whole image.
    """

    lesion = reference_context.lesion_mask_full > 0
    combined = lesion | reference_mask
    rows = np.flatnonzero(np.any(combined, axis=1))
    columns = np.flatnonzero(np.any(combined, axis=0))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(columns[0]), int(columns[-1]) + 1

    corrected_crop = reference_context.corrected_image[top:bottom, left:right].astype(
        np.float32, copy=True
    )
    if corrected_crop.max(initial=0.0) <= 1.5:
        corrected_crop *= 255.0
    tissue_crop = reference_context.vessel_mask[top:bottom, left:right] == 0
    color_crop = (
        None
        if reference_context.color_image is None
        else reference_context.color_image[top:bottom, left:right]
    )
    return RingReference(
        _derived_arrays(corrected_crop, fiber_angle_degrees),
        lesion[top:bottom, left:right] & tissue_crop,
        reference_mask[top:bottom, left:right],
        # A non-local reference has no narrow/wide distinction: both ring widths
        # exist only to trade support against locality, and locality has already
        # been given up at this rung of the ladder.
        reference_mask[top:bottom, left:right],
        color_crop,
        True,
        tier,
        source,
        False,
    )


def _disc_arc_reference(
    reference_context: RingReferenceContext,
    fiber_angle_degrees: float,
    wide_ring_width_px: int,
) -> RingReference | None:
    """Return a same-eye arc reference at the lesion's own disc eccentricity.

    The reference is the set of pixels whose disc eccentricity lies inside the
    lesion's radial band and whose disc angle lies outside the lesion's measured
    angular span plus ``ARC_REFERENCE_GUARD_DEGREES``, bounded by the smallest
    angular reach that still clears ``MIN_ARC_REFERENCE_PIXEL_COUNT`` so the
    nearest usable arc is preferred over the whole annulus.

    Returns ``None`` when the disc is unusable or no arc survives exclusion, in
    which case the caller falls through to the next tier.
    """

    if reference_context.disc_radius_px <= 0.0:
        return None
    lesion = reference_context.lesion_mask_full > 0
    if not np.any(lesion):
        return None

    radius, angle = _disc_polar_maps(
        lesion.shape[:2],
        reference_context.disc_center_x,
        reference_context.disc_center_y,
    )
    lesion_radius = radius[lesion]
    radial_band = (radius >= float(lesion_radius.min())) & (
        radius <= float(lesion_radius.max())
    )
    lesion_angle = angle[lesion]
    span = _lesion_angular_span_degrees(lesion_angle)
    exclusion_half_width = span / 2.0 + ARC_REFERENCE_GUARD_DEGREES
    angular_distance = np.abs(
        np.mod(angle - _mean_angle_degrees(lesion_angle) + 180.0, 360.0) - 180.0
    )
    usable = (
        _usable_reference_tissue(reference_context, wide_ring_width_px)
        & radial_band
        & (angular_distance > exclusion_half_width)
    )
    for reach in ARC_REFERENCE_REACH_STEPS_DEGREES:
        candidate = usable & (angular_distance <= exclusion_half_width + reach)
        if np.count_nonzero(candidate) >= MIN_ARC_REFERENCE_PIXEL_COUNT:
            return _reference_frame_from_mask(
                reference_context=reference_context,
                reference_mask=candidate,
                fiber_angle_degrees=fiber_angle_degrees,
                tier="disc_arc",
                source=(
                    "same_eye_disc_arc_annulus_guard"
                    f"{ARC_REFERENCE_GUARD_DEGREES:g}deg_reach{reach:g}deg"
                ),
            )
    return None


def _radius_matched_reference(
    reference_context: RingReferenceContext,
    fiber_angle_degrees: float,
    wide_ring_width_px: int,
) -> RingReference | None:
    """Return a same-eye reference of tissue at matched disc radii.

    Identical to the arc tier but without the angular restriction, so it remains
    available when a lesion occupies too much of its annulus for any arc to
    survive the guard band.
    """

    if reference_context.disc_radius_px <= 0.0:
        return None
    lesion = reference_context.lesion_mask_full > 0
    if not np.any(lesion):
        return None

    radius, _ = _disc_polar_maps(
        lesion.shape[:2],
        reference_context.disc_center_x,
        reference_context.disc_center_y,
    )
    lesion_radius = radius[lesion]
    candidate = _usable_reference_tissue(reference_context, wide_ring_width_px) & (
        (radius >= float(lesion_radius.min())) & (radius <= float(lesion_radius.max()))
    )
    if np.count_nonzero(candidate) < MIN_ARC_REFERENCE_PIXEL_COUNT:
        return None
    return _reference_frame_from_mask(
        reference_context=reference_context,
        reference_mask=candidate,
        fiber_angle_degrees=fiber_angle_degrees,
        tier="radius_matched_tissue",
        source="same_eye_radius_matched_annulus",
    )


def resolve_ring_reference(
    *,
    corrected: np.ndarray,
    defect: np.ndarray,
    tissue: np.ndarray,
    region: np.ndarray,
    fiber_angle_degrees: float,
    ring_width_px: int,
    wide_ring_width_px: int,
    patch_arrays: dict[str, np.ndarray],
    color_patch: np.ndarray | None,
    ring_context: RingContext | None,
    reference_context: RingReferenceContext | None = None,
) -> RingReference:
    """Resolve the reference for one region through the ordered fallback ladder.

    Tiers are evaluated in the order ``local_patch``, ``local_expanded``,
    ``local_expanded_grown``, ``disc_arc``, ``radius_matched_tissue`` and the
    resolution stops at the first tier that yields a non-empty reference. When
    every tier is exhausted the returned reference carries tier ``none`` with
    empty masks, so ring-referenced features stay ``INVALID_FEATURE_VALUE``
    (NaN) exactly as they do today rather than becoming zero-valued contrasts.

    Args:
        corrected: Illumination-corrected grayscale patch crop.
        defect: Patch-sized measurement mask (the lesion polygon crop).
        tissue: Patch-sized non-vessel tissue mask.
        region: Patch-frame measurement region (mask intersected with tissue).
        fiber_angle_degrees: Expected fibre orientation used by the operators.
        ring_width_px: Narrow neighbourhood ring width in pixels.
        wide_ring_width_px: Wide neighbourhood ring width in pixels.
        patch_arrays: Derived operator arrays for the fixed patch frame.
        color_patch: Original BGR crop for the patch frame, if available.
        ring_context: Expanded crop around the patch, if available.
        reference_context: Whole-image geometry enabling the non-local tiers.
            When omitted, only the two local tiers are evaluated.

    Returns:
        A :class:`RingReference` whose ``tier`` names the rung that served it.
    """

    local_frame = _build_ring_frame(
        corrected=corrected,
        defect=defect,
        tissue=tissue,
        region=region,
        fiber_angle_degrees=fiber_angle_degrees,
        ring_width_px=ring_width_px,
        wide_ring_width_px=wide_ring_width_px,
        patch_arrays=patch_arrays,
        color_patch=color_patch,
        ring_context=ring_context,
    )
    if np.any(local_frame.ring) or np.any(local_frame.wide_ring):
        tier = "local_expanded" if local_frame.expanded else "local_patch"
        return RingReference(
            local_frame.arrays,
            local_frame.region,
            local_frame.ring,
            local_frame.wide_ring,
            local_frame.color_patch,
            local_frame.expanded,
            tier,
            (
                "expanded_context_dilation_ring"
                if local_frame.expanded
                else "patch_crop_dilation_ring"
            ),
            True,
        )

    exhausted = RingReference(
        local_frame.arrays,
        local_frame.region,
        local_frame.ring,
        local_frame.wide_ring,
        local_frame.color_patch,
        local_frame.expanded,
        "none",
        "none",
        False,
    )
    if (
        reference_context is None
        or not np.any(defect)
        or not _ring_fallback_enabled()
    ):
        return exhausted

    # Tier 3: the same local dilation ring in a bounded, larger context crop.
    if RING_CONTEXT_MAX_MARGIN_PX > RING_CONTEXT_MARGIN_PX:
        grown_frame = _build_ring_frame(
            corrected=corrected,
            defect=defect,
            tissue=tissue,
            region=region,
            fiber_angle_degrees=fiber_angle_degrees,
            ring_width_px=ring_width_px,
            wide_ring_width_px=wide_ring_width_px,
            patch_arrays=patch_arrays,
            color_patch=color_patch,
            ring_context=build_ring_context(
                reference_context.corrected_image,
                reference_context.lesion_mask_full,
                reference_context.vessel_mask,
                reference_context.color_image
                if reference_context.color_image is not None
                else reference_context.corrected_image,
                int(reference_context.center_x),
                int(reference_context.center_y),
                int(reference_context.patch_size),
                margin_px=int(RING_CONTEXT_MAX_MARGIN_PX),
            ),
        )
        if np.any(grown_frame.ring) or np.any(grown_frame.wide_ring):
            return RingReference(
                grown_frame.arrays,
                grown_frame.region,
                grown_frame.ring,
                grown_frame.wide_ring,
                grown_frame.color_patch,
                grown_frame.expanded,
                "local_expanded_grown",
                f"expanded_context_grown_margin{int(RING_CONTEXT_MAX_MARGIN_PX)}px",
                # Deliberately not "local": these values did not exist before
                # this change, so they must not enter the ring-valid parity set.
                False,
            )

    # Tiers 4 and 5: same-eye, same-image non-local references.
    for builder in (_disc_arc_reference, _radius_matched_reference):
        reference = builder(
            reference_context, fiber_angle_degrees, wide_ring_width_px
        )
        if reference is not None:
            return reference
    return exhausted


def build_ring_context(
    corrected_image: np.ndarray,
    defect_mask: np.ndarray,
    vessel_mask: np.ndarray,
    color_image: np.ndarray,
    center_x: int,
    center_y: int,
    patch_size: int,
    margin_px: int = RING_CONTEXT_MARGIN_PX,
) -> RingContext:
    """Crop the expanded surroundings of a patch for beyond-crop ring measurement.

    Args:
        corrected_image: Illumination-corrected whole-image grayscale array.
        defect_mask: Whole-image union defect mask.
        vessel_mask: Whole-image dark-vessel mask.
        color_image: Original BGR image.
        center_x: Patch centre column in image coordinates.
        center_y: Patch centre row in image coordinates.
        patch_size: Square patch side length in pixels.
        margin_px: Extra margin cropped on every side of the patch.

    Returns:
        A ``RingContext`` whose frame is ``patch_size + 2 * margin_px`` pixels
        square and whose offset locates the patch inside that frame.
    """

    context_size = int(patch_size) + 2 * int(margin_px)
    return RingContext(
        corrected=crop_square(corrected_image, center_x, center_y, context_size),
        defect_mask=crop_square(defect_mask, center_x, center_y, context_size),
        vessel_mask=crop_square(vessel_mask, center_x, center_y, context_size),
        offset_y=int(margin_px),
        offset_x=int(margin_px),
        color_patch=crop_square(color_image, center_x, center_y, context_size),
    )


def _relative_to_ring(region_value: float, ring_value: float, ring_present: bool) -> float:
    """Return a ring-referenced, scale-normalized region-minus-ring measurement.

    Referencing every measurement to the immediately surrounding tissue removes
    acquisition variation that is shared between a region and its neighbourhood,
    which is the reframing that lifted reflectance separation substantially.
    Returns ``INVALID_FEATURE_VALUE`` (NaN) when no usable ring exists, so an
    absent neighbourhood is never reported as a zero-valued contrast.
    """

    if not ring_present:
        return INVALID_FEATURE_VALUE
    return float((region_value - ring_value) / (abs(ring_value) + 1e-6))


def _circular_smooth(profile: np.ndarray, window: int) -> np.ndarray:
    """Return a wrap-around moving average of an angular profile."""

    window = max(1, int(window))
    values = np.asarray(profile, dtype=np.float64)
    if window <= 1 or values.size < 3:
        return values.astype(np.float64, copy=True)
    if window % 2 == 0:
        window += 1
    window = min(window, values.size if values.size % 2 else values.size - 1)
    pad = window // 2
    padded = np.concatenate((values[-pad:], values, values[:pad]))
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def _circular_window_indices(
    angular_samples: int,
    step_degrees: float,
    target_angle_degrees: float,
    half_width_degrees: float,
) -> np.ndarray:
    """Return contiguous wrap-around sample indices centred on a target angle."""

    center = int(round((target_angle_degrees % 360.0) / step_degrees)) % angular_samples
    half_span = max(1, int(round(half_width_degrees / step_degrees)))
    half_span = min(half_span, (angular_samples - 1) // 2)
    offsets = np.arange(-half_span, half_span + 1)
    return (center + offsets) % angular_samples


def _dip_descriptors(
    residual: np.ndarray,
    step_degrees: float,
    window_index: np.ndarray,
) -> tuple[float, float, float, float]:
    """Describe the shape of the reflectance dip inside an angular window.

    Returns the dip depth relative to the smooth baseline, the angular width at
    half depth, the mean of the two shoulder slopes, and the shoulder asymmetry.
    A wedge defect has abrupt edges, whereas an illumination gradient produces
    shallow shoulders and no well-defined width.
    """

    window_values = residual[window_index]
    local_index = int(np.argmin(window_values))
    center = int(window_index[local_index])
    depth = float(-residual[center])
    if depth <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    half_level = residual[center] / 2.0
    sample_count = residual.size
    limit = sample_count // 2
    left_run = 0
    while left_run < limit and residual[(center - left_run - 1) % sample_count] <= half_level:
        left_run += 1
    right_run = 0
    while right_run < limit and residual[(center + right_run + 1) % sample_count] <= half_level:
        right_run += 1
    width_degrees = float((left_run + right_run + 1) * step_degrees)

    gradient = np.abs(np.diff(window_values)) / max(step_degrees, 1e-6)
    left_slope = float(np.max(gradient[:local_index])) if local_index > 0 else 0.0
    right_slope = (
        float(np.max(gradient[local_index:])) if local_index < gradient.size else 0.0
    )
    slope_mean = float((left_slope + right_slope) / 2.0)
    asymmetry = float((left_slope - right_slope) / (left_slope + right_slope + 1e-8))
    return depth, width_degrees, slope_mean, asymmetry


POLAR_PROFILE_FEATURE_KEYS = (
    "angular_dip_depth",
    "angular_dip_width_degrees",
    "angular_shoulder_slope_mean",
    "angular_shoulder_asymmetry",
    "radial_persistence",
    "radial_sign_concordance",
    "radial_width_slope",
    "polar_profile_valid",
    "polar_valid_radius_count",
)


def sample_polar_profiles(
    corrected: np.ndarray,
    valid_mask: np.ndarray,
    disc_center: tuple[int, int],
    disc_radius_px: float,
    radial_fractions: tuple[float, ...] = (1.3, 2.0, 2.7, 3.5),
    angular_samples: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample disc-centred angular reflectance profiles at several radii.

    Args:
        corrected: Illumination-corrected grayscale image on the 0-255 scale.
        valid_mask: Non-zero where a pixel is usable retinal tissue.
        disc_center: Optic-disc centre in image pixel coordinates.
        disc_radius_px: Optic-disc radius in pixels.
        radial_fractions: Sampling radii expressed in disc radii.
        angular_samples: Number of angular samples over the full circle.

    Returns:
        Tuple of ``(profiles, valid, angles_degrees)`` where ``profiles`` holds
        normalized (0-1) intensities with shape ``(len(radial_fractions),
        angular_samples)``, ``valid`` is the matching boolean validity array,
        and ``angles_degrees`` are the sampled angles.
    """

    angles_degrees = np.arange(angular_samples, dtype=np.float64) * (
        360.0 / float(angular_samples)
    )
    angles = np.deg2rad(angles_degrees)
    radii = np.asarray(radial_fractions, dtype=np.float64) * float(disc_radius_px)
    columns = float(disc_center[0]) + radii[:, None] * np.cos(angles)[None, :]
    rows = float(disc_center[1]) + radii[:, None] * np.sin(angles)[None, :]
    height, width = corrected.shape[:2]
    inside = (columns >= 0) & (columns <= width - 1) & (rows >= 0) & (rows <= height - 1)
    column_index = np.clip(np.rint(columns), 0, width - 1).astype(np.int32)
    row_index = np.clip(np.rint(rows), 0, height - 1).astype(np.int32)
    profiles = corrected[row_index, column_index].astype(np.float64) / 255.0
    valid = inside & (valid_mask[row_index, column_index] > 0)
    return profiles, valid, angles_degrees


def compute_polar_profile_features(
    corrected_image: np.ndarray,
    valid_mask: np.ndarray,
    disc_center: tuple[int, int],
    disc_radius_px: float,
    target_angle_degrees: float,
    radial_fractions: tuple[float, ...] = (1.3, 2.0, 2.7, 3.5),
    angular_samples: int = 360,
    window_half_degrees: float = 30.0,
    smoothing_degrees: float = 5.0,
    baseline_degrees: float = 121.0,
    minimum_valid_fraction: float = 0.6,
) -> dict[str, float]:
    """Compute angular-profile shape and radial-persistence features (Families C and D).

    The measurements are defined natively on the disc-centred polar unwrap, so
    they describe the *shape* of the reflectance dip along the angular axis and
    its agreement across radii rather than its depth at a single location. Both
    properties are largely orthogonal to reflectance depth, which is what makes
    them useful for rejecting smooth illumination dips and narrow vessel shadows.

    Args:
        corrected_image: Illumination-corrected grayscale image (0-255 scale).
        valid_mask: Non-zero where a pixel is usable retinal tissue.
        disc_center: Optic-disc centre in image pixel coordinates.
        disc_radius_px: Optic-disc radius in pixels; non-positive disables the
            whole family and yields an explicit invalid result.
        target_angle_degrees: Disc-relative angle of the measured location.
        radial_fractions: Sampling radii in disc radii spanning the analysis band.
        angular_samples: Number of angular samples over the full circle.
        window_half_degrees: Half-width of the angular window around the target.
        smoothing_degrees: Pre-differentiation angular smoothing width.
        baseline_degrees: Width of the wide smoothing used as robust baseline.
        minimum_valid_fraction: Minimum valid-sample fraction required per radius.

    Returns:
        Mapping of the ``POLAR_PROFILE_FEATURE_KEYS`` feature values. All values
        are zero and ``polar_profile_valid`` is ``0.0`` when the profile cannot
        be measured, so callers can gate on validity instead of misreading zeros.
    """

    features = {key: 0.0 for key in POLAR_PROFILE_FEATURE_KEYS}
    if disc_radius_px <= 0 or angular_samples < 8 or not radial_fractions:
        return features

    profiles, valid, _ = sample_polar_profiles(
        corrected_image,
        valid_mask,
        disc_center,
        disc_radius_px,
        radial_fractions,
        angular_samples,
    )
    step_degrees = 360.0 / float(angular_samples)
    window_index = _circular_window_indices(
        angular_samples, step_degrees, target_angle_degrees, window_half_degrees
    )

    residuals: list[np.ndarray] = []
    used_fractions: list[float] = []
    for row, fraction in enumerate(radial_fractions):
        row_valid = valid[row]
        if float(np.mean(row_valid[window_index])) < minimum_valid_fraction:
            continue
        if not np.any(row_valid):
            continue
        values = profiles[row].copy()
        # Replace unusable samples (outside the field or on a vessel) with the
        # valid mean so smoothing does not propagate border artifacts.
        values[~row_valid] = float(np.mean(values[row_valid]))
        smoothed = _circular_smooth(values, round(smoothing_degrees / step_degrees))
        baseline = _circular_smooth(values, round(baseline_degrees / step_degrees))
        scale = float(abs(np.mean(baseline))) + 1e-6
        residuals.append((smoothed - baseline) / scale)
        used_fractions.append(float(fraction))

    if not residuals:
        return features

    stack = np.vstack(residuals)
    mean_residual = np.mean(stack, axis=0)
    depth, width_degrees, slope_mean, asymmetry = _dip_descriptors(
        mean_residual, step_degrees, window_index
    )

    per_radius_widths: list[float] = []
    for row in range(stack.shape[0]):
        _, row_width, _, _ = _dip_descriptors(stack[row], step_degrees, window_index)
        per_radius_widths.append(row_width)

    # Radial persistence: agreement of the angular profiles across radii. A
    # focal illumination dip is radially bounded and scores poorly; uncorrelated
    # noise cannot fake agreement across several independent radial slices.
    persistence = 0.0
    windowed = stack[:, window_index]
    if windowed.shape[0] >= 2:
        correlations: list[float] = []
        for first in range(windowed.shape[0]):
            for second in range(first + 1, windowed.shape[0]):
                left = windowed[first]
                right = windowed[second]
                if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
                    continue
                correlations.append(float(np.corrcoef(left, right)[0, 1]))
        persistence = float(np.mean(correlations)) if correlations else 0.0

    reference_sign = np.sign(mean_residual[window_index])
    concordance = float(
        np.mean(np.all(np.sign(windowed) == reference_sign[None, :], axis=0))
    )

    widening_slope = 0.0
    if len(used_fractions) >= 2 and any(value > 0.0 for value in per_radius_widths):
        widening_slope = float(
            np.polyfit(np.asarray(used_fractions), np.asarray(per_radius_widths), 1)[0]
        )

    features.update(
        {
            "angular_dip_depth": depth,
            "angular_dip_width_degrees": width_degrees,
            "angular_shoulder_slope_mean": slope_mean,
            "angular_shoulder_asymmetry": asymmetry,
            "radial_persistence": persistence,
            "radial_sign_concordance": concordance,
            "radial_width_slope": widening_slope,
            "polar_profile_valid": 1.0,
            "polar_valid_radius_count": float(stack.shape[0]),
        }
    )
    return features


def compute_features(
    patch: np.ndarray,
    defect_mask: np.ndarray | None = None,
    vessel_mask: np.ndarray | None = None,
    expected_fiber_angle_degrees: float | None = None,
    color_patch: np.ndarray | None = None,
    ring_width_px: int = DEFAULT_RING_WIDTH_PX,
    wide_ring_width_px: int = DEFAULT_WIDE_RING_WIDTH_PX,
    ring_context: RingContext | None = None,
    reference_context: RingReferenceContext | None = None,
) -> dict[str, float]:
    """Compute illumination-corrected, vessel-masked RNFL features.

    ``defect_mask`` defines the measurement *region* for every mask-derived
    feature (``corrected_reflectance``, the ring features, the ``region_*``
    features, and the ``rnfl_*`` geometry diagnostics). For a matched control
    patch the caller must pass the *same* lesion mask crop that was used for the
    paired defect patch (mask transplant) so both members of the pair are
    measured over an identical lesion-shaped region and neighborhood ring. When
    no mask is supplied the whole tissue area is used and the ring is empty; that
    mode is only appropriate for stand-alone, unpaired measurements.

    ``color_patch`` is the *original* BGR crop for the same location. When it is
    supplied *and* a usable ring exists the colour-channel (Family B) features
    are measured; otherwise they are ``INVALID_FEATURE_VALUE`` (NaN) and
    ``color_features_valid`` reports ``0.0``, so an unmeasurable colour contrast
    can never be mistaken for "no colour difference". ``ring_width_px`` and
    ``wide_ring_width_px`` set the narrow and wide neighbourhood ring widths used
    by the ring-referenced (Family A) measurements.

    ``ring_context`` optionally supplies an expanded crop of the same location.
    It lets the surrounding ring be measured *beyond* the fixed crop, which is
    required whenever the lesion fills the crop (``mask_fraction == 1.0``);
    without usable support the ring stays explicitly invalid.

    ``reference_context`` optionally supplies the whole-image geometry that the
    non-local reference tiers need. When it is present and the local ring is
    unmeasurable, :func:`resolve_ring_reference` falls back to a bounded grown
    context margin and then to same-eye disc-arc / radius-matched references,
    recording which tier served the region in ``ring_reference_tier``. Local
    validity is still reported separately as ``ring_valid_local``, and when no
    tier succeeds every ring-referenced feature remains NaN. Setting
    ``RNFL_RING_FALLBACK_ENABLED=0`` restricts resolution to the two local tiers.
    """

    corrected = (
        illumination_correct(patch)
        if patch.ndim == 3
        else patch.astype(np.float32, copy=False)
    )
    if corrected.max(initial=0.0) <= 1.5:
        corrected *= 255.0
    vessel = np.zeros(corrected.shape, dtype=np.uint8) if vessel_mask is None else (vessel_mask > 0).astype(np.uint8)
    defect = np.zeros(corrected.shape, dtype=np.uint8) if defect_mask is None else (defect_mask > 0).astype(np.uint8)
    tissue = vessel == 0
    fiber_angle_degrees = (
        90.0
        if expected_fiber_angle_degrees is None
        else float(expected_fiber_angle_degrees)
    )
    patch_arrays = _derived_arrays(corrected, fiber_angle_degrees)
    normalized = patch_arrays["normalized"]
    coherence = _masked_coherence(
        patch_arrays["magnitude"], patch_arrays["orientation"], tissue
    )
    along = _masked_mean(patch_arrays["along_weighted"], tissue)
    across = _masked_mean(patch_arrays["across_weighted"], tissue)

    # Patch-frame measurement region; the mask-geometry descriptors below stay
    # defined in this frame so their values are unchanged.
    region = defect.astype(bool) & tissue if np.any(defect) else tissue
    # Mask-only geometry support. Shape descriptors (elongation, angular span,
    # radial position) must describe the annotation polygon itself, so they are
    # measured on the lesion mask *without* intersecting the vessel-derived
    # tissue map. A transplanted control patch reuses the defect's lesion mask
    # but carries its own vessel crop; intersecting with tissue would therefore
    # give the two members of a pair different geometry values. Radiometric,
    # ring and continuity measurements keep using the vessel-intersected
    # ``region`` because they must not sample vessel pixels.
    geometry_region = defect.astype(bool) if np.any(defect) else tissue
    # Reference resolution: with an expanded context the ring is dilated beyond
    # the fixed crop, which restores ring support for wedges that fill the crop
    # entirely; when even that fails the ordered fallback ladder is consulted.
    frame = resolve_ring_reference(
        corrected=corrected,
        defect=defect,
        tissue=tissue,
        region=region,
        fiber_angle_degrees=fiber_angle_degrees,
        ring_width_px=ring_width_px,
        wide_ring_width_px=wide_ring_width_px,
        patch_arrays=patch_arrays,
        color_patch=color_patch,
        ring_context=ring_context,
        reference_context=reference_context,
    )
    frame_arrays = frame.arrays
    frame_normalized = frame_arrays["normalized"]
    frame_region = frame.region
    ring = frame.ring
    wide_ring = frame.wide_ring
    # Ring support is measured explicitly. A neighbourhood that is unavailable
    # even in the expanded frame (for example entirely vessel-masked) yields an
    # empty ring; every ring-referenced feature is then invalid, never zero.
    ring_pixel_count = int(np.count_nonzero(ring))
    wide_ring_pixel_count = int(np.count_nonzero(wide_ring))
    ring_valid = ring_pixel_count >= MIN_RING_PIXEL_COUNT
    wide_ring_valid = wide_ring_pixel_count >= MIN_WIDE_RING_PIXEL_COUNT
    region_mean = _masked_mean(frame_normalized, frame_region)
    ring_mean = _masked_mean(frame_normalized, ring)
    # Neighborhood-relative reflectance: how much the region differs from the
    # surrounding ring, normalized by the ring level so it is comparable across
    # illumination levels. Invalid (NaN) when no usable ring exists.
    relative_reflectance = _relative_to_ring(region_mean, ring_mean, ring_valid)
    # Region-restricted texture and orientation measurements avoid diluting the
    # lesion signal with the healthy tissue that fills most of a square patch.
    region_texture_contrast = _masked_std(frame_normalized, frame_region)
    region_along = _masked_mean(frame_arrays["along_weighted"], frame_region)
    region_across = _masked_mean(frame_arrays["across_weighted"], frame_region)
    region_orientation_disruption = float(
        region_across / (region_along + region_across + 1e-8)
    )

    # ------------------------------------------------------------------
    # Family A: ring-referenced versions of the existing measurements.
    # Only the reference frame changes; no new signal processing is added.
    # ------------------------------------------------------------------
    ring_present = bool(ring_valid)
    wide_ring_present = bool(wide_ring_valid)
    lbp_code = patch_arrays["lbp_code"]
    frame_lbp_code = frame_arrays["lbp_code"]
    frame_squared = frame_arrays["squared"]
    frame_magnitude = frame_arrays["magnitude"]
    frame_orientation = frame_arrays["orientation"]
    relative_reflectance_wide_ring = _relative_to_ring(
        region_mean, _masked_mean(frame_normalized, wide_ring), wide_ring_present
    )
    relative_texture_energy = _relative_to_ring(
        _masked_mean(frame_squared, frame_region),
        _masked_mean(frame_squared, wide_ring),
        wide_ring_present,
    )
    relative_local_contrast = _relative_to_ring(
        region_texture_contrast,
        _masked_std(frame_normalized, wide_ring),
        wide_ring_present,
    )
    relative_coherence = _relative_to_ring(
        _masked_coherence(frame_magnitude, frame_orientation, frame_region),
        _masked_coherence(frame_magnitude, frame_orientation, wide_ring),
        wide_ring_present,
    )
    relative_lbp_uniformity = _relative_to_ring(
        _lbp_uniformity(frame_lbp_code, frame_region),
        _lbp_uniformity(frame_lbp_code, wide_ring),
        wide_ring_present,
    )
    relative_gabor_along = _relative_to_ring(
        region_along,
        _masked_mean(frame_arrays["along_weighted"], wide_ring),
        wide_ring_present,
    )
    relative_gabor_across = _relative_to_ring(
        region_across,
        _masked_mean(frame_arrays["across_weighted"], wide_ring),
        wide_ring_present,
    )

    # ------------------------------------------------------------------
    # Family B: colour-channel contrast. The RNFL contributes most of its
    # reflectance at shorter wavelengths, so fibre loss attenuates green far
    # more than red while a shadow or vignette attenuates both in proportion.
    # The green-minus-red difference is therefore the confounder-rejecting term.
    # ------------------------------------------------------------------
    # Unmeasurable colour contrast is NaN, not zero: a zero would be read as
    # "no wavelength differential" and would falsely enlarge the valid-pair
    # count of every Family-B feature.
    channel_relative = {
        "blue": INVALID_FEATURE_VALUE,
        "green": INVALID_FEATURE_VALUE,
        "red": INVALID_FEATURE_VALUE,
    }
    saturation_fraction = INVALID_FEATURE_VALUE
    color_features_valid = 0.0
    color_source = frame.color_patch
    if (
        color_source is not None
        and color_source.ndim == 3
        and color_source.shape[2] >= 3
        and color_source.shape[:2] == frame_normalized.shape[:2]
        and ring_present
    ):
        for channel_index, channel_name in enumerate(("blue", "green", "red")):
            channel_corrected = illumination_correct(
                color_source[:, :, channel_index]
            ) / 255.0
            channel_relative[channel_name] = _relative_to_ring(
                _masked_mean(channel_corrected, frame_region),
                _masked_mean(channel_corrected, ring),
                True,
            )
        # Near-saturated red is common in the posterior pole and compresses the
        # differential, so the saturation fraction is exported as a covariate.
        saturated = np.any(color_source[:, :, :3] >= 250, axis=2)
        saturation_fraction = (
            float(np.mean(saturated[frame_region])) if np.any(frame_region) else 0.0
        )
        color_features_valid = 1.0
    green_red_relative_difference = float(
        channel_relative["green"] - channel_relative["red"]
    )
    green_red_relative_ratio = float(
        channel_relative["green"] / (abs(channel_relative["red"]) + 1e-6)
    )

    coordinates = (
        np.column_stack(np.nonzero(geometry_region))
        if np.any(geometry_region)
        else np.empty((0, 2))
    )
    if len(coordinates) >= 2:
        eigenvalues = np.linalg.eigvalsh(np.cov(coordinates, rowvar=False))
        elongation = float(math.sqrt(max(eigenvalues[-1], 0.0) / max(eigenvalues[0], 1e-8)))
        angular_span = float(np.ptp(np.arctan2(coordinates[:, 0], coordinates[:, 1])))
    else:
        elongation = 0.0
        angular_span = 0.0

    return {
        "texture_energy": _masked_mean(normalized**2, tissue),
        "lbp_uniformity": _lbp_uniformity(lbp_code),
        "orientation_dispersion": float(1.0 - coherence),
        "coherence": coherence,
        "mean_intensity": 255.0 * _masked_mean(normalized, tissue),
        "local_contrast": _masked_std(normalized, tissue),
        "clahe_response": 0.0,
        "vessel_prominence": float(np.mean(vessel)),
        "vessel_distance_px": 0.0,
        "corrected_reflectance": region_mean,
        "tissue_contrast": _masked_std(normalized, tissue),
        "illumination_residual": _masked_std(normalized, tissue),
        "gabor_along_fiber": along,
        "gabor_across_fiber": across,
        "gabor_orientation_disruption": float(across / (along + across + 1e-8)),
        "fiber_coherence": coherence,
        "ring_contrast": (
            float(region_mean - ring_mean) if ring_valid else INVALID_FEATURE_VALUE
        ),
        # Exact alias of ``ring_contrast``; exported for compatibility only and
        # excluded from the ranked family (see ``DUPLICATE_FEATURE_ALIASES``).
        "ring_reflectance_difference": (
            float(region_mean - ring_mean) if ring_valid else INVALID_FEATURE_VALUE
        ),
        "ring_pixel_count": float(ring_pixel_count),
        "ring_valid": 1.0 if ring_valid else 0.0,
        "wide_ring_pixel_count": float(wide_ring_pixel_count),
        "wide_ring_valid": 1.0 if wide_ring_valid else 0.0,
        "ring_context_expanded": 1.0 if frame.expanded else 0.0,
        # Reference provenance. ``ring_valid`` keeps its meaning of "a usable
        # reference exists"; ``ring_valid_local`` preserves the strict
        # local-neighbourhood answer so recovered images stay separable.
        "ring_reference_tier": frame.tier,
        "ring_reference_source": frame.source,
        "ring_reference_pixel_count": float(
            max(ring_pixel_count, wide_ring_pixel_count)
        ),
        "ring_valid_local": 1.0 if (frame.local_valid and ring_valid) else 0.0,
        "rnfl_radial_position": float(np.mean(coordinates[:, 0]) / max(corrected.shape[0] - 1, 1)) if len(coordinates) else 0.0,
        "rnfl_angular_span": angular_span,
        "rnfl_elongation": elongation,
        "rnfl_continuity": float(np.mean(region)),
        "tissue_valid_fraction": float(np.mean(tissue)),
        "vessel_fraction": float(np.mean(vessel)),
        "relative_reflectance": relative_reflectance,
        "region_texture_contrast": region_texture_contrast,
        "region_orientation_disruption": region_orientation_disruption,
        "relative_reflectance_wide_ring": relative_reflectance_wide_ring,
        "relative_texture_energy": relative_texture_energy,
        "relative_local_contrast": relative_local_contrast,
        "relative_coherence": relative_coherence,
        "relative_lbp_uniformity": relative_lbp_uniformity,
        "relative_gabor_along": relative_gabor_along,
        "relative_gabor_across": relative_gabor_across,
        "green_relative_reflectance": channel_relative["green"],
        "red_relative_reflectance": channel_relative["red"],
        "blue_relative_reflectance": channel_relative["blue"],
        "green_red_relative_difference": green_red_relative_difference,
        "green_red_relative_ratio": green_red_relative_ratio,
        "region_saturation_fraction": saturation_fraction,
        "color_features_valid": color_features_valid,
    }


EXTRA_PATCH_FEATURES = (
    "texture_energy",
    "lbp_uniformity",
    "orientation_dispersion",
    "coherence",
    "mean_intensity",
    "local_contrast",
    "clahe_response",
    "vessel_prominence",
    "vessel_fraction",
    "rnfl_continuity",
)


FEATURE_COLUMNS: tuple[str, ...] = tuple(PRIMARY_FEATURES) + tuple(
    name for name in EXTRA_PATCH_FEATURES if name not in PRIMARY_FEATURES
)


def _polar_valid_mask(context: ImageContext) -> np.ndarray:
    """Return the usable-tissue mask used for disc-centred polar sampling.

    Mirrors the mask built by ``rnfl_feature_analyze_image`` so the
    polar families are measured in exactly the same frame.
    """

    return ((context.retina_mask > 0) & (context.vessel_mask == 0)).astype(np.uint8)


def measure_region(
    context: ImageContext,
    mask_full: np.ndarray,
    mask_patch: np.ndarray,
    center_x: int,
    center_y: int,
    patch_size: int,
    polar_valid: np.ndarray,
) -> dict[str, Any]:
    """Measure one analysis window with the biomarker implementation above.

    Args:
        context: Per-image preprocessing context from
            :func:`rnfl_candidate_prepare_image`.
        mask_full: Whole-image measurement mask (lesion polygon, or a
            transplanted lesion polygon for a healthy image).
        mask_patch: Patch-sized crop of the measurement mask centred on the
            region. For a transplant this is the donor mask itself.
        center_x: Region centre column.
        center_y: Region centre row.
        patch_size: Square crop side length.
        polar_valid: Usable-tissue mask for the polar profile families.

    Returns:
        A merged mapping of patch features, polar-profile features, and
        region geometry/validity diagnostics.
    """

    disc = context.disc
    distance_px, angle_degrees, sector = patch_geometry(
        int(center_x),
        int(center_y),
        int(disc.center_x),
        int(disc.center_y),
        disc.laterality,
    )
    color_patch = crop_square(context.image, int(center_x), int(center_y), patch_size)
    features = compute_features(
        crop_square(context.corrected, int(center_x), int(center_y), patch_size),
        mask_patch,
        crop_square(context.vessel_mask, int(center_x), int(center_y), patch_size),
        angle_degrees + 90.0,
        color_patch=color_patch,
        # Wedge-shaped regions frequently fill the fixed crop; the expanded
        # context keeps the surrounding reference ring measurable beyond it.
        ring_context=build_ring_context(
            context.corrected,
            mask_full,
            context.vessel_mask,
            context.image,
            int(center_x),
            int(center_y),
            patch_size,
        ),
        # Whole-image geometry required by the non-local reference tiers
        # (``local_expanded_grown``, ``disc_arc``, ``radius_matched_tissue``).
        # It is supplied here, where the disc record and every mask already
        # exist, so optic-disc handling stays in one place; the local tiers and
        # every feature formula are unaffected.
        reference_context=RingReferenceContext(
            corrected_image=context.corrected,
            lesion_mask_full=mask_full,
            retina_mask=context.retina_mask,
            vessel_mask=context.vessel_mask,
            color_image=context.image,
            center_x=int(center_x),
            center_y=int(center_y),
            patch_size=int(patch_size),
            disc_center_x=int(disc.center_x),
            disc_center_y=int(disc.center_y),
            disc_radius_px=float(disc.radius_px),
            disc_status=disc.status,
        ),
    )
    polar_features = compute_polar_profile_features(
        context.corrected,
        polar_valid,
        (int(disc.center_x), int(disc.center_y)),
        float(disc.radius_px),
        angle_degrees,
    )
    merged: dict[str, Any] = {**features, **polar_features}
    merged.update(
        {
            "center_x": int(center_x),
            "center_y": int(center_y),
            "disc_center_x": int(disc.center_x),
            "disc_center_y": int(disc.center_y),
            "disc_radius_px": float(disc.radius_px),
            "disc_status": disc.status,
            "disc_confidence": float(disc.confidence),
            "laterality": disc.laterality,
            "sector": sector,
            "disc_distance_px": float(distance_px),
            "disc_angle_degrees": float(angle_degrees),
            "mask_fraction": float(np.count_nonzero(mask_patch) / max(1, mask_patch.size)),
            "measurement_patch_size": int(patch_size),
        }
    )
    return merged


def _nan_median(values: Iterable[Any]) -> float:
    """Return the NaN-aware median of possibly non-numeric values."""

    numeric: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numeric.append(number)
    if not numeric:
        return float("nan")
    return float(np.median(numeric))
