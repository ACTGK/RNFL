"""Per-image preprocessing: retinal field mask, illumination correction, vessel
exclusion mask, and optic-disc localisation.

``prepare_image`` runs every step once per fundus photograph and returns an
``ImageContext`` that all downstream biomarker measurements share.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ILLUMINATION_BACKENDS = ("auto", "spatial", "fft")


FFT_MIN_SIDE_PX = 1024


@dataclass(frozen=True)
class DiscEstimate:
    """Validated optic-disc localization and laterality state for one image."""

    center_x: int
    center_y: int
    radius_px: float
    confidence: float
    status: str
    laterality: str
    candidate_count: int
    field_border_distance_px: float
    reason: str


@dataclass(frozen=True)
class DiscOverride:
    """Image-specific optic-disc correction loaded from the override CSV."""

    center_x: int
    center_y: int
    radius_px: float
    laterality: str | None


def retinal_field_mask(image: np.ndarray) -> np.ndarray:
    """Estimate the visible retinal field to avoid selecting black border patches."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray > 8).astype(np.uint8) * 255
    kernel = np.ones((25, 25), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def infer_laterality(center_x: int, image_width: int, confidence: float) -> str:
    """Infer laterality from optic-disc position when confidence is sufficient."""

    if confidence < 0.45 or image_width <= 0:
        return "unknown"
    normalized_x = center_x / float(image_width)
    if normalized_x < 0.42:
        return "right"
    if normalized_x > 0.58:
        return "left"
    return "unknown"


def estimate_optic_disc_center(
    image: np.ndarray,
    retina_mask: np.ndarray,
    confidence_threshold: float = 0.45,
    override: DiscOverride | None = None,
) -> DiscEstimate:
    """Estimate and confidence-gate the optic-disc center from bright retinal cues."""

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]
    valid_values = lightness[retina_mask > 0]
    height, width = image.shape[:2]

    if override is not None:
        border_distance = float(
            min(
                override.center_x,
                override.center_y,
                width - 1 - override.center_x,
                height - 1 - override.center_y,
            )
        )
        return DiscEstimate(
            center_x=override.center_x,
            center_y=override.center_y,
            radius_px=override.radius_px,
            confidence=1.0,
            status="override",
            laterality=override.laterality
            or infer_laterality(override.center_x, width, 1.0),
            candidate_count=1,
            field_border_distance_px=border_distance,
            reason="configured_override",
        )

    if valid_values.size == 0:
        return DiscEstimate(
            width // 2,
            height // 2,
            0.0,
            0.0,
            "unreliable",
            "unknown",
            0,
            0.0,
            "empty_retinal_field",
        )

    threshold = np.percentile(valid_values, 99.0)
    bright = np.where((lightness >= threshold) & (retina_mask > 0), 255, 0).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((17, 17), dtype=np.uint8))
    component_count, _, statistics, centroids = cv2.connectedComponentsWithStats(bright)

    candidates: list[tuple[float, int, int, float]] = []
    for component_index in range(1, component_count):
        area = statistics[component_index, cv2.CC_STAT_AREA]
        if area < 100:
            continue
        center_x, center_y = centroids[component_index]
        component_width = statistics[component_index, cv2.CC_STAT_WIDTH]
        component_height = statistics[component_index, cv2.CC_STAT_HEIGHT]
        compactness = min(component_width, component_height) / max(
            component_width, component_height
        )
        radius = max(1.0, math.sqrt(float(area) / math.pi))
        score = float(area) * (0.7 + 0.3 * float(compactness))
        candidates.append(
            (score, int(round(center_x)), int(round(center_y)), radius)
        )

    if candidates:
        candidates.sort(key=lambda candidate: (-candidate[0], candidate[2], candidate[1]))
        score, center_x, center_y, radius = candidates[0]
        runner_up = candidates[1][0] if len(candidates) > 1 else 0.0
        area_score = min(1.0, score / max(float(height * width) * 0.03, 1.0))
        separation_score = min(1.0, score / max(runner_up, 1.0))
        confidence = min(1.0, 0.55 * area_score + 0.45 * separation_score)
        status = "accepted" if confidence >= confidence_threshold else "unreliable"
        border_distance = float(
            min(center_x, center_y, width - 1 - center_x, height - 1 - center_y)
        )
        return DiscEstimate(
            center_x=center_x,
            center_y=center_y,
            radius_px=radius,
            confidence=float(confidence),
            status=status,
            laterality=infer_laterality(center_x, width, float(confidence)),
            candidate_count=len(candidates),
            field_border_distance_px=border_distance,
            reason=(
                "bright_component"
                if status == "accepted"
                else "confidence_below_threshold"
            ),
        )

    return DiscEstimate(
        width // 2,
        height // 2,
        0.0,
        0.0,
        "unreliable",
        "unknown",
        0,
        0.0,
        "no_bright_disc_candidate",
    )


def gaussian_kernel_size(sigma: float) -> int:
    """Return the odd kernel width OpenCV derives for ``cv2.GaussianBlur`` with ``ksize=(0, 0)``.

    For ``CV_32F`` input OpenCV uses ``round(sigma * 8 + 1) | 1`` taps per axis; reproducing
    the rule here lets the FFT backend convolve with exactly the same kernel.
    """

    return int(round(sigma * 8.0 + 1.0)) | 1


def fft_gaussian_background(source: np.ndarray, sigma: float) -> np.ndarray:
    """Compute the same Gaussian background as ``cv2.GaussianBlur`` via an exact FFT convolution.

    The kernel taps come from ``cv2.getGaussianKernel`` with OpenCV's derived width, the image is
    padded with ``reflect`` (equal to ``BORDER_REFLECT_101``), and the separable kernel spectrum is
    applied in the frequency domain using ``numpy.fft``. Only floating-point rounding differs
    from the spatial result (measured below 1e-3 on the 0-255 scale).

    Args:
        source: Two-dimensional grayscale array.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        ``float32`` background with ``source.shape``.
    """

    if source.ndim != 2:
        raise ValueError("fft_gaussian_background expects a two-dimensional grayscale array.")
    ksize = gaussian_kernel_size(sigma)
    half = ksize // 2
    if half >= min(source.shape):
        raise ValueError("Kernel half-width must be smaller than the shortest image side.")
    taps = cv2.getGaussianKernel(ksize, sigma, cv2.CV_32F).astype(np.float64).ravel()
    padded = np.pad(source.astype(np.float64, copy=False), half, mode="reflect")
    padded_height, padded_width = padded.shape
    # Centre the kernel at the origin so the circular convolution is not shifted.
    kernel_rows = np.zeros(padded_height, dtype=np.float64)
    kernel_rows[:ksize] = taps
    kernel_rows = np.roll(kernel_rows, -half)
    kernel_cols = np.zeros(padded_width, dtype=np.float64)
    kernel_cols[:ksize] = taps
    kernel_cols = np.roll(kernel_cols, -half)
    spectrum = np.fft.fft(kernel_rows)[:, None] * np.fft.rfft(kernel_cols)[None, :]
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * spectrum, s=padded.shape)
    cropped = blurred[half : half + source.shape[0], half : half + source.shape[1]]
    return cropped.astype(np.float32)


def illumination_background(source: np.ndarray, sigma: float, backend: str = "auto") -> np.ndarray:
    """Return the large-sigma Gaussian illumination background using the requested backend.

    Args:
        source: Two-dimensional ``float32`` grayscale array.
        sigma: Gaussian standard deviation in pixels.
        backend: ``auto`` selects ``fft`` when the short side is at least ``FFT_MIN_SIDE_PX``
            pixels, otherwise ``spatial``; ``spatial`` forces ``cv2.GaussianBlur``; ``fft``
            forces the exact frequency-domain convolution.

    Returns:
        ``float32`` background with ``source.shape``.

    Raises:
        ValueError: If ``backend`` is not one of ``ILLUMINATION_BACKENDS``.
    """

    if backend not in ILLUMINATION_BACKENDS:
        raise ValueError(
            f"Unknown illumination backend {backend!r}; expected one of {ILLUMINATION_BACKENDS}."
        )
    resolved = backend
    if resolved == "auto":
        resolved = "fft" if min(source.shape) >= FFT_MIN_SIDE_PX else "spatial"
    # Safety fallback: reflect padding needs more pixels than the kernel half-width.
    if resolved == "fft" and gaussian_kernel_size(sigma) // 2 >= min(source.shape):
        resolved = "spatial"
    if resolved == "fft":
        return fft_gaussian_background(source, sigma)
    return cv2.GaussianBlur(source, (0, 0), sigma)


def illumination_correct(image: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Remove low-frequency fundus illumination from an image or grayscale array.

    Args:
        image: BGR image or grayscale array.
        backend: Illumination background backend; see ``illumination_background``.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    source = gray.astype(np.float32)
    sigma = max(3.0, min(gray.shape) / 12.0)
    background = illumination_background(source, sigma, backend)
    corrected = source / np.maximum(background, 1.0)
    return cv2.normalize(corrected, None, 0.0, 255.0, cv2.NORM_MINMAX).astype(np.float32)


def build_vessel_mask(image: np.ndarray) -> np.ndarray:
    """Build a reusable whole-image dark-vessel mask."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    background = cv2.GaussianBlur(gray, (0, 0), 3.0)
    response = cv2.subtract(background, gray)
    # The percentile alone is not a usable threshold: on a smoothly shaded
    # image the high-pass response is identically zero, the 92nd percentile is
    # therefore zero, and ``response >= 0`` marks *every* pixel as vessel. A
    # fully vessel-masked image leaves no tissue for any neighbourhood ring, so
    # every ring-referenced feature becomes unmeasurable for reasons that have
    # nothing to do with vasculature. Requiring a strictly positive darkening
    # of at least one grey level keeps the mask empty in that degenerate case,
    # which is the correct answer, and is a no-op on any real fundus image
    # whose 92nd-percentile response is already well above one grey level.
    threshold = max(float(np.percentile(response, 92.0)), 1.0)
    vessel_mask = (response >= threshold).astype(np.uint8)
    vessel_mask = cv2.morphologyEx(
        vessel_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    return cv2.dilate(vessel_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)


@dataclass(frozen=True)
class ImageContext:
    """Per-image preprocessing reused by every candidate of that image.

    The illumination correction, vessel mask, retinal field mask, and disc
    estimate are computed exactly once per image because the FFT illumination
    backend dominates the per-image cost.
    """

    image_id: str
    image: np.ndarray
    corrected: np.ndarray
    vessel_mask: np.ndarray
    retina_mask: np.ndarray
    disc: DiscEstimate
    issues: tuple[dict[str, Any], ...] = ()


def prepare_image(
    image_path: Path,
    illumination_backend: str = "auto",
    disc_confidence_threshold: float = 0.45,
    disc_override: DiscOverride | None = None,
) -> ImageContext | None:
    """Run the per-image preprocessing the candidate adapter depends on.

    The illumination correction, dark-vessel mask, retinal field mask, and
    optic-disc estimate are produced once so every analysis window of the
    image is measured in the same frame.

    Args:
        image_path: Path of the fundus image.
        illumination_backend: One of ``ILLUMINATION_BACKENDS``.
        disc_confidence_threshold: Minimum disc-localisation confidence before
            the estimate is marked ``unreliable``.
        disc_override: Optional manual disc correction for this image, normally
            supplied by the caller.

    Returns:
        An :class:`ImageContext`, or ``None`` when the image cannot be read.
    """

    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None

    retina_mask = retinal_field_mask(image)
    corrected = illumination_correct(image, illumination_backend)
    vessel_mask = build_vessel_mask(image)
    disc = estimate_optic_disc_center(
        image,
        retina_mask,
        disc_confidence_threshold,
        disc_override,
    )

    issues: list[dict[str, Any]] = []
    if disc.status == "unreliable":
        issues.append(
            {
                "image_id": path.stem,
                "type": "unreliable_disc",
                "reason": disc.reason,
                "confidence": disc.confidence,
            }
        )

    return ImageContext(
        image_id=path.stem,
        image=image,
        corrected=corrected,
        vessel_mask=vessel_mask,
        retina_mask=retina_mask,
        disc=disc,
        issues=tuple(issues),
    )
