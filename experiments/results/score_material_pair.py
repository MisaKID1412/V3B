"""Score one map against one independent reference in Experiment 2.

Each input uses its own binary support mask and oriented inscribed square. PNG
maps use the CHORD / Material Palette encoding. NPY inputs use the native
MatFusion tensor layout. Aggregate native-map scores within a backend, then
use the output's eligible reference exposures in paper_evaluation.py.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, NoReturn, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

RGB_MAPS = {"basecolor", "specular", "normal"}


SCALAR_MAPS = {"roughness", "metallic"}


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


@lru_cache(maxsize=None)
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_mean(values: Iterable[float | None]) -> float | None:
    selected = [float(value) for value in values if value is not None]
    if not selected:
        return None
    if not np.all(np.isfinite(selected)):
        fail("Attempted to aggregate a non-finite metric")
    return float(np.mean(selected))


def load_mask(path: Path) -> np.ndarray:
    if not path.is_file():
        fail(f"Missing common-support mask: {path}")
    try:
        with Image.open(path) as opened:
            mask = np.asarray(ImageOps.exif_transpose(opened).convert("L"), dtype=np.uint8) >= 128
    except Exception as exc:
        fail(f"Cannot decode common-support mask {path}: {exc}")
    if mask.ndim != 2 or not np.any(mask):
        fail(f"Common-support mask is empty or invalid: {path}")
    return mask


def crop_normalized(
    array: np.ndarray, box: tuple[float, float, float, float]
) -> np.ndarray:
    height, width = array.shape[:2]
    y0f, y1f, x0f, x1f = box
    y0 = max(0, min(height - 1, int(round(y0f * height))))
    y1 = max(y0 + 1, min(height, int(round(y1f * height))))
    x0 = max(0, min(width - 1, int(round(x0f * width))))
    x1 = max(x0 + 1, min(width, int(round(x1f * width))))
    return array[y0:y1, x0:x1]


def resize_channels(array: np.ndarray, size: int) -> np.ndarray:
    if array.ndim != 3:
        fail(f"Expected HxWxC array, got {array.shape}")
    output: list[np.ndarray] = []
    for channel in range(array.shape[2]):
        image = Image.fromarray(array[..., channel].astype(np.float32), mode="F")
        resized = image.resize((size, size), Image.Resampling.LANCZOS)
        output.append(np.asarray(resized, dtype=np.float64))
    result = np.stack(output, axis=-1)
    if not np.all(np.isfinite(result)):
        fail("Resize produced non-finite values")
    return result


def load_png_map(path: Path, map_name: str) -> np.ndarray:
    if not path.is_file():
        fail(f"Missing PBR map: {path}")
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            if map_name in RGB_MAPS:
                array = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
            elif map_name in SCALAR_MAPS:
                raw = np.asarray(image)
                if raw.ndim == 3:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
                    disagreement = float(np.max(np.ptp(rgb, axis=2)))
                    if disagreement > 2.0 / 255.0 + 1e-12:
                        fail(f"Scalar map has inconsistent RGB channels ({disagreement}): {path}")
                    array = np.mean(rgb, axis=2, keepdims=True)
                else:
                    array = np.asarray(image.convert("L"), dtype=np.float64)[..., None] / 255.0
            else:
                fail(f"Unsupported PNG map name: {map_name}")
    except RuntimeError:
        raise
    except Exception as exc:
        fail(f"Cannot decode PBR map {path}: {exc}")
    if array.shape[0] < 32 or array.shape[1] < 32:
        fail(f"PBR map is too small ({array.shape[1]}x{array.shape[0]}): {path}")
    if not np.all(np.isfinite(array)):
        fail(f"PBR map contains non-finite values: {path}")
    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        fail(f"Decoded PNG map is outside [0,1]: {path}")
    return array


def load_matfusion_tensor(path: Path) -> np.ndarray:
    if not path.is_file():
        fail(f"Missing MatFusion tensor: {path}")
    try:
        value = np.load(path, allow_pickle=False)
    except Exception as exc:
        fail(f"Cannot load MatFusion tensor {path}: {exc}")
    if value.ndim != 3 or value.shape[2] != 10:
        fail(f"MatFusion tensor must have shape HxWx10, got {value.shape}: {path}")
    if value.shape[0] < 32 or value.shape[1] < 32:
        fail(f"MatFusion tensor is too small: {value.shape}: {path}")
    if not np.issubdtype(value.dtype, np.floating):
        fail(f"MatFusion tensor must be floating-point, got {value.dtype}: {path}")
    value = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(value)):
        fail(f"MatFusion tensor contains non-finite values: {path}")
    minimum = float(value.min())
    maximum = float(value.max())
    if minimum < -1e-5 or maximum > 1.0 + 1e-5:
        fail(f"MatFusion tensor is outside [0,1] ({minimum}, {maximum}): {path}")
    return np.clip(value, 0.0, 1.0)


def matfusion_map(tensor: np.ndarray, map_name: str) -> np.ndarray:
    slices = {
        "basecolor": slice(0, 3),
        "specular": slice(3, 6),
        "roughness": slice(6, 7),
        "normal": slice(7, 10),
    }
    if map_name not in slices:
        fail(f"Unsupported MatFusion map: {map_name}")
    return tensor[..., slices[map_name]]


def prepare_map(
    array: np.ndarray,
    map_name: str,
    box: tuple[float, float, float, float],
    analysis_size: int,
    max_invalid_normal_fraction: float,
) -> tuple[np.ndarray, float]:
    cropped = crop_normalized(array, box)
    resized = resize_channels(cropped, analysis_size)
    if map_name != "normal":
        return np.clip(resized, 0.0, 1.0), 0.0
    vectors = resized * 2.0 - 1.0
    lengths = np.linalg.norm(vectors, axis=2, keepdims=True)
    invalid = lengths[..., 0] <= 1e-8
    invalid_fraction = float(np.mean(invalid))
    if invalid_fraction > max_invalid_normal_fraction:
        fail(
            f"Normal map has {invalid_fraction:.6f} zero-length vectors; maximum is "
            f"{max_invalid_normal_fraction:.6f}"
        )
    vectors = vectors / np.maximum(lengths, 1e-8)
    vectors[invalid] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if not np.all(np.isfinite(vectors)):
        fail("Normal-vector normalization produced non-finite values")
    return vectors, invalid_fraction


def probability_histogram(
    values: np.ndarray, bins: int, value_range: tuple[float, float]
) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64).reshape(-1), *value_range)
    counts, _ = np.histogram(clipped, bins=bins, range=value_range)
    probability = counts.astype(np.float64) + 1e-12
    return probability / probability.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-30)
    q = q / max(float(q.sum()), 1e-30)
    middle = 0.5 * (p + q)
    value = 0.5 * np.sum(p * np.log2(p / middle)) + 0.5 * np.sum(q * np.log2(q / middle))
    if not np.isfinite(value):
        fail("Jensen-Shannon computation produced a non-finite value")
    return float(np.clip(value, 0.0, 1.0))


def normalized_hist_wasserstein(p: np.ndarray, q: np.ndarray) -> float:
    value = float(np.mean(np.abs(np.cumsum(p) - np.cumsum(q))))
    if not np.isfinite(value):
        fail("Histogram Wasserstein computation produced a non-finite value")
    return value


def similarity_from_js(divergence: float) -> float:
    return float(np.clip(1.0 - math.sqrt(divergence), 0.0, 1.0))


def radial_power_distribution(
    channel: np.ndarray, bins: int, constant_tolerance: float
) -> np.ndarray | None:
    channel = np.asarray(channel, dtype=np.float64)
    if not np.all(np.isfinite(channel)):
        fail("Spectrum input contains non-finite values")
    if float(np.ptp(channel)) <= constant_tolerance:
        return None
    centered = channel - float(np.mean(channel))
    height, width = centered.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered * window))) ** 2
    if not np.all(np.isfinite(power)) or float(power.sum()) <= 1e-24:
        return None
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    minimum = max(2.0 / min(height, width), 1e-6)
    edges = np.linspace(minimum, 0.5, bins + 1)
    radial = np.zeros(bins, dtype=np.float64)
    for index in range(bins):
        support = (radius >= edges[index]) & (radius < edges[index + 1])
        if np.any(support):
            radial[index] = float(np.mean(power[support]))
    radial += 1e-30
    radial /= radial.sum()
    return radial


def gradient_magnitude(channel: np.ndarray) -> np.ndarray:
    dy, dx = np.gradient(np.asarray(channel, dtype=np.float64))
    result = np.sqrt(dx * dx + dy * dy)
    if not np.all(np.isfinite(result)):
        fail("Gradient computation produced non-finite values")
    return result


def spectrum_pair(
    reference: np.ndarray | None, trace: np.ndarray | None
) -> tuple[float | None, float | None, str]:
    if reference is None and trace is None:
        # There is no spatial structure to compare.  This family is excluded
        # rather than being awarded a perfect structural score.
        return None, None, "both_constant_excluded"
    if reference is None or trace is None:
        return 1.0, 0.0, "one_sided_constant_penalized"
    divergence = js_divergence(reference, trace)
    return divergence, similarity_from_js(divergence), "compared"


def compute_map_metrics(
    reference: np.ndarray,
    trace: np.ndarray,
    map_name: str,
    histogram_bins: int,
    radial_bins: int,
    constant_tolerance: float,
) -> dict[str, Any]:
    if reference.shape != trace.shape:
        fail(f"Prepared map shapes differ: {reference.shape} vs {trace.shape}")
    if reference.ndim != 3 or reference.shape[2] not in (1, 3):
        fail(f"Unsupported prepared map shape: {reference.shape}")
    value_range = (-1.0, 1.0) if map_name == "normal" else (0.0, 1.0)

    distribution_js: list[float] = []
    distribution_wasserstein: list[float] = []
    radial_js: list[float | None] = []
    radial_similarity: list[float | None] = []
    gradient_js: list[float | None] = []
    gradient_similarity: list[float | None] = []
    reference_ranges: list[float] = []
    trace_ranges: list[float] = []
    radial_states: list[str] = []
    gradient_states: list[str] = []

    for channel in range(reference.shape[2]):
        ref = reference[..., channel]
        traced = trace[..., channel]
        reference_ranges.append(float(np.ptp(ref)))
        trace_ranges.append(float(np.ptp(traced)))

        ref_hist = probability_histogram(ref, histogram_bins, value_range)
        trace_hist = probability_histogram(traced, histogram_bins, value_range)
        divergence = js_divergence(ref_hist, trace_hist)
        distribution_js.append(divergence)
        distribution_wasserstein.append(normalized_hist_wasserstein(ref_hist, trace_hist))

        ref_spectrum = radial_power_distribution(ref, radial_bins, constant_tolerance)
        trace_spectrum = radial_power_distribution(traced, radial_bins, constant_tolerance)
        spectrum_js, spectrum_similarity, state = spectrum_pair(ref_spectrum, trace_spectrum)
        radial_js.append(spectrum_js)
        radial_similarity.append(spectrum_similarity)
        radial_states.append(state)

        ref_gradient = gradient_magnitude(ref)
        trace_gradient = gradient_magnitude(traced)
        ref_gradient_spectrum = radial_power_distribution(
            ref_gradient, radial_bins, constant_tolerance
        )
        trace_gradient_spectrum = radial_power_distribution(
            trace_gradient, radial_bins, constant_tolerance
        )
        gradient_spectrum_js, gradient_spectrum_similarity, gradient_state = spectrum_pair(
            ref_gradient_spectrum, trace_gradient_spectrum
        )
        gradient_js.append(gradient_spectrum_js)
        gradient_similarity.append(gradient_spectrum_similarity)
        gradient_states.append(gradient_state)

    distribution_js_mean = float(np.mean(distribution_js))
    distribution_similarity = similarity_from_js(distribution_js_mean)
    radial_js_mean = finite_mean(radial_js)
    radial_similarity_mean = finite_mean(radial_similarity)
    gradient_js_mean = finite_mean(gradient_js)
    gradient_similarity_mean = finite_mean(gradient_similarity)
    component_scores: list[float | None] = [
        distribution_similarity, radial_similarity_mean, gradient_similarity_mean,
    ]
    composite = finite_mean(component_scores)
    assert composite is not None

    result: dict[str, Any] = {
        "channel_count": int(reference.shape[2]),
        "reference_value_min": float(reference.min()),
        "reference_value_max": float(reference.max()),
        "trace_value_min": float(trace.min()),
        "trace_value_max": float(trace.max()),
        "reference_constant_channel_count": int(sum(
            value <= constant_tolerance for value in reference_ranges
        )),
        "trace_constant_channel_count": int(sum(
            value <= constant_tolerance for value in trace_ranges
        )),
        "one_sided_constant_channel_count": int(sum(
            (left <= constant_tolerance) != (right <= constant_tolerance)
            for left, right in zip(reference_ranges, trace_ranges)
        )),
        "reference_dynamic_range_mean": float(np.mean(reference_ranges)),
        "trace_dynamic_range_mean": float(np.mean(trace_ranges)),
        "channel_distribution_js_mean": distribution_js_mean,
        "channel_distribution_similarity": distribution_similarity,
        "channel_distribution_wasserstein_mean": float(np.mean(distribution_wasserstein)),
        "radial_power_spectrum_js_mean": radial_js_mean,
        "radial_power_spectrum_similarity": radial_similarity_mean,
        "radial_channels_compared": int(sum(state == "compared" for state in radial_states)),
        "radial_channels_one_sided_constant": int(sum(
            state == "one_sided_constant_penalized" for state in radial_states
        )),
        "radial_channels_both_constant_excluded": int(sum(
            state == "both_constant_excluded" for state in radial_states
        )),
        "gradient_power_spectrum_js_mean": gradient_js_mean,
        "gradient_power_spectrum_similarity": gradient_similarity_mean,
        "gradient_channels_compared": int(sum(state == "compared" for state in gradient_states)),
        "gradient_channels_one_sided_constant": int(sum(
            state == "one_sided_constant_penalized" for state in gradient_states
        )),
        "gradient_channels_both_constant_excluded": int(sum(
            state == "both_constant_excluded" for state in gradient_states
        )),
        "defined_metric_family_count": int(sum(value is not None for value in component_scores)),
        "phase_insensitive_map_consistency_score": composite,
    }
    for key, value in result.items():
        if isinstance(value, float) and not np.isfinite(value):
            fail(f"Metric {key} is non-finite")
    return result


OKLAB_DIRECTION_COUNT = 32


OKLAB_DIRECTION_SET_VERSION = "spherical_fibonacci_full_sphere_n32_v1"


SUPPORT_ROTATION_ANGLES_DEG = tuple(range(180))


SUPPORT_SAFE_EROSION_RADIUS_PX = 4


SUPPORT_ROTATION_INTERPOLATION = cv2.INTER_LINEAR


_SUPPORT_CROP_CACHE_BY_SHA256: dict[
    str,
    tuple[tuple[float, float, float, float, float], float, int, int, int, int],
] = {}


def frozen_oklab_projection_directions() -> np.ndarray:
    """Return a deterministic, RNG-free spherical Fibonacci direction set."""
    index = np.arange(OKLAB_DIRECTION_COUNT, dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - 2.0 * (index + 0.5) / OKLAB_DIRECTION_COUNT
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    angle = golden_angle * index
    directions = np.column_stack((
        radius * np.cos(angle),
        radius * np.sin(angle),
        z,
    ))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions.setflags(write=False)
    return directions


OKLAB_PROJECTION_DIRECTIONS = frozen_oklab_projection_directions()


OKLAB_DIRECTION_SET_SHA256 = hashlib.sha256(
    np.ascontiguousarray(OKLAB_PROJECTION_DIRECTIONS.astype("<f8")).tobytes()
).hexdigest()


def expanded_rotation_matrix(
    shape: tuple[int, int],
    angle_deg: float,
) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = shape
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    cosine = abs(float(matrix[0, 0]))
    sine = abs(float(matrix[0, 1]))
    rotated_width = int(math.ceil(height * sine + width * cosine))
    rotated_height = int(math.ceil(height * cosine + width * sine))
    matrix[0, 2] += rotated_width / 2.0 - center[0]
    matrix[1, 2] += rotated_height / 2.0 - center[1]
    return matrix, (rotated_width, rotated_height)


def rotate_expand(
    array: np.ndarray,
    angle_deg: float,
    interpolation: int,
) -> np.ndarray:
    matrix, output_size = expanded_rotation_matrix(array.shape[:2], angle_deg)
    rotated = cv2.warpAffine(
        array,
        matrix,
        output_size,
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if array.ndim == 3 and rotated.ndim == 2:
        rotated = rotated[..., None]
    return rotated


def largest_true_square(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return the first top-left occurrence of the exact largest all-true square."""
    if mask.ndim != 2 or not np.any(mask):
        fail("Cannot find an all-valid square in an empty support mask")
    integral = cv2.integral(mask.astype(np.uint8), sdepth=cv2.CV_32S)
    low, high = 1, min(mask.shape)
    best: tuple[int, int, int] | None = None
    while low <= high:
        side = (low + high) // 2
        sums = (
            integral[side:, side:]
            - integral[:-side, side:]
            - integral[side:, :-side]
            + integral[:-side, :-side]
        )
        locations = np.argwhere(sums == side * side)
        if locations.size:
            y0, x0 = (int(value) for value in locations[0])
            best = (y0, x0, side)
            low = side + 1
        else:
            high = side - 1
    if best is None:
        fail("No all-valid square exists in support mask")
    y0, x0, side = best
    return y0, y0 + side, x0, x0 + side


@lru_cache(maxsize=None)
def support_crop_and_fraction(
    path_text: str,
) -> tuple[tuple[float, float, float, float, float], float, str, int, int, int, int]:
    """Freeze a rotation-equivariant square crop without inspecting model values."""
    path = Path(path_text)
    mask_sha = sha256_file(path)
    cached = _SUPPORT_CROP_CACHE_BY_SHA256.get(mask_sha)
    if cached is not None:
        crop, fraction, side, support_pixels, mask_height, mask_width = cached
        return crop, fraction, mask_sha, side, support_pixels, mask_height, mask_width

    mask = load_mask(path)
    support_pixels = int(np.count_nonzero(mask))
    kernel_side = 2 * SUPPORT_SAFE_EROSION_RADIUS_PX + 1
    safe_mask = cv2.erode(
        mask.astype(np.uint8),
        np.ones((kernel_side, kernel_side), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    if not np.any(safe_mask):
        # Erosion is diagnostic rather than an observation eligibility gate.
        # Thin but non-empty frozen supports therefore use their native mask.
        safe_mask = mask

    best_side = 0
    best_angle = 0
    best_square = (0, 0, 0, 0)
    best_shape = safe_mask.shape
    # Angles are visited in increasing order.  Keeping the first equal-area
    # solution freezes the tie-break without using any model output values.
    for angle_deg in SUPPORT_ROTATION_ANGLES_DEG:
        rotated = rotate_expand(
            safe_mask.astype(np.uint8),
            float(angle_deg),
            cv2.INTER_NEAREST,
        ) > 0
        square = largest_true_square(rotated)
        y0, y1, x0, x1 = square
        side = min(y1 - y0, x1 - x0)
        if side > best_side:
            best_side = side
            best_angle = int(angle_deg)
            best_square = square
            best_shape = rotated.shape

    y0, y1, x0, x1 = best_square
    height, width = best_shape
    crop = (
        float(best_angle),
        y0 / height,
        y1 / height,
        x0 / width,
        x1 / width,
    )
    fraction = float(best_side * best_side / support_pixels)
    cached = (
        crop,
        fraction,
        best_side,
        support_pixels,
        int(mask.shape[0]),
        int(mask.shape[1]),
    )
    _SUPPORT_CROP_CACHE_BY_SHA256[mask_sha] = cached
    return (
        crop,
        fraction,
        mask_sha,
        best_side,
        support_pixels,
        int(mask.shape[0]),
        int(mask.shape[1]),
    )


def gradient_magnitude_distribution_metrics(
    reference: np.ndarray,
    route: np.ndarray,
    map_name: str,
    histogram_bins: int,
) -> dict[str, float]:
    """Compare gradient magnitudes without assuming pixel correspondence."""
    if reference.shape != route.shape or reference.ndim != 3:
        fail(
            "Gradient-distribution inputs must have matching HxWxC shapes, got "
            f"{reference.shape} and {route.shape}"
        )
    # A finite difference in one axis is bounded by the channel's full range;
    # the 2-D magnitude is therefore bounded by sqrt(2) times that range.
    channel_span = 2.0 if map_name == "normal" else 1.0
    value_range = (0.0, math.sqrt(2.0) * channel_span)
    divergences: list[float] = []
    wasserstein: list[float] = []
    for channel in range(reference.shape[2]):
        ref_dy, ref_dx = np.gradient(reference[..., channel])
        route_dy, route_dx = np.gradient(route[..., channel])
        ref_gradient = np.sqrt(ref_dx * ref_dx + ref_dy * ref_dy)
        route_gradient = np.sqrt(route_dx * route_dx + route_dy * route_dy)
        ref_hist = probability_histogram(ref_gradient, histogram_bins, value_range)
        route_hist = probability_histogram(route_gradient, histogram_bins, value_range)
        divergences.append(js_divergence(ref_hist, route_hist))
        wasserstein.append(normalized_hist_wasserstein(ref_hist, route_hist))
    divergence = float(np.mean(divergences))
    return {
        "gradient_magnitude_distribution_js_mean": divergence,
        "gradient_magnitude_distribution_wasserstein_mean": float(
            np.mean(wasserstein)
        ),
        "gradient_magnitude_distribution_similarity": similarity_from_js(divergence),
    }


def encoded_srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert encoded RGB triplets in [0,1] to OKLab without external packages."""
    value = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    if value.ndim < 2 or value.shape[-1] != 3:
        fail(f"OKLab conversion requires an array ending in three channels: {value.shape}")
    linear = np.where(
        value <= 0.04045,
        value / 12.92,
        ((value + 0.055) / 1.055) ** 2.4,
    )
    red, green, blue = np.moveaxis(linear, -1, 0)
    l_value = 0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue
    m_value = 0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue
    s_value = 0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue
    l_root = np.cbrt(l_value)
    m_root = np.cbrt(m_value)
    s_root = np.cbrt(s_value)
    result = np.stack((
        0.2104542553 * l_root + 0.7936177850 * m_root - 0.0040720468 * s_root,
        1.9779984951 * l_root - 2.4285922050 * m_root + 0.4505937099 * s_root,
        0.0259040371 * l_root + 0.7827717662 * m_root - 0.8086757660 * s_root,
    ), axis=-1)
    if not np.all(np.isfinite(result)):
        fail("OKLab conversion produced non-finite values")
    return result


def oklab_srgb_cube_diameter() -> float:
    corners = np.asarray([
        [red, green, blue]
        for red in (0.0, 1.0)
        for green in (0.0, 1.0)
        for blue in (0.0, 1.0)
    ], dtype=np.float64)
    lab = encoded_srgb_to_oklab(corners)
    pairwise = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2)
    diameter = float(np.max(pairwise))
    if not np.isfinite(diameter) or diameter <= 0.0:
        fail("Cannot establish the frozen OKLab sRGB-cube diameter")
    return diameter


OKLAB_SRGB_CUBE_DIAMETER = oklab_srgb_cube_diameter()


def joint_oklab_sliced_wasserstein_metrics(
    reference: np.ndarray,
    route: np.ndarray,
    map_name: str,
) -> dict[str, Any]:
    """Compare joint perceptual-color distributions without pixel correspondence."""
    common = {
        "joint_oklab_direction_set_version": OKLAB_DIRECTION_SET_VERSION,
        "joint_oklab_direction_set_sha256": OKLAB_DIRECTION_SET_SHA256,
        "joint_oklab_projection_direction_count": OKLAB_DIRECTION_COUNT,
        "joint_oklab_sliced_wasserstein_normalizer": OKLAB_SRGB_CUBE_DIAMETER,
        "joint_oklab_sampling_rule": (
            "all_pixels_after_independent_maximum_oriented_all_valid_square_crop_"
            "and_isotropic_analysis_resize"
        ),
    }
    if map_name != "basecolor":
        return {
            **common,
            "joint_oklab_sliced_wasserstein_applicable": False,
            "joint_oklab_sample_count_per_image": None,
            "joint_oklab_sliced_wasserstein_distance": None,
            "joint_oklab_sliced_wasserstein_similarity": None,
        }
    if reference.shape != route.shape:
        fail(
            "Joint OKLab distribution inputs must have equal sample counts, got "
            f"{reference.shape} and {route.shape}"
        )
    if reference.ndim != 3 or reference.shape[2] != 3:
        fail(f"Basecolor joint OKLab comparison requires HxWx3 maps: {reference.shape}")

    reference_lab = encoded_srgb_to_oklab(reference).reshape(-1, 3)
    route_lab = encoded_srgb_to_oklab(route).reshape(-1, 3)
    reference_projected = reference_lab @ OKLAB_PROJECTION_DIRECTIONS.T
    route_projected = route_lab @ OKLAB_PROJECTION_DIRECTIONS.T
    # Sorting destroys pixel identity before comparison.  Each direction is an
    # empirical one-dimensional distribution, so no route pixel is paired with
    # a GT pixel at the same coordinate.
    reference_sorted = np.sort(reference_projected, axis=0)
    route_sorted = np.sort(route_projected, axis=0)
    per_direction = np.mean(np.abs(reference_sorted - route_sorted), axis=0)
    distance = float(np.mean(per_direction))
    similarity = float(np.clip(
        1.0 - distance / OKLAB_SRGB_CUBE_DIAMETER,
        0.0,
        1.0,
    ))
    if not np.isfinite(distance) or not np.isfinite(similarity):
        fail("Joint OKLab sliced-Wasserstein comparison produced non-finite values")
    return {
        **common,
        "joint_oklab_sliced_wasserstein_applicable": True,
        "joint_oklab_sample_count_per_image": int(reference_lab.shape[0]),
        "joint_oklab_sliced_wasserstein_distance": distance,
        "joint_oklab_sliced_wasserstein_similarity": similarity,
    }


def load_input(path, mask, map_name):
    raw = matfusion_map(load_matfusion_tensor(path), map_name) if path.suffix.lower() == ".npy" else load_png_map(path, map_name)
    crop, *_ = support_crop_and_fraction(str(mask))
    angle, y0, y1, x0, x1 = crop
    rotated = rotate_expand(np.asarray(raw, dtype=np.float64), angle, SUPPORT_ROTATION_INTERPOLATION)
    array, _ = prepare_map(rotated, map_name, (y0, y1, x0, x1), 256, 0.01)
    return array


def score_pair(prediction, reference, map_name):
    metrics = compute_map_metrics(reference, prediction, map_name, 128, 64, 1e-6)
    metrics.update(gradient_magnitude_distribution_metrics(reference, prediction, map_name, 128))
    metrics.update(joint_oklab_sliced_wasserstein_metrics(reference, prediction, map_name))
    terms = ["channel_distribution_similarity", "radial_power_spectrum_similarity",
             "gradient_magnitude_distribution_similarity", "gradient_power_spectrum_similarity"]
    if map_name == "basecolor":
        terms.append("joint_oklab_sliced_wasserstein_similarity")
    components = {k: metrics[k] for k in terms}
    return {"similarity": finite_mean(components.values()), "components": components}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", choices=("basecolor", "normal", "roughness", "metallic", "specular"))
    parser.add_argument("prediction", type=Path)
    parser.add_argument("prediction_mask", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reference_mask", type=Path)
    args = parser.parse_args()
    prediction = load_input(args.prediction, args.prediction_mask, args.map)
    reference = load_input(args.reference, args.reference_mask, args.map)
    print(json.dumps(score_pair(prediction, reference, args.map), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
