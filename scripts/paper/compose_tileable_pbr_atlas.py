#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


LABEL_COLORS = np.asarray(
    [
        [217, 91, 91],
        [74, 151, 211],
        [236, 184, 69],
        [91, 178, 126],
        [164, 107, 194],
        [83, 190, 190],
        [190, 142, 83],
        [95, 95, 95],
    ],
    dtype=np.uint8,
)

PBR_CHANNELS = ("basecolor", "normal", "roughness", "metallic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compose face-sized PBR atlases from CHORD-estimated tileable materials. "
            "The material tile repeat period is derived from the selected crop's "
            "true footprint in the face atlas; CHORD maps are never stretched to a face."
        )
    )
    parser.add_argument("--current-run-dir", type=Path, required=True)
    parser.add_argument(
        "--layout-dir",
        type=Path,
        default=None,
        help=(
            "Material-placement directory that provides labels/soft weights and selected "
            "material stems. Defaults to current-run-dir/material_placement_v11_legacyraw_originalweights."
        ),
    )
    parser.add_argument("--tileable-input-dir", type=Path, required=True)
    parser.add_argument("--chord-output-dir", type=Path, required=True)
    parser.add_argument(
        "--candidate-metadata",
        type=Path,
        default=None,
        help=(
            "metadata_view_contributor_chord_inputs.json. Defaults to "
            "current-run-dir/metadata_view_contributor_chord_inputs.json, then "
            "current-run-dir/view_contributor_chord_v3n_multi_exemplar_materials/metadata_view_contributor_chord_inputs.json."
        ),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--atlas-resolution-scale", type=float, default=2.0)
    parser.add_argument("--use-soft-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--field-mode",
        choices=("periodic", "stochastic", "scale_quilt"),
        default="scale_quilt",
        help=(
            "periodic repeats one tile exactly; stochastic keeps the same physical "
            "period but fills the face with random phase; scale_quilt first restores "
            "the CHORD map to the selected patch footprint in atlas texels, then uses "
            "min-cut quilting with block sizes measured in those atlas texels."
        ),
    )
    parser.add_argument("--quilt-block-frac", type=float, default=0.45)
    parser.add_argument("--quilt-overlap-frac", type=float, default=0.28)
    parser.add_argument("--min-quilt-block", type=int, default=96)
    parser.add_argument("--max-quilt-block", type=int, default=260)
    parser.add_argument("--high-texture-sobel-threshold", type=float, default=0.028)
    parser.add_argument(
        "--low-texture-residual-strength",
        type=float,
        default=0.35,
        help=(
            "For low-gradient materials, expand the restored footprint patch at "
            "its atlas scale instead of stretching it to the full face. This value "
            "keeps a controlled amount of patch residual after low-pass blending."
        ),
    )
    parser.add_argument(
        "--low-contrast-structure-normal-threshold",
        type=float,
        default=0.03,
        help=(
            "If a low-albedo-gradient material has normal-map structure above this "
            "level, keep the albedo/roughness structure at footprint scale instead "
            "of treating it as a flat smooth material."
        ),
    )
    parser.add_argument(
        "--low-contrast-structure-detail-gain",
        type=float,
        default=1.75,
        help=(
            "Contrast gain for weak but real structural detail, applied only after "
            "the material has been identified as low-contrast structured."
        ),
    )
    parser.add_argument("--preview-thumb", type=int, default=270)
    parser.add_argument("--faces", nargs="*", default=None)
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8)).save(path)


def resize_image(image: np.ndarray, shape_hw: tuple[int, int], resample: int | None = None) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if image.shape[:2] == (h, w):
        return image.astype(np.float32, copy=True)
    if resample is None:
        resample = Image.Resampling.LANCZOS if h < image.shape[0] or w < image.shape[1] else Image.Resampling.BICUBIC
    data = np.clip(image, 0.0, 1.0)
    if data.ndim == 3 and data.shape[2] == 1:
        pil = Image.fromarray(np.round(data[..., 0] * 255.0).astype(np.uint8), mode="L")
    else:
        pil = Image.fromarray(np.round(data[..., :3] * 255.0).astype(np.uint8), mode="RGB")
    out = np.asarray(pil.resize((w, h), resample), dtype=np.float32) / 255.0
    if out.ndim == 2:
        out = out[..., None]
    return out.astype(np.float32)


def resize_plane(plane: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if plane.shape == (h, w):
        return plane.astype(np.float32, copy=True)
    pil = Image.fromarray(plane.astype(np.float32), mode="F")
    return np.asarray(pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(weights.astype(np.float32), 0.0)
    denom = np.sum(weights, axis=0, keepdims=True)
    return weights / np.maximum(denom, 1e-8)


def load_weights(layout_dir: Path, face: str, scale: float, use_soft: bool) -> np.ndarray:
    path = layout_dir / "labels_npy" / f"{face}_soft_weights.npy"
    if path.exists():
        weights = np.load(path).astype(np.float32)
        if weights.ndim == 2:
            weights = weights[None, ...]
    else:
        labels = np.load(layout_dir / "labels_npy" / f"{face}.npy").astype(np.int16)
        weights = np.stack([(labels == index).astype(np.float32) for index in range(int(labels.max()) + 1)], axis=0)
    if abs(scale - 1.0) > 1e-6:
        h = max(1, int(round(weights.shape[1] * scale)))
        w = max(1, int(round(weights.shape[2] * scale)))
        weights = np.stack([resize_plane(weights[i], (h, w)) for i in range(weights.shape[0])], axis=0)
    if not use_soft:
        labels = np.argmax(weights, axis=0)
        weights = np.stack([(labels == index).astype(np.float32) for index in range(weights.shape[0])], axis=0)
    return normalize_weights(weights)


def label_image(weights: np.ndarray) -> np.ndarray:
    labels = np.argmax(weights, axis=0)
    return LABEL_COLORS[labels % len(LABEL_COLORS)].astype(np.float32) / 255.0


def soft_weight_image(weights: np.ndarray) -> np.ndarray:
    colors = LABEL_COLORS[np.arange(weights.shape[0]) % len(LABEL_COLORS)].astype(np.float32) / 255.0
    return np.einsum("khw,kc->hwc", weights, colors).astype(np.float32)


def load_candidate_map(metadata_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for face_record in data["stats"]:
        shape_hw = face_record["shape_hw"]
        for region in face_record.get("regions", []):
            for candidate in region.get("view_candidates", []):
                item = dict(candidate)
                item["_face"] = face_record["face"]
                item["_shape_hw"] = shape_hw
                item["_region"] = int(region["region"])
                item["_material_id"] = int(region.get("material_id", region["region"]))
                item["_box_yx_size"] = region.get("box_yx_size")
                out[item["stem"]] = item
    return out


def selected_layout(layout_dir: Path) -> list[dict[str, Any]]:
    metadata = json.loads((layout_dir / "metadata_material_placement.json").read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for face_record in metadata["faces"]:
        out.append(
            {
                "face": face_record["face"],
                "materials": [
                    {
                        "material_index": int(item["material_index"]),
                        "material_id": int(item.get("material_id", item["material_index"])),
                        "stem": item["chosen_stem"],
                    }
                    for item in sorted(face_record["materials"], key=lambda item: int(item["material_index"]))
                ],
            }
        )
    return out


def channel_path(root: Path, stem: str, channel: str) -> Path:
    folder = root / stem
    candidates = []
    if channel == "metallic":
        candidates.extend([folder / "metallic.png", folder / "metalness.png"])
    else:
        candidates.append(folder / f"{channel}.png")
    candidates.extend([root / f"{stem}_{channel}.png", root / f"{stem}_{channel}.jpg"])
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing {channel} map for {stem} under {root}")


def tile_period(candidate: dict[str, Any], scale: float, face_shape: tuple[int, int]) -> tuple[int, int]:
    crop = candidate.get("inner_crop_box_y0_y1_x0_x1") or candidate.get("crop_box_y0_y1_x0_x1")
    if crop is not None:
        y0, y1, x0, x1 = [float(v) for v in crop]
        period_h = max(8, int(round((y1 - y0) * scale)))
        period_w = max(8, int(round((x1 - x0) * scale)))
    else:
        side = float(candidate.get("inner_crop_side") or 512)
        period_h = period_w = max(8, int(round(side * scale)))
    period_h = min(max(8, period_h), max(8, face_shape[0]))
    period_w = min(max(8, period_w), max(8, face_shape[1]))
    return period_h, period_w


def periodic_field(tile: np.ndarray, shape_hw: tuple[int, int], period_hw: tuple[int, int]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    ph, pw = int(period_hw[0]), int(period_hw[1])
    tile_scaled = resize_image(tile, (ph, pw), resample=Image.Resampling.LANCZOS)
    yy = np.arange(h, dtype=np.int32) % ph
    xx = np.arange(w, dtype=np.int32) % pw
    return tile_scaled[yy[:, None], xx[None, :]].astype(np.float32)


def crop_from_periodic(source: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
    yy = (np.arange(h, dtype=np.int32) + int(y)) % source.shape[0]
    xx = (np.arange(w, dtype=np.int32) + int(x)) % source.shape[1]
    return source[yy[:, None], xx[None, :]].copy()


def vertical_min_cut(error: np.ndarray) -> np.ndarray:
    h, w = error.shape
    if h <= 0 or w <= 0:
        return np.ones((h, w), dtype=bool)
    cost = error.astype(np.float32).copy()
    back = np.zeros((h, w), dtype=np.int8)
    for y in range(1, h):
        previous = cost[y - 1]
        for x in range(w):
            lo = max(0, x - 1)
            hi = min(w, x + 2)
            local = previous[lo:hi]
            arg = int(np.argmin(local))
            cost[y, x] += float(local[arg])
            back[y, x] = int(lo + arg - x)
    seam = np.zeros(h, dtype=np.int32)
    seam[-1] = int(np.argmin(cost[-1]))
    for y in range(h - 2, -1, -1):
        seam[y] = int(np.clip(seam[y + 1] + int(back[y + 1, seam[y + 1]]), 0, w - 1))
    xx = np.arange(w, dtype=np.int32)[None, :]
    return xx >= seam[:, None]


def horizontal_min_cut(error: np.ndarray) -> np.ndarray:
    return vertical_min_cut(error.T).T


def texture_strength(image: np.ndarray) -> float:
    return texture_metrics(image)["grad_mean"]


def texture_metrics(image: np.ndarray) -> dict[str, float]:
    gray = (0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]).astype(np.float32)
    dx = np.zeros_like(gray)
    dy = np.zeros_like(gray)
    dx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
    dy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
    grad = np.sqrt(dx * dx + dy * dy)
    color_std = float(np.mean(np.std(image.reshape(-1, 3), axis=0)))
    anisotropy = float((np.mean(np.abs(dx)) + 1e-6) / (np.mean(np.abs(dy)) + 1e-6))
    return {
        "grad_mean": float(np.mean(grad)),
        "color_std": color_std,
        "anisotropy_x_over_y": anisotropy,
    }


def is_structured_texture(metrics: dict[str, float], threshold: float) -> bool:
    if metrics["grad_mean"] >= float(threshold):
        return True
    # Low-contrast directional materials such as wood can have weak gradients but
    # clear anisotropic statistics. Treat them as texture fields without naming
    # any particular semantic class.
    if metrics["color_std"] >= 0.032 and (metrics["anisotropy_x_over_y"] >= 1.8 or metrics["anisotropy_x_over_y"] <= 0.55):
        return True
    return False


def lowpass_image(image: np.ndarray, divisor: int) -> np.ndarray:
    h, w = image.shape[:2]
    small_hw = (max(8, h // max(1, divisor)), max(8, w // max(1, divisor)))
    return resize_image(resize_image(image, small_hw, resample=Image.Resampling.BICUBIC), (h, w), resample=Image.Resampling.BICUBIC)


def normal_xy_mean(normal: np.ndarray) -> float:
    vec = normal[..., :3] * 2.0 - 1.0
    return float(np.mean(np.sqrt(vec[..., 0] ** 2 + vec[..., 1] ** 2)))


def luminance_bump_normal(basecolor: np.ndarray, strength: float) -> np.ndarray:
    gray = (0.299 * basecolor[..., 0] + 0.587 * basecolor[..., 1] + 0.114 * basecolor[..., 2]).astype(np.float32)
    # Remove very low-frequency lighting so the normal follows material detail,
    # not broad color drift across a wall or floor.
    low = resize_image(resize_image(gray[..., None], (max(8, gray.shape[0] // 24), max(8, gray.shape[1] // 24))), gray.shape)[..., 0]
    height = gray - low
    dx = np.zeros_like(height)
    dy = np.zeros_like(height)
    dx[:, 1:-1] = 0.5 * (height[:, 2:] - height[:, :-2])
    dy[1:-1, :] = 0.5 * (height[2:, :] - height[:-2, :])
    vec = np.stack([-dx * strength, -dy * strength, np.ones_like(height)], axis=2)
    vec /= np.maximum(np.linalg.norm(vec, axis=2, keepdims=True), 1e-6)
    return np.clip(vec * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def low_texture_scale_field(
    source: np.ndarray,
    shape_hw: tuple[int, int],
    period_hw: tuple[int, int],
    seed: int,
    residual_strength: float,
) -> np.ndarray:
    """Expand a weakly textured material at its measured footprint scale.

    This deliberately does not resize the selected patch to the full face. The
    selected patch is restored to its true atlas footprint, expanded with the
    same stochastic footprint layout used elsewhere, then low-pass blended so
    smooth materials do not show a repeated local crop.
    """
    field = stochastic_field(source, shape_hw, period_hw, seed)
    smooth = lowpass_image(field, divisor=18)
    center = np.mean(resize_image(source, period_hw, resample=Image.Resampling.LANCZOS).reshape(-1, 3), axis=0)
    out = center[None, None, :] + 0.85 * (smooth - center[None, None, :]) + float(residual_strength) * (field - smooth)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def low_contrast_structure_field(
    source: np.ndarray,
    shape_hw: tuple[int, int],
    period_hw: tuple[int, int],
    seed: int,
    detail_gain: float,
) -> np.ndarray:
    field = stochastic_field(source, shape_hw, period_hw, seed)
    smooth = lowpass_image(field, divisor=18)
    out = smooth + float(detail_gain) * (field - smooth)
    # Preserve the source mean so the gain restores structure without drifting
    # the material color.
    src_mean = np.mean(resize_image(source, period_hw, resample=Image.Resampling.LANCZOS).reshape(-1, 3), axis=0)
    out_mean = np.mean(out.reshape(-1, 3), axis=0)
    out = out + (src_mean - out_mean)[None, None, :]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_mincut_plan(
    source: np.ndarray,
    shape_hw: tuple[int, int],
    seed: int,
    block_frac: float,
    overlap_frac: float,
    min_block: int,
    max_block: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    rng = np.random.default_rng(seed)
    source_side = min(source.shape[:2])
    block = int(round(source_side * float(block_frac)))
    block = max(int(min_block), min(int(max_block), block))
    block = max(8, min(block, max(h, 1), max(w, 1)))
    overlap = int(round(block * float(overlap_frac)))
    overlap = max(2, min(block - 1, overlap))
    step = max(1, block - overlap)
    ys = list(range(0, h, step))
    xs = list(range(0, w, step))
    if ys[-1] != max(0, h - block):
        ys.append(max(0, h - block))
    if xs[-1] != max(0, w - block):
        xs.append(max(0, w - block))
    ys = sorted(set(ys))
    xs = sorted(set(xs))
    out = np.zeros((h, w, 3), dtype=np.float32)
    filled = np.zeros((h, w), dtype=bool)
    plan: list[dict[str, Any]] = []
    candidate_count = 8
    for y in ys:
        for x in xs:
            yy = min(max(0, y), max(0, h - 1))
            xx = min(max(0, x), max(0, w - 1))
            bh = min(block, h - yy)
            bw = min(block, w - xx)
            if bh <= 0 or bw <= 0:
                continue
            current_filled = filled[yy : yy + bh, xx : xx + bw]
            best_patch = None
            best_source = (0, 0)
            best_score = None
            for _ in range(candidate_count):
                sy = int(rng.integers(0, max(1, source.shape[0])))
                sx = int(rng.integers(0, max(1, source.shape[1])))
                patch = crop_from_periodic(source, sy, sx, bh, bw)
                if np.any(current_filled):
                    diff = out[yy : yy + bh, xx : xx + bw] - patch
                    err = np.sum(diff * diff, axis=2)
                    score = float(np.mean(err[current_filled]))
                else:
                    score = float(rng.random() * 1e-6)
                if best_score is None or score < best_score:
                    best_score = score
                    best_patch = patch
                    best_source = (sy, sx)
            patch = best_patch if best_patch is not None else crop_from_periodic(source, 0, 0, bh, bw)
            paste_mask = np.ones((bh, bw), dtype=bool)
            current_filled = filled[yy : yy + bh, xx : xx + bw]
            ow = min(overlap, bw)
            if xx > 0 and ow > 0 and np.any(current_filled[:, :ow]):
                err = np.sum((out[yy : yy + bh, xx : xx + ow] - patch[:, :ow]) ** 2, axis=2)
                paste_mask[:, :ow] &= vertical_min_cut(err)
            oh = min(overlap, bh)
            if yy > 0 and oh > 0 and np.any(current_filled[:oh, :]):
                err = np.sum((out[yy : yy + oh, xx : xx + bw] - patch[:oh, :]) ** 2, axis=2)
                paste_mask[:oh, :] &= horizontal_min_cut(err)
            paste_mask |= ~current_filled
            target = out[yy : yy + bh, xx : xx + bw]
            target[paste_mask] = patch[paste_mask]
            out[yy : yy + bh, xx : xx + bw] = target
            filled[yy : yy + bh, xx : xx + bw] |= paste_mask
            plan.append(
                {
                    "target_yxhw": [int(yy), int(xx), int(bh), int(bw)],
                    "source_yx": [int(best_source[0]), int(best_source[1])],
                    "paste_mask": paste_mask,
                }
            )
    return plan, {
        "block_hw": [int(block), int(block)],
        "overlap": int(overlap),
        "step": int(step),
        "source_period_hw": [int(source.shape[0]), int(source.shape[1])],
        "patch_count": int(len(plan)),
    }


def apply_mincut_plan(source: np.ndarray, shape_hw: tuple[int, int], plan: list[dict[str, Any]]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    out = np.zeros((h, w, 3), dtype=np.float32)
    filled = np.zeros((h, w), dtype=bool)
    for step in plan:
        yy, xx, bh, bw = [int(v) for v in step["target_yxhw"]]
        sy, sx = [int(v) for v in step["source_yx"]]
        patch = crop_from_periodic(source, sy, sx, bh, bw)
        paste_mask = np.asarray(step["paste_mask"], dtype=bool)
        paste_mask = paste_mask | ~filled[yy : yy + bh, xx : xx + bw]
        target = out[yy : yy + bh, xx : xx + bw]
        target[paste_mask] = patch[paste_mask]
        out[yy : yy + bh, xx : xx + bw] = target
        filled[yy : yy + bh, xx : xx + bw] |= paste_mask
    missing = ~filled
    if np.any(missing):
        out[missing] = crop_from_periodic(source, 0, 0, h, w)[missing]
    return np.clip(out, 0.0, 1.0)


def scale_quilt_fields(
    sources: dict[str, np.ndarray],
    shape_hw: tuple[int, int],
    period_hw: tuple[int, int],
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scaled: dict[str, np.ndarray] = {
        channel: resize_image(source, period_hw, resample=Image.Resampling.LANCZOS)
        for channel, source in sources.items()
    }
    base = scaled["basecolor"]
    metrics = texture_metrics(base)
    high_texture = is_structured_texture(metrics, float(args.high_texture_sobel_threshold))
    if not high_texture:
        normal_source_xy = normal_xy_mean(scaled["normal"])
        roughness_metrics = texture_metrics(scaled["roughness"])
        low_contrast_structure = bool(
            normal_source_xy >= float(args.low_contrast_structure_normal_threshold)
            or roughness_metrics["grad_mean"] >= 0.0015
        )
        fields: dict[str, np.ndarray] = {}
        for channel, image in scaled.items():
            channel_seed = stable_seed(seed, channel, "low_texture_footprint")
            if channel == "normal":
                # Normal maps are geometry-like signals. Do not low-pass them
                # with the albedo branch; expand them at the same measured
                # footprint scale and preserve CHORD's original normal detail.
                fields[channel] = normalize_normal(stochastic_field(image, shape_hw, period_hw, channel_seed))
            elif low_contrast_structure:
                fields[channel] = low_contrast_structure_field(
                    image,
                    shape_hw,
                    period_hw,
                    channel_seed,
                    args.low_contrast_structure_detail_gain,
                )
            else:
                fields[channel] = low_texture_scale_field(
                    image,
                    shape_hw,
                    period_hw,
                    channel_seed,
                    args.low_texture_residual_strength,
                )
        return fields, {
            "strategy": (
                "scaleaware_stochastic_low_contrast_structure_footprint"
                if low_contrast_structure
                else "scaleaware_stochastic_low_texture_footprint"
            ),
            "source_period_hw": [int(period_hw[0]), int(period_hw[1])],
            "texture_metrics": metrics,
            "roughness_metrics": roughness_metrics,
            "low_contrast_structure": bool(low_contrast_structure),
            "low_contrast_structure_normal_threshold": float(args.low_contrast_structure_normal_threshold),
            "low_contrast_structure_detail_gain": float(args.low_contrast_structure_detail_gain),
            "low_texture_residual_strength": float(args.low_texture_residual_strength),
            "normal_source_xy_mean": float(normal_source_xy),
            "normal_strategy": "chord_normal_stochastic_footprint",
        }
    plan, info = build_mincut_plan(
        base,
        shape_hw,
        seed,
        args.quilt_block_frac,
        args.quilt_overlap_frac,
        args.min_quilt_block,
        args.max_quilt_block,
    )
    fields = {channel: apply_mincut_plan(image, shape_hw, plan) for channel, image in scaled.items()}
    normal_source_xy = normal_xy_mean(scaled["normal"])
    if normal_source_xy < 0.025:
        fields["normal"] = luminance_bump_normal(fields["basecolor"], strength=9.0)
        normal_strategy = "luminance_bump_fallback"
    else:
        normal_strategy = "chord_normal"
    info = {
        **info,
        "strategy": "scaleaware_mincut_quilt_high_texture",
        "texture_metrics": metrics,
        "source_period_hw": [int(period_hw[0]), int(period_hw[1])],
        "normal_source_xy_mean": float(normal_source_xy),
        "normal_strategy": normal_strategy,
    }
    return fields, info


def make_edge_seamless(tile: np.ndarray, seam_px: int) -> np.ndarray:
    h, w = tile.shape[:2]
    seam_px = int(min(max(2, seam_px), h // 3, w // 3))
    out = tile.astype(np.float32, copy=True)
    original = out.copy()
    for x in range(seam_px):
        alpha = (x + 1.0) / (seam_px + 1.0)
        out[:, x] = alpha * original[:, x] + (1.0 - alpha) * original[:, w - seam_px + x]
        out[:, w - seam_px + x] = alpha * original[:, w - seam_px + x] + (1.0 - alpha) * original[:, x]
    original = out.copy()
    for y in range(seam_px):
        alpha = (y + 1.0) / (seam_px + 1.0)
        out[y, :] = alpha * original[y, :] + (1.0 - alpha) * original[h - seam_px + y, :]
        out[h - seam_px + y] = alpha * original[h - seam_px + y] + (1.0 - alpha) * original[y]
    return np.clip(out, 0.0, 1.0)


def stable_seed(*parts: Any) -> int:
    text = "::".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def raised_cosine_mask(shape_hw: tuple[int, int], feather_hw: tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    fy, fx = feather_hw
    yy = np.ones(h, dtype=np.float32)
    xx = np.ones(w, dtype=np.float32)
    if fy > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fy, dtype=np.float32))
        yy[:fy] = np.minimum(yy[:fy], ramp)
        yy[-fy:] = np.minimum(yy[-fy:], ramp[::-1])
    if fx > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fx, dtype=np.float32))
        xx[:fx] = np.minimum(xx[:fx], ramp)
        xx[-fx:] = np.minimum(xx[-fx:], ramp[::-1])
    return np.maximum(yy[:, None] * xx[None, :], 1e-4).astype(np.float32)


def stochastic_field(
    tile: np.ndarray,
    shape_hw: tuple[int, int],
    period_hw: tuple[int, int],
    seed: int,
) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    ph, pw = int(period_hw[0]), int(period_hw[1])
    tile_scaled = resize_image(tile, (ph, pw), resample=Image.Resampling.LANCZOS)
    tile_scaled = make_edge_seamless(tile_scaled, max(3, min(ph, pw) // 10))
    overlap_h = max(4, min(ph // 3, ph - 1))
    overlap_w = max(4, min(pw // 3, pw - 1))
    step_h = max(1, ph - overlap_h)
    step_w = max(1, pw - overlap_w)
    starts_y = list(range(0, max(1, h - ph + 1), step_h))
    starts_x = list(range(0, max(1, w - pw + 1), step_w))
    if starts_y[-1] != h - ph:
        starts_y.append(max(0, h - ph))
    if starts_x[-1] != w - pw:
        starts_x.append(max(0, w - pw))
    extended = np.tile(tile_scaled, (3, 3, 1))
    mask = raised_cosine_mask((ph, pw), (overlap_h, overlap_w))[..., None]
    accum = np.zeros((h, w, 3), dtype=np.float32)
    weight = np.zeros((h, w, 1), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for y in starts_y:
        for x in starts_x:
            sy = int(rng.integers(0, ph))
            sx = int(rng.integers(0, pw))
            patch = extended[sy : sy + ph, sx : sx + pw]
            y1 = min(h, y + ph)
            x1 = min(w, x + pw)
            hh = y1 - y
            ww = x1 - x
            accum[y:y1, x:x1] += patch[:hh, :ww] * mask[:hh, :ww]
            weight[y:y1, x:x1] += mask[:hh, :ww]
    return np.clip(accum / np.maximum(weight, 1e-6), 0.0, 1.0).astype(np.float32)


def normalize_normal(image: np.ndarray) -> np.ndarray:
    vec = image[..., :3] * 2.0 - 1.0
    norm = np.linalg.norm(vec, axis=2, keepdims=True)
    vec = vec / np.maximum(norm, 1e-6)
    return np.clip(vec * 0.5 + 0.5, 0.0, 1.0)


def thumbnail(path: Path, width: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    height = max(1, int(round(image.height * width / max(1, image.width))))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def save_overview(out_dir: Path, records: list[dict[str, Any]], thumb_w: int) -> None:
    font = ImageFont.load_default()
    columns = [
        ("labels", "labels"),
        ("soft weights", "soft_weights"),
        ("basecolor", "pbr_textures/basecolor"),
        ("normal", "pbr_textures/normal"),
        ("roughness", "pbr_textures/roughness"),
        ("metallic", "pbr_textures/metallic"),
    ]
    gap = 14
    row_gap = 48
    rows: list[Image.Image] = []
    for record in records:
        face = record["face"]
        thumbs = []
        max_h = 80
        for _, folder in columns:
            path = out_dir / folder / f"{face}.png"
            image = thumbnail(path, thumb_w) if path.exists() else Image.new("RGB", (thumb_w, 80), (25, 25, 25))
            thumbs.append(image)
            max_h = max(max_h, image.height)
        row = Image.new("RGB", (len(columns) * thumb_w + (len(columns) - 1) * gap, max_h + row_gap), (246, 246, 246))
        draw = ImageDraw.Draw(row)
        draw.text((0, 5), f"{face} ({record['material_count']} materials)", fill=(20, 20, 20), font=font)
        for i, ((title, _), image) in enumerate(zip(columns, thumbs)):
            x = i * (thumb_w + gap)
            draw.text((x, 25), title, fill=(20, 20, 20), font=font)
            row.paste(image, (x, row_gap))
        rows.append(row)
    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (246, 246, 246))
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height
    (out_dir / "previews").mkdir(parents=True, exist_ok=True)
    canvas.save(out_dir / "previews" / "tileable_pbr_atlas_overview.jpg", quality=94)


def save_material_sheet(out_dir: Path, records: list[dict[str, Any]], thumb_w: int) -> None:
    font = ImageFont.load_default()
    cols = ["tileable RGB input", "basecolor", "normal", "roughness", "metallic"]
    gap = 14
    label_w = 210
    row_h = thumb_w + 64
    materials = [(record, material) for record in records for material in record["materials"]]
    canvas = Image.new("RGB", (label_w + len(cols) * (thumb_w + gap) + gap, 44 + row_h * len(materials)), (246, 246, 246))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), "Tileable CHORD material maps used for atlas composition", fill=(20, 20, 20), font=font)
    for row_i, (record, material) in enumerate(materials):
        y = 44 + row_i * row_h
        draw.multiline_text(
            (10, y + 8),
            f"{record['face']} m{material['material_index']}\n{material['stem']}\nperiod {material['tile_period_hw'][0]}x{material['tile_period_hw'][1]}",
            fill=(20, 20, 20),
            font=font,
            spacing=3,
        )
        paths = [
            Path(material["tileable_input"]),
            Path(material["source_maps"]["basecolor"]),
            Path(material["source_maps"]["normal"]),
            Path(material["source_maps"]["roughness"]),
            Path(material["source_maps"]["metallic"]),
        ]
        for col, path in enumerate(paths):
            x = label_w + col * (thumb_w + gap)
            draw.text((x, y + 5), cols[col], fill=(20, 20, 20), font=font)
            image = thumbnail(path, thumb_w)
            canvas.paste(image, (x, y + 25))
    (out_dir / "previews").mkdir(parents=True, exist_ok=True)
    canvas.save(out_dir / "previews" / "tileable_chord_materials_sheet.jpg", quality=94)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    layout_dir = args.layout_dir or (args.current_run_dir / "material_placement_v11_legacyraw_originalweights")
    input_metadata = args.candidate_metadata or (args.current_run_dir / "metadata_view_contributor_chord_inputs.json")
    if not input_metadata.exists():
        fallback_metadata = (
            args.current_run_dir
            / "view_contributor_chord_v3n_multi_exemplar_materials"
            / "metadata_view_contributor_chord_inputs.json"
        )
        if fallback_metadata.exists():
            input_metadata = fallback_metadata
    candidates = load_candidate_map(input_metadata)
    face_records = selected_layout(layout_dir)
    if args.faces:
        keep = set(args.faces)
        face_records = [record for record in face_records if record["face"] in keep]
    records: list[dict[str, Any]] = []
    for face_record in face_records:
        face = face_record["face"]
        weights = load_weights(layout_dir, face, args.atlas_resolution_scale, args.use_soft_weights)
        material_count, h, w = weights.shape
        if len(face_record["materials"]) != material_count:
            raise RuntimeError(f"{face}: {len(face_record['materials'])} selected materials but {material_count} labels")
        save_rgb(args.out_dir / "labels" / f"{face}.png", label_image(weights))
        save_rgb(args.out_dir / "soft_weights" / f"{face}.png", soft_weight_image(weights))
        (args.out_dir / "labels_npy").mkdir(parents=True, exist_ok=True)
        np.save(args.out_dir / "labels_npy" / f"{face}_soft_weights.npy", weights.astype(np.float32))
        materials: list[dict[str, Any]] = []
        fields_by_channel: dict[str, list[np.ndarray]] = {channel: [] for channel in PBR_CHANNELS}
        for material in face_record["materials"]:
            stem = material["stem"]
            candidate = candidates[stem]
            period = tile_period(candidate, args.atlas_resolution_scale, (h, w))
            source_maps: dict[str, str] = {}
            sources: dict[str, np.ndarray] = {}
            for channel in PBR_CHANNELS:
                source_path = channel_path(args.chord_output_dir, stem, channel)
                sources[channel] = load_rgb(source_path)
                source_maps[channel] = str(source_path)
            field_info: dict[str, Any] = {}
            if args.field_mode == "scale_quilt":
                fields, field_info = scale_quilt_fields(
                    sources,
                    (h, w),
                    period,
                    stable_seed(face, stem, "scale_quilt", period),
                    args,
                )
                for channel, field in fields.items():
                    if channel == "normal":
                        field = normalize_normal(field)
                    fields_by_channel[channel].append(field)
                    save_rgb(
                        args.out_dir / "material_fields" / channel / face / f"material_{material['material_index']:02d}_{stem}.png",
                        field,
                    )
            else:
                for channel, source in sources.items():
                    if args.field_mode == "stochastic":
                        field = stochastic_field(source, (h, w), period, stable_seed(face, stem, channel, period))
                    else:
                        field = periodic_field(source, (h, w), period)
                    if channel == "normal":
                        field = normalize_normal(field)
                    fields_by_channel[channel].append(field)
                    save_rgb(
                        args.out_dir / "material_fields" / channel / face / f"material_{material['material_index']:02d}_{stem}.png",
                        field,
                    )
                field_info = {
                    "strategy": f"{args.field_mode}_field",
                    "source_period_hw": [int(period[0]), int(period[1])],
                }
            materials.append(
                {
                    **material,
                    "tileable_input": str(args.tileable_input_dir / f"{stem}.png"),
                    "tile_period_hw": [int(period[0]), int(period[1])],
                    "source_maps": source_maps,
                    "field_info": field_info,
                    "soft_weight_fraction": float(np.mean(weights[material["material_index"]])),
                }
            )
        for channel in PBR_CHANNELS:
            atlas = np.zeros((h, w, 3), dtype=np.float32)
            for idx, field in enumerate(fields_by_channel[channel]):
                atlas += weights[idx, ..., None] * field
            if channel == "normal":
                atlas = normalize_normal(atlas)
            save_rgb(args.out_dir / "pbr_textures" / channel / f"{face}.png", atlas)
        records.append({"face": face, "shape_hw": [int(h), int(w)], "material_count": int(material_count), "materials": materials})
        print(f"[tileable-pbr-atlas] {face}: {material_count} materials -> {w}x{h}", flush=True)
    save_overview(args.out_dir, records, args.preview_thumb)
    save_material_sheet(args.out_dir, records, args.preview_thumb)
    metadata = {
        "method": "tileable_chord_pbr_atlas_v1",
        "summary": (
            "Selected patches are first converted to tileable RGB texture inputs, "
            "then CHORD estimates PBR maps. The resulting material maps are tiled "
            "over each face using the true selected-crop footprint as the repeat "
            "period and the frozen material-placement weights as territories."
        ),
        "current_run_dir": str(args.current_run_dir),
        "layout_dir": str(layout_dir),
        "candidate_metadata": str(input_metadata),
        "tileable_input_dir": str(args.tileable_input_dir),
        "chord_output_dir": str(args.chord_output_dir),
        "atlas_resolution_scale": float(args.atlas_resolution_scale),
        "use_soft_weights": bool(args.use_soft_weights),
        "field_mode": str(args.field_mode),
        "quilt_block_frac": float(args.quilt_block_frac),
        "quilt_overlap_frac": float(args.quilt_overlap_frac),
        "min_quilt_block": int(args.min_quilt_block),
        "max_quilt_block": int(args.max_quilt_block),
        "high_texture_sobel_threshold": float(args.high_texture_sobel_threshold),
        "faces": records,
    }
    (args.out_dir / "metadata_tileable_pbr_atlas.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
