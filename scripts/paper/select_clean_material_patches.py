#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a material layout copy whose chosen CHORD patch stems are "
            "re-selected with a material-purity penalty. Labels and soft weights "
            "are copied unchanged; only metadata_material_placement.json changes."
        )
    )
    parser.add_argument("--layout-dir", type=Path, required=True)
    parser.add_argument("--candidate-metadata", type=Path, required=True)
    parser.add_argument(
        "--material-metadata",
        type=Path,
        default=None,
        help=(
            "Optional metadata_view_contributor_chord_materials.json. When present, "
            "candidate scores/retention from the original CHORD compose stage are "
            "included in the exemplar selection."
        ),
    )
    parser.add_argument("--chord-input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rank-by-material", action="store_true",
                        help="Rank eligible regions together using the stage-one appearance cost")
    parser.add_argument("--purity-weight", type=float, default=18.0)
    parser.add_argument("--min-switch-margin", type=float, default=0.15)
    parser.add_argument(
        "--switch-contamination-threshold",
        type=float,
        default=0.06,
        help="Only replace the original patch when its contamination score is at least this high.",
    )
    parser.add_argument(
        "--min-contamination-drop",
        type=float,
        default=0.035,
        help="Only replace when the new patch reduces contamination by at least this amount.",
    )
    parser.add_argument("--min-crop-side", type=float, default=128.0)
    parser.add_argument("--small-crop-penalty", type=float, default=0.35)
    parser.add_argument("--preview-thumb", type=int, default=160)
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def gray(image: np.ndarray) -> np.ndarray:
    return (0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]).astype(np.float32)


def resize_gray(plane: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if plane.shape == (h, w):
        return plane.astype(np.float32, copy=True)
    pil = Image.fromarray(np.clip(plane * 255.0, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(pil.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0


def robust_contamination_metrics(image: np.ndarray) -> dict[str, float]:
    lum = gray(image)
    median = float(np.median(lum))
    mad = float(np.median(np.abs(lum - median)) + 1e-6)
    robust_sigma = 1.4826 * mad
    dark = lum < median - max(4.0 * robust_sigma, 0.045)
    bright = lum > median + max(4.0 * robust_sigma, 0.06)

    small = resize_gray(lum, (32, 32))
    low = resize_gray(small, lum.shape)
    low_dev = np.abs(low - median)
    lowfreq_outlier = low_dev > max(3.5 * robust_sigma, 0.055)

    dx = np.zeros_like(lum)
    dy = np.zeros_like(lum)
    dx[:, 1:-1] = 0.5 * (lum[:, 2:] - lum[:, :-2])
    dy[1:-1, :] = 0.5 * (lum[2:, :] - lum[:-2, :])
    grad = np.sqrt(dx * dx + dy * dy)

    edge_band = np.concatenate(
        [
            lum[:12, :].reshape(-1),
            lum[-12:, :].reshape(-1),
            lum[:, :12].reshape(-1),
            lum[:, -12:].reshape(-1),
        ]
    )
    border_outlier = np.concatenate(
        [
            dark[:12, :].reshape(-1),
            dark[-12:, :].reshape(-1),
            dark[:, :12].reshape(-1),
            dark[:, -12:].reshape(-1),
            bright[:12, :].reshape(-1),
            bright[-12:, :].reshape(-1),
            bright[:, :12].reshape(-1),
            bright[:, -12:].reshape(-1),
        ]
    )

    color_std = float(np.mean(np.std(image.reshape(-1, 3), axis=0)))
    edge_dev = float(abs(float(edge_band.mean()) - float(lum.mean())))
    dark_frac = float(np.mean(dark))
    bright_frac = float(np.mean(bright))
    lowfreq_outlier_frac = float(np.mean(lowfreq_outlier))
    border_outlier_frac = float(np.mean(border_outlier))
    high_grad_frac = float(np.mean(grad > np.percentile(grad, 99.0)))

    contamination = (
        2.9 * dark_frac
        + 1.4 * bright_frac
        + 1.8 * lowfreq_outlier_frac
        + 1.2 * border_outlier_frac
        + 0.8 * edge_dev
        + 0.25 * color_std
        + 0.25 * high_grad_frac
    )
    return {
        "contamination": float(contamination),
        "dark_frac": dark_frac,
        "bright_frac": bright_frac,
        "lowfreq_outlier_frac": lowfreq_outlier_frac,
        "border_outlier_frac": border_outlier_frac,
        "edge_dev": edge_dev,
        "color_std": color_std,
        "high_grad_frac": high_grad_frac,
        "median_luma": median,
        "robust_sigma": float(robust_sigma),
    }


def load_material_score_index(metadata_path: Path | None) -> dict[tuple[str, int, str], dict[str, Any]]:
    if metadata_path is None or not metadata_path.exists():
        return {}
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, int, str], dict[str, Any]] = {}
    for face_record in data.get("stats", []):
        face = face_record["face"]
        for region in face_record.get("regions", []):
            region_id = int(region["region"])
            for rank, candidate in enumerate(region.get("candidate_scores", [])):
                item = dict(candidate)
                item["_rank"] = rank
                item["_chosen_region_score"] = float(region.get("chosen_score", item.get("score", 0.0)))
                out[(face, region_id, item["stem"])] = item
    return out


def load_candidate_index(
    metadata_path: Path,
    material_scores: dict[tuple[str, int, str], dict[str, Any]],
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], dict[tuple[str, int], list[int]]]:
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    index: dict[tuple[str, int], list[dict[str, Any]]] = {}
    regions_by_material: dict[tuple[str, int], list[int]] = {}
    for face_record in data["stats"]:
        face = face_record["face"]
        for region in face_record.get("regions", []):
            region_id = int(region["region"])
            material_id = int(region.get("material_id", region_id))
            regions_by_material.setdefault((face, material_id), []).append(region_id)
            candidates = []
            for candidate in region.get("view_candidates", []):
                item = dict(candidate)
                score_record = material_scores.get((face, region_id, item["stem"]), {})
                if score_record:
                    item["_compose_score"] = float(score_record.get("score", 0.0))
                    item["_compose_rank"] = int(score_record.get("_rank", 999))
                    item["_gradient_retention"] = score_record.get("gradient_retention")
                    item["_laplacian_retention"] = score_record.get("laplacian_retention")
                item["_face"] = face
                item["_region"] = region_id
                item["_material_id"] = material_id
                item["_material_box_purity"] = float(region.get("material_box_purity", 1.0))
                item["_cluster_score"] = float(region.get("cluster_score", 0.0))
                candidates.append(item)
            index[(face, region_id)] = candidates
    regions_by_material = {key: sorted(set(values)) for key, values in regions_by_material.items()}
    return index, regions_by_material


def candidate_regions(material: dict[str, Any]) -> list[int]:
    regions = []
    for item in material.get("candidate_regions", []):
        if "region" in item:
            regions.append(int(item["region"]))
    if "selected_region" in material:
        regions.append(int(material["selected_region"]))
    return sorted(set(regions))


def candidate_score(
    candidate: dict[str, Any],
    image: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics = robust_contamination_metrics(image)
    base = float(candidate.get("_compose_score", candidate.get("selection_score", 0.0)))
    rank_penalty = 0.035 * float(candidate.get("_compose_rank", 0))
    crop_side = float(candidate.get("inner_crop_side") or candidate.get("crop_side") or image.shape[0])
    small_penalty = max(0.0, (float(args.min_crop_side) - crop_side) / max(1.0, float(args.min_crop_side)))
    small_penalty *= float(args.small_crop_penalty)
    valid_bonus = -0.25 * float(candidate.get("inner_crop_valid_frac", 1.0))
    safe_bonus = -0.20 * float(candidate.get("inner_crop_safe_frac", 1.0))
    weight_bonus = -0.18 * float(candidate.get("weight_frac", 0.0))
    purity_penalty = 0.55 * max(0.0, 0.82 - float(candidate.get("_material_box_purity", 1.0)))
    retentions = []
    for key in ("_gradient_retention", "_laplacian_retention"):
        value = candidate.get(key)
        if value is not None and np.isfinite(float(value)):
            retentions.append(float(value))
    retention = float(np.mean(retentions)) if retentions else 1.0
    retention_penalty = 0.25 * max(0.0, 0.55 - retention) / 0.55
    oversharp_penalty = 0.10 * max(0.0, retention - 3.5)
    final = (
        0.35 * base
        + rank_penalty
        + float(args.purity_weight) * metrics["contamination"]
        + small_penalty
        + purity_penalty
        + retention_penalty
        + oversharp_penalty
        + valid_bonus
        + safe_bonus
        + weight_bonus
    )
    return {
        "stem": candidate["stem"],
        "region": int(candidate["_region"]),
        "base_selection_score": base,
        "compose_rank": int(candidate.get("_compose_rank", -1)),
        "final_score": float(final),
        "crop_side": crop_side,
        "small_crop_penalty": float(small_penalty),
        "rank_penalty": float(rank_penalty),
        "purity_penalty": float(purity_penalty),
        "retention": float(retention),
        "retention_penalty": float(retention_penalty),
        "oversharp_penalty": float(oversharp_penalty),
        "valid_bonus": float(valid_bonus),
        "safe_bonus": float(safe_bonus),
        "weight_bonus": float(weight_bonus),
        "purity_metrics": metrics,
    }


def copy_layout(layout_dir: Path, out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(layout_dir, out_dir)


def thumb(path: Path, width: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    height = max(1, int(round(image.height * width / max(1, image.width))))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def save_preview(out_dir: Path, changes: list[dict[str, Any]], chord_input_dir: Path, width: int) -> None:
    font = ImageFont.load_default()
    rows = [item for item in changes if item["old_stem"] != item["new_stem"]]
    if not rows:
        rows = changes
    rows = rows[:40]
    gap = 14
    label_w = 310
    row_h = width + 80
    canvas = Image.new("RGB", (label_w + 2 * (width + gap) + gap, 40 + row_h * len(rows)), (246, 246, 246))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), "Clean material patch selection changes", fill=(20, 20, 20), font=font)
    for row_i, row in enumerate(rows):
        y = 40 + row_i * row_h
        old_score = row["old_score"]["final_score"]
        new_score = row["new_score"]["final_score"]
        label = (
            f"{row['face']} m{row['material_index']}\n"
            f"{row['old_stem']} -> {row['new_stem']}\n"
            f"score {old_score:.3f} -> {new_score:.3f}"
        )
        draw.multiline_text((10, y + 8), label, fill=(20, 20, 20), font=font, spacing=3)
        for col, stem in enumerate([row["old_stem"], row["new_stem"]]):
            x = label_w + col * (width + gap)
            title = "old" if col == 0 else "new"
            draw.text((x, y + 6), f"{title}: {stem}", fill=(20, 20, 20), font=font)
            path = chord_input_dir / f"{stem}.png"
            if path.exists():
                canvas.paste(thumb(path, width), (x, y + 28))
    (out_dir / "previews").mkdir(parents=True, exist_ok=True)
    canvas.save(out_dir / "previews" / "clean_patch_selection_changes.jpg", quality=94)


def main() -> int:
    args = parse_args()
    copy_layout(args.layout_dir, args.out_dir)
    metadata_path = args.out_dir / "metadata_material_placement.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    material_scores = load_material_score_index(args.material_metadata)
    candidate_index, regions_by_material = load_candidate_index(args.candidate_metadata, material_scores)
    changes: list[dict[str, Any]] = []

    for face_record in metadata["faces"]:
        face = face_record["face"]
        for material in face_record.get("materials", []):
            material_index = int(material["material_index"])
            material_id = int(material.get("material_id", material_index))
            old_stem = material["chosen_stem"]
            region_ids = set(candidate_regions(material))
            region_ids.update(regions_by_material.get((face, material_id), []))
            if not region_ids:
                region_ids = {int(material.get("selected_region", material_index))}
            candidates: list[dict[str, Any]] = []
            for region_id in sorted(region_ids):
                candidates.extend(candidate_index.get((face, region_id), []))
            if args.rank_by_material:
                if not candidates or any("_compose_score" not in item for item in candidates):
                    raise ValueError(f"{face} material {material_id}: incomplete stage-one evidence")
                candidates.sort(key=lambda item: item["_compose_score"])
                for rank, item in enumerate(candidates):
                    item["_compose_rank"] = rank
                if old_stem != candidates[0]["stem"]:
                    raise ValueError(f"{face} material {material_id}: stage-one winner differs from the layout")
            if not candidates:
                candidates = [{"stem": old_stem, "_region": int(material.get("selected_region", material_index))}]

            scored: list[dict[str, Any]] = []
            by_stem: dict[str, dict[str, Any]] = {}
            for candidate in candidates:
                stem = candidate["stem"]
                if stem in by_stem:
                    continue
                path = args.chord_input_dir / f"{stem}.png"
                if not path.exists():
                    continue
                score = candidate_score(candidate, load_rgb(path), args)
                scored.append(score)
                by_stem[stem] = score
            if old_stem not in by_stem and (args.chord_input_dir / f"{old_stem}.png").exists():
                fallback = {"stem": old_stem, "_region": int(material.get("selected_region", material_index)), "selection_score": material.get("selection_score", 0.0)}
                by_stem[old_stem] = candidate_score(fallback, load_rgb(args.chord_input_dir / f"{old_stem}.png"), args)
                scored.append(by_stem[old_stem])
            if not scored:
                continue
            scored.sort(key=lambda item: item["final_score"])
            old_score = by_stem.get(old_stem, scored[0])
            new_score = scored[0]
            if old_stem != new_score["stem"]:
                old_contam = float(old_score["purity_metrics"]["contamination"])
                new_contam = float(new_score["purity_metrics"]["contamination"])
                enough_score_gain = old_score["final_score"] - new_score["final_score"] >= float(args.min_switch_margin)
                enough_old_contam = old_contam >= float(args.switch_contamination_threshold)
                enough_contam_drop = old_contam - new_contam >= float(args.min_contamination_drop)
                if not (enough_score_gain and enough_old_contam and enough_contam_drop):
                    new_score = old_score
            if old_stem != new_score["stem"] and old_score["final_score"] - new_score["final_score"] < float(args.min_switch_margin):
                new_score = old_score
            material["chosen_stem"] = new_score["stem"]
            material["clean_selection"] = {
                "old_stem": old_stem,
                "new_stem": new_score["stem"],
                "old_score": old_score,
                "new_score": new_score,
                "top_candidates": scored[:8],
                "purity_weight": float(args.purity_weight),
                "min_switch_margin": float(args.min_switch_margin),
                "switch_contamination_threshold": float(args.switch_contamination_threshold),
                "min_contamination_drop": float(args.min_contamination_drop),
            }
            changes.append(
                {
                    "face": face,
                    "material_index": material_index,
                    "old_stem": old_stem,
                    "new_stem": new_score["stem"],
                    "old_score": old_score,
                    "new_score": new_score,
                    "top_candidates": scored[:8],
                }
            )

    metadata["clean_patch_selection"] = {
        "method": "purity_penalized_chosen_stem_reselection_v1",
        "material_merge_mode": "same_face_same_material_id_regions",
        "layout_dir": str(args.layout_dir),
        "candidate_metadata": str(args.candidate_metadata),
        "material_metadata": str(args.material_metadata) if args.material_metadata else None,
        "chord_input_dir": str(args.chord_input_dir),
        "purity_weight": float(args.purity_weight),
        "min_switch_margin": float(args.min_switch_margin),
        "changes": changes,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "metadata_clean_patch_selection.json").write_text(
        json.dumps(metadata["clean_patch_selection"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_preview(args.out_dir, changes, args.chord_input_dir, args.preview_thumb)
    changed = sum(1 for item in changes if item["old_stem"] != item["new_stem"])
    print(f"[clean-select] materials={len(changes)} changed={changed} -> {args.out_dir}", flush=True)
    for item in changes:
        if item["old_stem"] != item["new_stem"]:
            print(
                f"[clean-select] {item['face']} m{item['material_index']}: "
                f"{item['old_stem']} -> {item['new_stem']} "
                f"({item['old_score']['final_score']:.3f} -> {item['new_score']['final_score']:.3f})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
