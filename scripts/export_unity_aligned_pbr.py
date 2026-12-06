#!/usr/bin/env python3
"""Export a V3B room mesh and aligned PBR maps for Unity."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


CHANNELS = ("basecolor", "normal", "roughness", "metallic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-unity-dir", type=Path, required=True)
    parser.add_argument("--pbr-run-dir", type=Path, required=True)
    parser.add_argument("--editor-script", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def face_key(face: str) -> tuple[int, int, str]:
    if face == "floor":
        return (0, 0, face)
    if face == "ceiling":
        return (1, 0, face)
    match = re.fullmatch(r"wall_(\d+)", face)
    return (2, int(match.group(1)), face) if match else (3, 0, face)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_geometry(source: Path, destination: Path) -> None:
    for name in ("room.obj", "room.mtl", "structure_package_preview.png"):
        path = source / name
        if path.exists():
            shutil.copy2(path, destination / name)
    require(destination / "room.obj")
    require(destination / "room.mtl")


def write_unity_metallic_smoothness(run_dir: Path, out_dir: Path, faces: list[str]) -> None:
    destination = out_dir / "pbr_textures" / "unity_metallic_smoothness"
    destination.mkdir(parents=True)
    for face in faces:
        metal = np.asarray(
            Image.open(run_dir / "pbr_textures" / "metallic" / f"{face}.png").convert("L"),
            dtype=np.uint8,
        )
        rough = np.asarray(
            Image.open(run_dir / "pbr_textures" / "roughness" / f"{face}.png").convert("L"),
            dtype=np.uint8,
        )
        if metal.shape != rough.shape:
            raise ValueError(f"PBR shape mismatch for {face}: {metal.shape} vs {rough.shape}")
        packed = np.empty((*metal.shape, 4), dtype=np.uint8)
        packed[..., :3] = metal[..., None]
        packed[..., 3] = 255 - rough
        Image.fromarray(packed, mode="RGBA").save(destination / f"{face}.png")


def main() -> int:
    args = parse_args()
    require(args.geometry_unity_dir)
    metadata_path = args.pbr_run_dir / "metadata_tileable_pbr_atlas.json"
    require(metadata_path)
    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    require(args.editor_script)
    if args.out_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.out_dir}")
    args.out_dir.mkdir(parents=True)
    copy_geometry(args.geometry_unity_dir, args.out_dir)

    base_root = args.pbr_run_dir / "pbr_textures" / "basecolor"
    require(base_root)
    faces = sorted((path.stem for path in base_root.glob("*.png")), key=face_key)
    if not faces:
        raise RuntimeError(f"no PBR faces under {base_root}")
    sizes: dict[str, list[int]] = {}
    hashes: dict[str, dict[str, str]] = {}
    for channel in CHANNELS:
        source = args.pbr_run_dir / "pbr_textures" / channel
        require(source)
        destination = args.out_dir / "pbr_textures" / channel
        shutil.copytree(source, destination)
    texture_dir = args.out_dir / "textures"
    texture_dir.mkdir()
    for face in faces:
        hashes[face] = {}
        expected_size = None
        for channel in CHANNELS:
            path = args.pbr_run_dir / "pbr_textures" / channel / f"{face}.png"
            require(path)
            with Image.open(path) as image:
                size = [int(image.width), int(image.height)]
            expected_size = size if expected_size is None else expected_size
            if size != expected_size:
                raise ValueError(f"channel size mismatch for {face}: {channel}={size}, expected={expected_size}")
            hashes[face][channel] = sha256(path)
        sizes[face] = expected_size
        shutil.copy2(
            args.pbr_run_dir / "pbr_textures" / "basecolor" / f"{face}.png",
            texture_dir / f"{face}.png",
        )
    write_unity_metallic_smoothness(args.pbr_run_dir, args.out_dir, faces)

    editor_destination = args.out_dir / "UnityImportSettings" / "Editor" / args.editor_script.name
    editor_destination.parent.mkdir(parents=True)
    shutil.copy2(args.editor_script, editor_destination)
    manifest = {
        "method": "v3b_paper_footprint_quilting",
        "field_mode": source_metadata["field_mode"],
        "tileable_preprocessing_used": True,
        "faces": faces,
        "texture_sizes_wh": sizes,
        "texture_sha256": hashes,
        "pbr_enabled_unity_package": True,
    }
    (args.out_dir / "unity_export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
