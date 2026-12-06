from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_paper_runner_invokes_material_stages_in_order() -> None:
    runner = (ROOT / "run_from_images.sh").read_text(encoding="utf-8")
    stages = (
        "RUN_UNTIL=material_layout",
        "scripts/paper/select_clean_material_patches.py",
        "scripts/paper/prepare_patch_preserving_tileable_inputs.py",
        "scripts/run_chord_local_inference.py",
        "scripts/paper/compose_tileable_pbr_atlas.py",
        "scripts/export_unity_from_source_package.py",
        "scripts/export_unity_aligned_pbr.py",
        "scripts/build_unitypackage.py",
    )
    offsets = [runner.index(stage) for stage in stages]
    assert offsets == sorted(offsets)
    assert "--field-mode scale_quilt" in runner


def test_runtime_python_syntax_and_called_script_closure() -> None:
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    runner = (ROOT / "run_from_images.sh").read_text(encoding="utf-8")
    called = set(re.findall(r'\$PROJECT_DIR/(scripts/[A-Za-z0-9_./-]+\.(?:py|sh))', runner))
    assert called
    assert all((ROOT / name).is_file() for name in called), sorted(
        name for name in called if not (ROOT / name).is_file()
    )
    internal = ROOT / "restart_fullface_native_pipeline/scripts/run_new_dataset_full_pipeline_2080.sh"
    subprocess.run(["bash", "-n", str(internal)], check=True)
    internal_text = internal.read_text(encoding="utf-8")
    internal_called = set(
        re.findall(r'(?<![A-Za-z0-9_./-])(scripts/[A-Za-z0-9_./-]+\.py)', internal_text)
    )
    assert internal_called
    assert all((ROOT / name).is_file() for name in internal_called), sorted(
        name for name in internal_called if not (ROOT / name).is_file()
    )


def test_no_room_specific_route_or_private_machine_data() -> None:
    machine_patterns = (
        re.compile(r"/(?:Users|home|media|mnt)/[A-Za-z0-9_.-]+/"),
        re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])"),
        re.compile(r"(?i)(?:mongodb(?:\+srv)?|postgres(?:ql)?|mysql|redis)://[^/\s]*:[^/\s@]+@"),
    )
    room_route = re.compile(r"(?i)scene_?\d+_room_?\d+")
    ignored = {
        Path(__file__).resolve(),
        (ROOT / "config/v3b.env").resolve(),
    }
    secret_patterns = (
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    )
    for path in ROOT.rglob("*"):
        is_local_config = (
            path.parent.resolve() == (ROOT / "config").resolve()
            and path.name.startswith("local")
            and path.suffix == ".env"
        )
        if path.resolve() in ignored or is_local_config or not path.is_file():
            continue
        if any(part in {".git", "outputs", ".cache", "tmp", "models", "checkpoints"} for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix.lower() in {".pyc", ".png", ".jpg", ".jpeg"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        machine_text = text
        if path.name == "environment.yml" or path.match("requirements*.txt"):
            # Four-part package versions have the same shape as IPv4 addresses.
            pin_prefix = r"-[ \t]+[A-Za-z][\w.-]*[ \t]*==?" if path.name == "environment.yml" else r"[A-Za-z][\w.-]*[ \t]*=="
            machine_text = re.sub(
                rf"(?m)^([ \t]*{pin_prefix})[0-9]+(?:\.[0-9]+){{3}}(?=[ \t]*(?:#|$))",
                r"\g<1>VERSION",
                text,
            )
        assert not any(pattern.search(machine_text) for pattern in machine_patterns), path
        if path.parts[-1].endswith((".py", ".sh")) and path.relative_to(ROOT).parts[0] in {"scripts", "restart_fullface_native_pipeline"}:
            assert not room_route.search(text), path
        assert not any(pattern.search(text) for pattern in secret_patterns), path


def test_publication_excludes_generated_and_large_binary_content() -> None:
    forbidden_suffixes = {".safetensors", ".pth", ".pt", ".ckpt", ".unitypackage"}
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", "outputs", ".cache", "tmp", "models", "checkpoints"} for part in path.relative_to(ROOT).parts):
            continue
        assert path.suffix.lower() not in forbidden_suffixes, path
        assert path.stat().st_size < 10 * 1024 * 1024, path


def test_unitypackage_builder_emits_a_structurally_complete_archive() -> None:
    required = (
        "room.obj",
        "room.mtl",
        "pbr_textures/basecolor/floor.png",
        "pbr_textures/normal/floor.png",
        "pbr_textures/roughness/floor.png",
        "pbr_textures/metallic/floor.png",
        "pbr_textures/unity_metallic_smoothness/floor.png",
        "UnityImportSettings/Editor/V3bV3PBRSetup.cs",
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        for relative in required:
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test-asset\n")
        package = root / "v3b_v3.unitypackage"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/build_unitypackage.py"),
                "--source-dir",
                str(source),
                "--out-file",
                str(package),
                "--asset-root",
                "Assets/v3b_v3",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        manifest = json.loads(
            package.with_suffix(".unitypackage.manifest.json").read_text(
                encoding="utf-8"
            )
        )
        assert manifest["status"] == "verified"
        assert manifest["required_assets_present"] is True
        assert manifest["asset_count"] == len(required)
        assert manifest["asset_root"] == "Assets/v3b_v3"
        assert manifest["editor_scripts"] == [
            "Assets/v3b_v3/UnityImportSettings/Editor/V3bV3PBRSetup.cs"
        ]
        assert manifest["package"] == "v3b_v3.unitypackage"
        assert str(root) not in json.dumps(manifest)


def test_paper_unity_export_has_portable_manifest_and_packed_textures() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        geometry = root / "geometry"
        geometry.mkdir()
        (geometry / "room.obj").write_text("mtllib room.mtl\n")
        (geometry / "room.mtl").write_text("newmtl floor\n")
        atlas = root / "atlas"
        channels = {
            "basecolor": ("RGB", (101, 92, 76)),
            "normal": ("RGB", (128, 128, 255)),
            "roughness": ("L", 61),
            "metallic": ("L", 13),
        }
        for name, (mode, color) in channels.items():
            path = atlas / "pbr_textures" / name / "floor.png"
            path.parent.mkdir(parents=True)
            Image.new(mode, (4, 3), color).save(path)
        (atlas / "metadata_tileable_pbr_atlas.json").write_text(
            json.dumps({"field_mode": "scale_quilt"}), encoding="utf-8"
        )
        unity = root / "unity"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/export_unity_aligned_pbr.py"),
             "--geometry-unity-dir", str(geometry), "--pbr-run-dir", str(atlas),
             "--editor-script", str(ROOT / "unity/Editor/V3bV3PBRSetup.cs"),
             "--out-dir", str(unity)], check=True, stdout=subprocess.DEVNULL,
        )
        text = (unity / "unity_export_manifest.json").read_text(encoding="utf-8")
        assert str(root) not in text
        manifest = json.loads(text)
        assert manifest["field_mode"] == "scale_quilt"
        assert manifest["faces"] == ["floor"]
        assert manifest["texture_sizes_wh"]["floor"] == [4, 3]
        with Image.open(unity / "pbr_textures/unity_metallic_smoothness/floor.png") as packed:
            assert packed.getpixel((0, 0)) == (13, 13, 13, 194)


def test_third_party_adapters_keep_license_notices() -> None:
    for adapter, license_file in (
        ("da3_lowmem_patch.py", "Depth-Anything-3-Apache-2.0.txt"),
        ("run_chord_local_inference.py", "Ubisoft-CHORD-research-only.txt"),
    ):
        notice = (ROOT / "scripts" / (adapter + ".license")).read_text(encoding="utf-8")
        assert "SPDX-License-Identifier:" in notice
        assert license_file in notice
        assert (ROOT / "third_party_licenses" / license_file).is_file()


def test_public_project_name_is_consistent() -> None:
    runner = (ROOT / "run_from_images.sh").read_text(encoding="utf-8")
    assert "--asset-root Assets/v3b_v3" in runner
    importer_path = ROOT / "unity/Editor/V3bV3PBRSetup.cs"
    assert "unity/Editor/V3bV3PBRSetup.cs" in runner
    importer = importer_path.read_text(encoding="utf-8")
    assert "namespace V3bV3.PBR" in importer
    assert "class V3bV3PBRSetup" in importer
    assert '[MenuItem("Tools/v3b_v3/Apply PBR")]' in importer


class PackageIntegrityTests(unittest.TestCase):
    def test_project_name(self) -> None:
        test_public_project_name_is_consistent()

    def test_public_runner(self) -> None:
        test_paper_runner_invokes_material_stages_in_order()

    def test_license_notices(self) -> None:
        test_third_party_adapters_keep_license_notices()

    def test_runtime_closure(self) -> None:
        test_runtime_python_syntax_and_called_script_closure()

    def test_no_private_data(self) -> None:
        test_no_room_specific_route_or_private_machine_data()

    def test_no_large_binaries(self) -> None:
        test_publication_excludes_generated_and_large_binary_content()

    def test_unitypackage_builder(self) -> None:
        test_unitypackage_builder_emits_a_structurally_complete_archive()

    def test_portable_manifests(self) -> None:
        test_paper_unity_export_has_portable_manifest_and_packed_textures()


if __name__ == "__main__":
    unittest.main()
