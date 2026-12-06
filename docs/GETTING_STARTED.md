# Getting started with V3B

[Back to the project overview](../README.md)

Run all commands below from the repository root.

`run_from_images.sh` reconstructs an editable room from overlapping photographs and exports a Unity project and package. The paper reports timing on an RTX 3090.

The repository contains the orchestration and reconstruction/material code. It
does **not** redistribute datasets, third-party repositories, or model weights.
Configure those external dependencies before the first run.

The tested path targets Linux with an NVIDIA CUDA GPU. An 11 GiB RTX 2080 Ti
is supported through the automatic DA3 low-memory path; more VRAM is useful for
rooms with many source views. Keep several gigabytes of free disk space per
room: intermediate depth, masks, projected atlases, and audit artifacts are
retained so an interrupted run can be resumed and its decisions inspected.

## Paper route

Each face uses reliable observed Lab texels for clustering. The paper configuration sets 12 initial centers, up to eight materials and up to three candidate regions per material. A region needs at least 64 connected material texels and purity of at least 0.86 among its observed texels. The best contributing source is rectified for each region. After the first CHORD pass, candidates for a material compete according to the appearance score and three artifact-replacement gates. The selected crop goes through a second CHORD pass. The atlas builder uses its recorded surface footprint to set scale and quilts textured materials.

## Input contract

Create a dataset directory containing:

```text
my_room/
  input_images/
    0000.jpg
    0001.jpg
    ...
```

Optional files:

- `camera_metadata.json` for known same-center cameras, including panorama-derived synthetic views.
- `existing_da3/results.npz`, `existing_da3/scene.glb`, and
  `existing_da3/camera_poses.json` to reuse a compatible DA3 inference.

A COLMAP model is optional. The default DA3-aligned projection path does not
require one.

The optional known-camera schema is documented in
[camera metadata](CAMERA_METADATA.md).

## Setup

1. On Linux x86-64 with an NVIDIA driver compatible with CUDA 12.1, create the main reconstruction environment:

   ```bash
   conda env create -f environment.yml
   conda activate v3b-reconstruction
   ```

2. Follow the upstream instructions in [THIRD_PARTY.md](../THIRD_PARTY.md) for DA3, RoomFormer, SAM 3, CHORD and IOPaint/LaMa. Configure their interpreters and the IOPaint executable separately.
3. Copy `config/v3b.env.example` to `config/v3b.env`. Set `SD_PY` to the output of `command -v python` in the activated environment and set the remaining paths for the datasets, tools and checkpoints you installed.

## Run

```bash
bash run_from_images.sh
```

To use a config outside the repository:

```bash
CONFIG_FILE=/absolute/path/to/room.env bash run_from_images.sh
```

Interrupted jobs can be continued without replacing completed stages:

```bash
RESUME=1 CONFIG_FILE=/absolute/path/to/room.env bash run_from_images.sh
```

Use the same room configuration and RUN_NAME to resume. Each completed stage is recorded in its output directory. See [Pipeline](PIPELINE.md) for the reconstruction stages.

## Outputs

- `candidate_prototypes/` stores the admitted source patches, their footprints and candidate appearance scores.
- `clean_patch_layout/metadata_clean_patch_selection.json` records the initial and final source identity and the replacement costs.
- `pbr_atlas/metadata_tileable_pbr_atlas.json` records the footprint periods and synthesis choices. Four aligned PBR maps per surface are in `pbr_atlas/pbr_textures/`.
- `unity_project/` contains geometry, textures and the Unity importer. `V3B.unitypackage` is the importable package.

## Unity import

In Unity, choose **Assets > Import Package > Custom Package** and select
`V3B.unitypackage`. The included Editor script configures BaseColor, normal,
and packed metallic/smoothness maps, creates per-face materials, and writes
`room_pbr.prefab`. It supports URP Lit, HDRP Lit, or the built-in Standard
shader, selecting the first available option in that order. The same setup can
be rerun from **Tools > v3b_v3 > Apply PBR**. Imported assets are placed under
`Assets/v3b_v3`.

## Configuration and evaluation

The paper route runs CHORD on the candidate patches and then on the selected, lighting-corrected prototypes. [Paper configuration](../experiments/paper_configuration/README.md) describes the values and the leave-one-source-out scorer. Run `bash check_release.sh` for the CPU package checks.
