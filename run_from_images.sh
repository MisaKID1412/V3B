#!/usr/bin/env bash
# V3B reconstruction and Unity export.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$PROJECT_DIR/config/v3b.env}"
[[ -f "$CONFIG_FILE" ]] || { echo "Copy config/v3b.env.example to config/v3b.env and enter the dataset and model paths." >&2; exit 2; }
caller_resume="${RESUME-}"
set -a
source "$CONFIG_FILE"
set +a
RESUME="${caller_resume:-${RESUME:-0}}"
: "${DATASET_DIR:?Set DATASET_DIR}" "${SD_PY:?Set SD_PY}" "${CHORD_PY:?Set CHORD_PY}"
export PROJECT_DIR IMAGE_DIR="${IMAGE_DIR:-$DATASET_DIR/input_images}"
export RUN_ROOT="${RUN_ROOT:-$PROJECT_DIR/outputs/${RUN_NAME:-paper_room}}"
export GPU_ID="${GPU_ID:-0}" STRICT_V3B=1
export RUN_CANDIDATE_CHORD_ON_2080=1
export CHORD_CANDIDATE_DIR="$RUN_ROOT/candidate_prototypes"
export MATERIAL_LAYOUT_DIR="$RUN_ROOT/material_layout"
export SOURCE_PACKAGE_DIR="$RUN_ROOT/source_package"
export PYTHONPATH="$PROJECT_DIR/scripts:$PROJECT_DIR/experiments/paper_configuration${PYTHONPATH:+:$PYTHONPATH}"
PAPER_SETTINGS="$PROJECT_DIR/experiments/paper_configuration/paper_config.json"
# PAPER_ROOM selects only the documented target texel density. A new room uses
# the explicit TEXTURE_PPM, with 900 as its default.
read -r TEXTURE_PPM MATERIAL_CLUSTER_COMPONENTS MATERIAL_MAX_PER_FACE SURFACE_NORMAL_MIN_COS < <(
    "$SD_PY" - "$PAPER_SETTINGS" "${PAPER_ROOM:-}" "${TEXTURE_PPM:-900}" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    c = json.load(stream)["paper_regions"]
density = c["atlas_density_by_room"][sys.argv[2]] if sys.argv[2] else float(sys.argv[3])
if int(density) != density:
    raise ValueError("Target texture density must be an integer")
if density <= 0:
    raise ValueError("Target texture density must be positive")
print(int(density), c["initial_clusters"], c["max_clusters"], c["normal_abs_cos_min"])
PY
)
export TEXTURE_PPM MATERIAL_CLUSTER_COMPONENTS MATERIAL_MAX_PER_FACE SURFACE_NORMAL_MIN_COS
if [[ "${PAPER_ROOM:-}" == "room_O" ]]; then
    export MIN_WALL_TEXTURE_WIDTH=512
fi
export V3B_PAPER_REGION_DISCOVERY=1
if [[ -z "${CAMERA_METADATA_JSON:-}" && -f "$DATASET_DIR/camera_metadata.json" ]]; then
    export CAMERA_METADATA_JSON="$DATASET_DIR/camera_metadata.json"
fi
if [[ -z "${EXISTING_DA3_NPZ:-}" && -f "$DATASET_DIR/existing_da3/results.npz" ]]; then
    export EXISTING_DA3_NPZ="$DATASET_DIR/existing_da3/results.npz"
    export EXISTING_DA3_SCENE_GLB="$DATASET_DIR/existing_da3/scene.glb"
    export EXISTING_DA3_CAMERA_POSES="$DATASET_DIR/existing_da3/camera_poses.json"
fi
if [[ -e "$RUN_ROOT" && ( "$RESUME" != "1" || ! -f "$RUN_ROOT/.paper-run" ) ]]; then
    echo "Use a new RUN_ROOT, or RESUME=1 with an existing paper run." >&2; exit 2
fi
mkdir -p "$RUN_ROOT"
if [[ -f "$RUN_ROOT/.paper-run" ]]; then
    cmp -s "$PAPER_SETTINGS" "$RUN_ROOT/.paper-run" || { echo "Paper settings changed; start a new run." >&2; exit 2; }
else
    cp "$PAPER_SETTINGS" "$RUN_ROOT/.paper-run"
fi
# The shared frontend supplies admitted RGB, source provenance, candidate CHORD
# outputs, the initial appearance ranking, and the visible-seed label field.
RUN_FROM=preflight RUN_UNTIL=material_layout bash "$PROJECT_DIR/restart_fullface_native_pipeline/scripts/run_new_dataset_full_pipeline_2080.sh"
candidate_meta="$CHORD_CANDIDATE_DIR/metadata_view_contributor_chord_inputs.json"
material_meta="$CHORD_CANDIDATE_DIR/metadata_view_contributor_chord_materials.json"
clean="$RUN_ROOT/clean_patch_layout"
prepared="$RUN_ROOT/prepared_prototypes"
final_chord="$RUN_ROOT/final_chord"
atlas="$RUN_ROOT/pbr_atlas"
unity="$RUN_ROOT/unity_project"

# Each successful new stage receives a completion marker. On resume,
# preserve an incomplete output separately before repeating its stage.
stage() {
    local output="$1" marker="$1.paper-complete"
    shift
    if [[ -f "$marker" && -e "$output" ]]; then return; fi
    if [[ -e "$output" ]]; then mv "$output" "$output.incomplete.$(date +%s).$$"; fi
    "$@"
    [[ -e "$output" ]] || { echo "Stage output missing: $output" >&2; return 1; }
    touch "$marker"
}
read -r contamination_weight clean_gain old_contam contam_drop < <(
    "$SD_PY" - "$PAPER_SETTINGS" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    p = json.load(stream)["prototype"]
g = p["replacement_gates"]
print(p["clean_weights"]["contamination"], g["clean_gain"], g["old_contamination"], g["contamination_drop"])
PY
)
stage "$clean" "$SD_PY" "$PROJECT_DIR/scripts/paper/select_clean_material_patches.py" \
  --rank-by-material --layout-dir "$MATERIAL_LAYOUT_DIR" --candidate-metadata "$candidate_meta" --material-metadata "$material_meta" \
  --chord-input-dir "$CHORD_CANDIDATE_DIR/chord_inputs" --out-dir "$clean" --purity-weight "$contamination_weight" \
  --min-switch-margin "$clean_gain" --switch-contamination-threshold "$old_contam" --min-contamination-drop "$contam_drop"
stage "$prepared" "$SD_PY" "$PROJECT_DIR/scripts/paper/prepare_patch_preserving_tileable_inputs.py" \
  --current-run-dir "$RUN_ROOT" --layout-dir "$clean" --chord-input-dir "$CHORD_CANDIDATE_DIR/chord_inputs" --out-dir "$prepared"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
stage "$final_chord" "$CHORD_PY" "$PROJECT_DIR/scripts/run_chord_local_inference.py" \
  --chord-repo "$CHORD_REPO" --ckpt "$CHORD_CKPT" --config-path "$CHORD_CONFIG" \
  --input-dir "$prepared/tileable_chord_inputs" --output-dir "$final_chord" --device cuda --size 0 --pad-multiple 32
stage "$atlas" "$SD_PY" "$PROJECT_DIR/scripts/paper/compose_tileable_pbr_atlas.py" \
  --current-run-dir "$RUN_ROOT" --layout-dir "$clean" --tileable-input-dir "$prepared/tileable_chord_inputs" \
  --chord-output-dir "$final_chord" --candidate-metadata "$candidate_meta" --out-dir "$atlas" \
  --atlas-resolution-scale "${ATLAS_RESOLUTION_SCALE:-2.0}" --field-mode scale_quilt --use-soft-weights
stage "$RUN_ROOT/unity_geometry" "$SD_PY" "$PROJECT_DIR/scripts/export_unity_from_source_package.py" \
  --source-package-dir "$SOURCE_PACKAGE_DIR" --texture-dir "$atlas/pbr_textures/basecolor" \
  --out-dir "$RUN_ROOT/unity_geometry" --target-height-m "${TARGET_UNITY_HEIGHT_M:-2.7}" --version-name v3b_paper
stage "$unity" "$SD_PY" "$PROJECT_DIR/scripts/export_unity_aligned_pbr.py" \
  --geometry-unity-dir "$RUN_ROOT/unity_geometry" --pbr-run-dir "$atlas" \
  --editor-script "$PROJECT_DIR/unity/Editor/V3bV3PBRSetup.cs" --out-dir "$unity"
stage "$RUN_ROOT/V3B.unitypackage" "$SD_PY" "$PROJECT_DIR/scripts/build_unitypackage.py" \
  --source-dir "$unity" --out-file "$RUN_ROOT/V3B.unitypackage" --asset-root Assets/v3b_v3
echo "Paper run complete: $RUN_ROOT/V3B.unitypackage"
