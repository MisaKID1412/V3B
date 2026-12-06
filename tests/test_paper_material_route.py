import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/paper_configuration"))
sys.path.insert(0, str(ROOT / "scripts"))
from paper_region_discovery import discover_paper_regions


class PaperMaterialTests(unittest.TestCase):
    def test_connected_evidence_before_traceback(self):
        red = np.full((8, 9, 3), (0.8, 0.2, 0.1), dtype=np.float32)
        support = np.ones((8, 9), dtype=np.float32)
        masks = {key: support for key in ("reliability", "valid_count", "mask_boundary_trust", "footprint_area")}
        masks.update(source=support > 0, high=support > 0)
        _, clusters = discover_paper_regions("wall_00", red, masks)
        self.assertEqual(len(clusters), 1)
        self.assertGreaterEqual(clusters[0]["representative"]["connected_material_pixels"], 64)
        for key in ("source", "high"):
            masks[key][:, 4] = False
        _, clusters = discover_paper_regions("wall_00", red, masks)
        self.assertEqual(clusters, [])

    def test_global_rank_across_traceback_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = root / "layout"
            layout.mkdir()
            stems = ["winner", "runner-up"]
            image = Image.fromarray(np.full((32, 32, 3), 110, dtype=np.uint8))
            for stem in stems:
                image.save(root / (stem + ".png"))
            material = {"material_index": 0, "material_id": 0, "chosen_stem": stems[0], "selected_region": 0}
            (layout / "metadata_material_placement.json").write_text(json.dumps(
                {"faces": [{"face": "floor", "materials": [material]}]}))
            for key in ("view_candidates", "candidate_scores"):
                regions = [{"region": i, "material_id": 0, key: [{"stem": stem, "score": float(i)}]}
                           for i, stem in enumerate(stems)]
                (root / (key + ".json")).write_text(json.dumps({"stats": [{"face": "floor", "regions": regions}]}))
            subprocess.run([sys.executable, str(ROOT / "scripts/paper/select_clean_material_patches.py"),
                            "--rank-by-material", "--layout-dir", str(layout), "--candidate-metadata",
                            str(root / "view_candidates.json"), "--material-metadata", str(root / "candidate_scores.json"),
                            "--chord-input-dir", str(root), "--out-dir", str(root / "out")], check=True,
                           stdout=subprocess.DEVNULL)
            output = json.loads((root / "out/metadata_clean_patch_selection.json").read_bytes())
            candidates = output["changes"][0]["top_candidates"]
            self.assertEqual([(c["stem"], c["compose_rank"]) for c in candidates], list(zip(stems, [0, 1])))


if __name__ == "__main__":
    unittest.main()
