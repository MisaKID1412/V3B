# Reconstruction settings and evaluation

The settings for Sections 3 and 4 are in [paper_config.json](paper_config.json).

| Module | Input and output |
|---|---|
| [paper_regions.py](paper_regions.py) | Takes aligned local/surface normals, depths and upstream validity to produce per-observation admission and retained weights. A second entry point takes an observed 8-bit OpenCV Lab atlas, reliability and optional scored windows to produce material labels and qualified candidates. |
| [paper_prototypes.py](paper_prototypes.py) | Ranks qualified source candidates using the recorded per-candidate evidence for Eqs. (S1)–(S2) of the supplemental material, then applies the three replacement criteria in Eq. (S3). |
| [paper_evaluation.py](paper_evaluation.py) | Freezes settings, the exposure split, and prediction files. Given upstream per-reference similarities and original exposure IDs, excludes each source and its aliases, gives remaining reference exposures equal weight, and aggregates repeats and then views. |
| [paper_protocol.py](paper_protocol.py) | Evaluation protocol for appearance, observation admission, material eligibility, source comparisons, prototype perturbations, and surface composition. |

Run these commands from this directory:

```sh
python3 paper_regions.py --self-test
python3 paper_prototypes.py example_room_O_wall_01.json
python3 paper_evaluation.py self-test
```

The worked example applies the three replacement criteria in Eq. (S3) to one wall region. The self-tests use synthetic data.

Atlas density is shared across the surfaces of a room. The Structured3D rooms and the first real room use 900 texels per reconstruction unit. The second through fourth real rooms use 2700. The maximum side is 4096 pixels. In the files, `room_O`, `room_A`, `room_B` and `room_C` denote the first, second, third and fourth real rooms, respectively. The third room is the adversarial mixed-lighting room.

[Evaluation](../results/) contains the results tables, measurement files, and sensitivity settings.
