# V3B: Qualified Evidence Provenance for Empty-Room Reconstruction with Multi-Material PBR Atlases

Mincheng Piao, Minjun Kim, Nakmin Choi, and Jong-Il Park. Manuscript submitted to IEEE VR 2027.

V3B reconstructs an editable empty-room mesh from overlapping photographs of a furnished room. It traces each material to observed source patches and exports per-surface base color, normal, roughness, and metallic maps to Unity.

![V3B pipeline from furnished-room photographs to an editable mesh with PBR atlases](docs/assets/pipeline.png)

## Run

On Linux with an NVIDIA GPU, prepare the [environment](environment.yml) and obtain the [external models and checkpoints](THIRD_PARTY.md). Copy the configuration template and set the paths for your room photographs and model installations.

```bash
conda env create -f environment.yml
conda activate v3b-reconstruction
cp config/v3b.env.example config/v3b.env
```

After editing the configuration, run `bash run_from_images.sh`. The output includes a Unity project and an importable `.unitypackage`. [Setup and Unity import](docs/GETTING_STARTED.md) · [Reconstruction pipeline](docs/PIPELINE.md)

## Material editing

The same reconstructed wall is shown with three replacement materials.

![Three headset views showing red brick, a brown finish, and pale tiles on the same wall](docs/assets/supplementary/wall-material-editing.jpg)

## Evaluation

[Reconstruction settings](experiments/paper_configuration/README.md) · [Results tables](experiments/results/tables.md) · [Evaluation](experiments/results/README.md) · [Evaluated room IDs](experiments/results/paper_rooms.json) · [Room selection protocol](experiments/room_selection/select_rooms.py)

## License

Original V3B source code is available under the [MIT License](LICENSE). Third-party code, models, and data retain their [upstream terms](THIRD_PARTY.md). The code license excludes the paper figures.
