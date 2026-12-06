# Third-party software, models and data

Original V3B code is covered by the [project license](LICENSE). The source adaptations below retain their listed licenses and notices. Obtain external software, model weights and research data directly from their publishers. Set paths to your installations in `config/v3b.env`.

## Source adaptations in this repository

| V3B file | Upstream work and V3B changes | Applicable terms |
|---|---|---|
| `scripts/da3_lowmem_patch.py` | Adapts the DA3 backbone and DPT forward paths to offload retained features to pinned host memory and reload them per chunk. Upstream notices name Meta Platforms, Inc. and affiliates, and ByteDance Ltd. and/or its affiliates. [Backbone](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/41736238f5bced4debf3f2a12375d2466874866d/src/depth_anything_3/model/dinov2/vision_transformer.py) · [DPT](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/41736238f5bced4debf3f2a12375d2466874866d/src/depth_anything_3/model/dualdpt.py) | [Apache License 2.0](third_party_licenses/Depth-Anything-3-Apache-2.0.txt) |
| `scripts/run_chord_local_inference.py` | Adapts the CHORD inference example for local checkpoint loading, padding and map export. [Upstream example](https://github.com/ubisoft/ubisoft-laforge-chord/blob/675a29d1fee5e1b256833bd4edabd619be43d0c7/test.py) | [Ubisoft Machine Learning License, Research-Only – Copyleft](third_party_licenses/Ubisoft-CHORD-research-only.txt) |

The adjacent `.license` files identify upstream attribution and modifications. Ubisoft limits its covered source and models to academic or research use and requires distributed derivatives to carry the same license. Retain the attribution, modification notices and license texts with the covered files.

## Reconstruction dependencies

| Component and recorded source version | Source and checkpoint terms | Official model source |
|---|---|---|
| Depth Anything 3, [4173623](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/41736238f5bced4debf3f2a12375d2466874866d) | Apache-2.0 source. For `DA3-LARGE-1.1`, the upstream repository’s model table lists CC BY-NC 4.0, while the pinned Hugging Face model card lists Apache-2.0. Commercial permission for this checkpoint is unresolved in these records. | [Repository model table](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/41736238f5bced4debf3f2a12375d2466874866d/README.md#model-zoo) · [model card and weights at 0e109ae](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c) |
| RoomFormer, [e88a7e3](https://github.com/ywyue/RoomFormer/tree/e88a7e3a81e384e15ea5bdc02d893267a2b6cac1) | MIT source. The authors link Structured3D checkpoints. The linked release documentation does not specify checkpoint-specific terms. | [Official checkpoints](https://github.com/ywyue/RoomFormer/tree/e88a7e3a81e384e15ea5bdc02d893267a2b6cac1#checkpoints) |
| SAM 3, [2814fa6](https://github.com/facebookresearch/sam3/tree/2814fa619404a722d03e9a012e083e4f293a4e53) | [SAM License, including its Acceptable Use Policy](https://github.com/facebookresearch/sam3/blob/2814fa619404a722d03e9a012e083e4f293a4e53/LICENSE). The gated checkpoint requires acceptance from the provider. | [Request access to facebook/sam3](https://huggingface.co/facebook/sam3) |
| CHORD, [675a29d](https://github.com/ubisoft/ubisoft-laforge-chord/tree/675a29d1fee5e1b256833bd4edabd619be43d0c7) | [Ubisoft research-only, copyleft terms](https://github.com/ubisoft/ubisoft-laforge-chord/blob/675a29d1fee5e1b256833bd4edabd619be43d0c7/LICENSE) cover the source and AI models. | [Request weights and accept terms](https://huggingface.co/Ubisoft/ubisoft-laforge-chord) |
| LaMa via [IOPaint 1.5.3](https://github.com/Sanster/IOPaint/tree/iopaint-1.5.3) | IOPaint and the original LaMa source are Apache-2.0. The IOPaint loader specifies a TorchScript conversion of Big-LaMa, `big-lama.pt` (upstream MD5 `e3aa4aaa15225a33ec84f9f4bc47e500`). Separate terms for this converted weight file were not established. | [IOPaint loader and download](https://github.com/Sanster/IOPaint/blob/iopaint-1.5.3/iopaint/model/lama.py) · [original LaMa models](https://github.com/advimman/lama#models) |

For DA3, set `DA3_MODEL_DIR` to the directory containing the pinned model snapshot. For IOPaint 1.5.3, set both `IOPAINT_MODEL_DIR` and `TORCH_HOME`. Its loader expects Big-LaMa under `$TORCH_HOME/hub/checkpoints/big-lama.pt` and can download the file on first use.

## Comparison methods

| Component | Release or variant and terms | Sources |
|---|---|---|
| VGGT | The geometry comparator is identified as VGGT-1B. The original `facebook/VGGT-1B` weight card lists CC BY-NC 4.0. The code repository currently carries the VGGT License. The authors also publish a separately named commercial checkpoint. The comparison record has no checkpoint digest. | [Original weight card](https://huggingface.co/facebook/VGGT-1B) · [source license](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt) |
| SegFormer | The mask evaluation runner defaults to `nvidia/segformer-b4-finetuned-ade-512-512`. The B4 model card refers users to NVIDIA’s source license, which limits use to research or evaluation. | [B4 ADE20K weights](https://huggingface.co/nvidia/segformer-b4-finetuned-ade-512-512) · [NVIDIA license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) |
| MaterialSeg3D | The authors provide their implementation and model links. Their repository lists no project-wide license for its code or checkpoints. | [Official release](https://github.com/PROPHETE-pro/MaterialSeg3D) |
| Material Palette | The authors license their project code under MIT and identify CreativeML Open RAIL-M for the Stable Diffusion v1.5 extraction checkpoint. The decomposition checkpoint is a separate download. An exact decomposition artifact hash and a separate license for it were not established. | [Code, installation and checkpoint links](https://github.com/astra-vision/MaterialPalette) · [authors’ license explanation](https://github.com/astra-vision/MaterialPalette#license) |
| MatFusion | The comparison uses the environment v1 Diffusers variant. Both the source and the authors’ `env_v1_diffusers/LICENSE.txt` inside the model archive specify Apache-2.0. Training datasets have separate terms. | [Source and pretrained archives](https://github.com/samsartor/matfusion#pretrained-models) · [authors’ model archive](https://www.cs.wm.edu/~ppeers/publications/Sartor2023MFA/data/env_v1_diffusers.tar.lz4) |

## Structured3D

Request the data through the authors’ agreement form. After approval, the authors grant access to the dataset. Its terms permit non-commercial research and educational use, require attribution to Zheng et al. (ECCV 2020), and prohibit redistributing downloaded data in whole or in part. The authors separately license their visualization tools under MIT. [Official download instructions](https://structured3d-dataset.org/#download) · [application form](https://forms.gle/LXg4bcjC2aEjrL9o8) · [dataset terms](https://drive.google.com/file/d/13ZwWpU_557ZQccwOUJ8H5lvXD7MeZFMa/view) · [official tools](https://github.com/bertjiazheng/Structured3D)

## Tested checkpoint fingerprints

Recorded SHA-256 hashes for three external checkpoints:

```text
roomformer_stru3d_tight.pth
  sha256 94d82eacfc37ea19d786ddbb0f8b507eabfb0d702ff892033717f9bfcbc5c4cf
roomformer_stru3d.pth
  sha256 1bd96a508ac0cc3d1b2a83eb77ff732014fc7336f0a904a12f0de884aef91247
chord_v1.safetensors
  sha256 b56f48857f1d84f0d051284d0c1f3ac58ecc6e86fba15c4849789f3807dd0cc2
```

## Environment split

The verified installation used Python 3.10 for DA3, RoomFormer, the main
reconstruction environment, and CHORD; SAM 3 used Python 3.12. The main
environment had PyTorch 2.5.1, torchvision 0.20.1, OpenCV 4.11, NumPy 1.26.4,
SciPy 1.11.4, and IOPaint 1.5.3. CHORD used PyTorch 2.5.1+cu121, diffusers
0.38.0, and transformers 4.57.1.

`requirements-runtime.txt` covers the ordinary geometry/image libraries used
by this repository. It does not replace the installation requirements of DA3,
RoomFormer, SAM 3, CHORD, or IOPaint.
