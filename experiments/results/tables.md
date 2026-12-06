# V3B results

Tables 1–6 and Experiment 2B from the V3B manuscript.

## Table 1 · Directional views

Mean ± sample standard deviation across 11 rooms.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MAE ↓ | Same-ray RGB dispersion ↓ |
|---|---:|---:|---:|---:|---:|
| MVInpainter | 11.10 ± 2.42 | 0.578 ± 0.062 | 0.610 ± 0.101 | 0.234 ± 0.068 | 0.1003 ± 0.0260 |
| Fillerbuster | 10.04 ± 2.77 | 0.525 ± 0.076 | 0.645 ± 0.101 | 0.256 ± 0.076 | 0.1472 ± 0.0459 |
| Weighted RGB fusion | 10.907 ± 4.028 | 0.6312 ± 0.1167 | 0.5061 ± 0.0813 | 0.2426 ± 0.0861 | — |
| LaMa-completed atlas | 8.006 ± 3.259 | 0.5052 ± 0.1218 | 0.5783 ± 0.1368 | 0.3784 ± 0.1259 | — |
| V3B clean BaseColor (unlit) | 14.24 ± 3.04 | 0.7022 ± 0.0941 | 0.5586 ± 0.1198 | 0.1558 ± 0.0643 | — |
| **Full V3B (illuminated)** | **14.763 ± 3.902** | **0.7849 ± 0.0680** | **0.3622 ± 0.0591** | **0.1507 ± 0.0525** | **0.00382 ± 0.00143** |

## Table 2 · Panoramas

Mean ± sample standard deviation across 11 rooms.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MAE ↓ |
|---|---:|---:|---:|---:|
| LGPN | 13.59 ± 3.08 | 0.480 ± 0.082 | 0.536 ± 0.032 | 0.186 ± 0.066 |
| PanoDR | 14.88 ± 3.95 | 0.472 ± 0.094 | **0.478 ± 0.051** | 0.168 ± 0.084 |
| **Full V3B (illuminated)** | **15.33 ± 3.84** | **0.500 ± 0.187** | 0.527 ± 0.063 | **0.146 ± 0.071** |

## Table 3 · Projection-frame accuracy

| Depth estimator | Stage | Floorplan IoU ↑ | Corner error (cm) ↓ | Wall offset (cm) ↓ | Relative height ↓ |
|---|---|---:|---:|---:|---:|
| DA3 | Raw initialization | 0.7017 | 62.83 | 31.72 | 0.2034 |
| DA3 | Full V3B | 0.8011 | 42.27 | 23.38 | 0.1805 |
| VGGT-1B | Raw initialization | 0.6279 | 71.94 | 42.78 | 0.2681 |
| VGGT-1B | Full V3B | 0.8043 | 42.97 | 19.98 | 0.2128 |

## Table 4 · Observation admission

Contamination (%) is shown as mean ± sample standard deviation. Scenes lower counts rooms with lower contamination than the preceding tier.

| Tier | DA3 + SAM 3 | Scenes lower | VGGT-1B + SAM 3 | Scenes lower | DA3 + SegFormer-B4 | Scenes lower |
|---|---:|---:|---:|---:|---:|---:|
| Mask only | 13.2 ± 6.9 | — | 13.2 ± 6.9 | — | 32.5 ± 17.4 | — |
| +Depth | 9.4 ± 6.4 | 11/11 | 9.3 ± 5.8 | 11/11 | 29.6 ± 19.5 | 10/11 |
| +Surface | 7.4 ± 5.7 | 10/11 | 7.9 ± 5.6 | 10/11 | 26.1 ± 22.9 | 10/11 |
| Full | 2.3 ± 3.5 | 11/11 | 1.2 ± 1.7 | 11/11 | 20.5 ± 27.6 | 9/11 |

Full-tier miss-rejection is 77.0%, 84.1%, and 67.2%, in the same order.
Full-tier DA3/SAM 3 coverage is 26.0%. Its depth and surface tests reject 48.9% of furniture pixels missed by SAM 3.

## Table 5 · Material consistency with CHORD

| Source strategy | Mean ↑ | Std | Median ↑ |
|---|---:|---:|---:|
| Standard Raw | 0.6350 | 0.0524 | 0.6373 |
| Rectified | 0.6468 | 0.0452 | 0.6438 |
| Atlas | 0.6622 | 0.0589 | 0.6602 |
| **Trace-Back** | **0.6770** | 0.0552 | **0.6767** |

| Trace-Back comparison | Gain ↑ | 95% CI | Improved |
|---|---:|---|---:|
| vs. Raw | +0.0420 | [+0.020, +0.064] | 24/33 |
| vs. Rectified | +0.0301 | [+0.014, +0.046] | 27/33 |
| vs. Atlas | +0.0147 | [−0.005, +0.034] | 20/33 |

## Experiment 2B · Additional estimators and coefficient sensitivity

| Estimator | Trace-Back vs. Raw gain | Improved | Trace-Back vs. Atlas gain | 95% CI vs. Atlas | Improved |
|---|---:|---:|---:|---|---:|
| CHORD | +0.042 | 24/33 | +0.015 | [−0.005, +0.034] | 20/33 |
| Material Palette | +0.099 | 28/33 | +0.018 | [−0.010, +0.047] | 28/33 |
| MatFusion-Env | +0.132 | 33/33 | +0.047 | [+0.025, +0.072] | 33/33 |

Trace-Back improves over Atlas in ten of twelve room–estimator comparisons, with both exceptions in the adversarial room.

| Coefficient perturbation | Result |
|---|---:|
| Seeded trials | 10 |
| Joint perturbation of 14 coefficients | ±20% |
| Source selection changes | 0 |
| Pooled gain range vs. Raw | +0.017 to +0.060 |
| Mean gain vs. Raw | +0.039 |
| Improved | 24/33 |

## Table 6 · Material counts and composition

Area TV is averaged over the ten two-material surfaces.

| Method | K = 1 | K = 2 | Complete | Area TV ↓ |
|---|---:|---:|---:|---:|
| Always-K = 1 | 22/22 | 0/10 | 22/32 | 0.318 |
| Always-K = 2 | 0/22 | 10/10 | 10/32 | — |
| MatPal-MV+CF | 18/22 | 2/10 | 20/32 | 0.254 |
| MatSeg3D-MV+CF | 17/22 | 7/10 | 24/32 | 0.212 |
| V3B-Vis+CF (control) | 17/22 | 10/10 | 27/32 | 0.137 |
| **Full V3B (Ours)** | **17/22** | **10/10** | **27/32** | **0.092** |

Per-room count accuracy is 8/8, 8/8, 5/10, and 6/6. Across purity thresholds 0.78–0.94, the five count errors in the adversarial room persist.
