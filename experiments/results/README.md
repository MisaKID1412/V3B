# Evaluation results

[Results tables](tables.md)

[Evaluation protocol](../paper_configuration/paper_protocol.py)

## Tables 1 and 2 · room appearance

[Directional scores](table1_per_room.csv) list measured room–method–metric entries for 11 rooms and six methods. The unlit BaseColor SSIM and MAE are listed to four decimal places. [Panorama scores](table2_per_room.csv) list 33 room–method entries.

[Summary statistics](appearance_statistics.csv) give equal-room means, sample standard deviations, paired differences, confidence intervals and wins. The differences are V3B minus the comparator. Lower LPIPS, MAE and dispersion count as wins. The summary script checks the room IDs for each method against the [evaluation list](paper_rooms.json). Recompute the statistics from this directory with:

```sh
python summarize_appearance.py > appearance_statistics_recomputed.csv
```

The bootstrap unit is one matched room. Sort the 11 room IDs in ascending order, sample 11 with replacement per draw, and take the 2.5th and 97.5th percentiles of 10,000 mean differences (NumPy PCG64, seed **2035**).

## Table 3 · geometry

[Room geometry by processing stage](geometry_stages.csv) gives the VGGT-1B scores for the 11 evaluation rooms. `RoomFormer-init` denotes Raw initialization and `Full V3B` denotes refined geometry. Table 3 weights each room equally. Corner and wall offsets are in centimetres.

## Table 4 · observation admission

[Per-room admission scores](admission_per_room.csv) cover the DA3/SAM 3 baseline in Table 4 and the VGGT-1B and SegFormer-B4 replacement arms. The DA3/SAM 3 baseline uses the absolute thresholds described in Section 4.1.5. The [threshold sweep](admission_sweep.csv) uses [height-normalized DA3/SAM 3](admission_da3_height_normalized_per_room.csv) at 1.0×. The [pooled missed-furniture counts](missed_furniture_pixel_counts.csv) give 48.9% rejection at +Surface.

## Table 5 · source and reference comparisons

[Material instances](material_instances.csv) list the 42 annotated instances and membership in the 33-instance cohort. The [material protocol](../paper_configuration/paper_protocol.py) defines joint eligibility after source-photo exclusion. [Table 5 bootstrap settings](table5_bootstrap.json) specify 10,000 paired draws over material instances (NumPy PCG64, seed **20260716**, sorted instance IDs).

[Map-pair scoring](score_material_pair.py) computes the phase-insensitive similarity for one output map and one independent reference map, using separate valid support masks. For example:

```sh
python score_material_pair.py basecolor output.png output_mask.png reference.png reference_mask.png
```

PNG inputs follow the native channel conventions of CHORD or Material Palette. The MatFusion input is its native linear SVBRDF tensor (.npy). For each output–reference pair, average the estimator's native map similarities with equal weights. The [source-exclusion and aggregation script](../paper_configuration/paper_evaluation.py) groups the scores by original exposure.

## Experiment 2B · prototype coefficient sensitivity

[Coefficient and sampling settings](prototype_sensitivity_config.json) specify the nominal values, draw order and random generator. The shared retention factor scales both the floor and other-surface weights. The [perturbation protocol](../paper_configuration/paper_protocol.py) describes reselection and paired scoring for each draw.

## Table 6 · count and area composition

[Surface inventory](real_surfaces.csv) lists the 32 annotated surfaces. [Composition](composition_summary.csv), [purity sensitivity](purity_summary.csv), and the [duplicate-merging ablation](no_duplicate_merge.csv) report aggregate count accuracy and area error. The [surface protocol](../paper_configuration/paper_protocol.py) describes evaluation within each surface's valid domain.

To summarize the included results, run:

```sh
python summarize_material_results.py
```
