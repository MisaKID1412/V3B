# Reconstruction pipeline

[Paper configuration](../experiments/paper_configuration/README.md) lists the reference parameters. The default command is `bash run_from_images.sh`.

| Stage | Computation | Output |
|---|---|---|
| Projection frame | DA3 estimates geometry and cameras. RoomFormer supplies candidate outlines. Refitting updates horizontal planes and wall offsets. | A closed shell and per-face UV charts |
| Observation admission | Reject masks, depth residual, point-to-plane distance and the local depth-normal agreement test gate each observation. The accepted samples retain their projection weights and source identities. | Observed atlases and source records |
| Material discovery | Positive-reliability observed Lab texels enter weighted K-means with 12 initial centers. The algorithm merges similar centers, reassigns small groups and bounds the material count at eight. Scored windows require purity ≥0.86 and at least 64 connected material texels. Nonmaximum suppression retains up to three regions per material. | Material regions with source-traceable crops |
| Trace-Back | Rank source views for each region by valid coverage, aggregate contribution, mean view cosine and depth agreement. Aggregate contribution also incorporates source footprint and mask-boundary clearance. Rectify and retain the highest-ranked valid interior crop. | One source candidate for each retained region |
| Candidate selection | The first CHORD pass gives candidate descriptors for the appearance/detail ranking. The clean selector combines the ten terms in supplemental Eq. (S2) and applies all three replacement gates of Eq. (S3). | Selected rectified source for each material |
| Label field | Layout candidates are scored with the observed seeds, the data term and the boundary penalty. LaMa output supplies low-weight context. | Label maps and material weights |
| Final material and extension | After selection, a corrected uniform crop or a stitched textured crop enters a second CHORD pass. The source footprint sets the repeat period. Scale-aware minimum-cut quilting extends textured fields; translated samples extend low-texture fields. Normals are decoded and renormalized on composition. | Four co-registered channels, per-face footprint periods, Unity package |

The paper evaluates four real rooms and eleven Structured3D rooms. [Evaluation](../experiments/results/README.md)
