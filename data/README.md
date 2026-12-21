# External Data Layout

The repository does not redistribute FLSea or generated artifacts.

Expected external locations:

```text
FLSea/
  calibration/
    dive1_2025_recalc.yaml
  <scene>/
    imgs/
      LFT/
      RGT/
    depth/
    depth_right/        # or the project-specific right-depth layout

manifests_protocols/
  folds/
    fold0..fold3/
      train_triplets.jsonl
      val_eval.jsonl
      test_eval.jsonl

sparse_anchors/
  P8_TEMPORAL_TRACKS_FIXED/
    <scene>/
      *.npz
```

Manifest records contain relative image, depth, and temporal-source
paths. GT depth must remain excluded from training losses and used only
for offline labels, checkpoint diagnostics, and final evaluation.

The exact preprocessing and manifest fields are defined in
`scripts/build_temporal_tracks.py`, `scripts/build_stereo_visibility_masks.py`,
and `arc_depth/p1_data.py`.

