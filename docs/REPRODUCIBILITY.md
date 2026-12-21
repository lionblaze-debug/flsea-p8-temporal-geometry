# Reproducibility Notes

## 1. Environment

Install:

```bash
python -m pip install -r requirements.txt
```

Set project and dataset roots using `configs/paths.env.example`.
The cluster scripts retain historical Slurm account names and
`$HOME/project/ARC-Depth` assumptions. Change `--account`, partition,
and root paths for a new cluster.

## 2. Required External Assets

1. FLSea images, depth, and calibration.
2. Fold manifests under `manifests_protocols/folds/`.
3. Sparse geometry cache at
   `sparse_anchors/P8_TEMPORAL_TRACKS_FIXED`.
4. HUPF initialization checkpoints for the desired folds and seeds.

Cache builders are included:

```text
scripts/build_temporal_tracks.py
scripts/build_stereo_visibility_masks.py
scripts/build_stereo_support_boundary_probe.py
```

## 3. Training Entries

HUPF initialization:

```bash
bash scripts/run_fourfold_hupf_learn.sh
```

Fixed P8:

```bash
export P8_CACHE=/path/to/P8_TEMPORAL_TRACKS_FIXED
export P8_OUT=/path/to/P8_runs
bash scripts/run_p8_temporal_hpc.sh
```

AGDD+grad examples:

```bash
bash scripts/agdd_grad_common_hupf15_hpc.sbatch
bash scripts/run_agdd_grad_common_f2_hupf15_seeds_hpc.sh
```

The exact archived parameters are in `configs/`.

## 4. Evaluation And Diagnostics

```text
scripts/eval_p1.py
scripts/diagnose_depth_geometry.py
scripts/audit_p8_module_gradient_conflict.py
scripts/evaluate_p8_seed_ensemble.py
scripts/summarize_fixed_p8_multiseed.py
```

## 5. Checkpoints

Checkpoints are not included. Historical Fixed P8 layout:

```text
runs/P8_TEMPORAL_TRACKS_FIXED/fold<k>/p8_temporal/best.pt
```

Seed14/seed15 and the special fold1/seed13 layout are handled by
`scripts/summarize_fixed_p8_multiseed.py` and
`scripts/run_p8_seed_ensemble_eval.sh`.

