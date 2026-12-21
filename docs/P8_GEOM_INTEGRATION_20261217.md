# P8 Aspect-Ratio / Camera-Model Integration

## Code Added

- `arc_depth/p1_data.py`
  - `build_undistort_maps`
  - optional undistortion for RGB and evaluation depth
- `scripts/train_p1.py`
  - `--undistort-input`
  - undistortion maps passed to train and validation datasets
- `scripts/eval_p1.py`
  - `--undistort-input`
- `scripts/diagnose_depth_geometry.py`
  - `--undistort-input`
- `scripts/run_p8_temporal_hpc.sh`
  - `P8_HEIGHT`, `P8_WIDTH`, `P8_UNDISTORT`

Undistortion keeps the scaled original pinhole K as the new camera matrix.
P10B/E0 sparse points were produced on undistorted images and therefore remain
in the same ideal-pixel convention. GT depth is undistorted only for the
matched evaluation protocol.

## Gate 0: Smoke

Job `5169937` completed at `640x360`, `k=1`, `--undistort-input` for four update
steps. `eval_p1.py` and `diagnose_depth_geometry.py` both ran on two frames with
the same undistortion protocol.

## Gate 1: Equal-Aspect Pinhole Control

Protocol:

```text
resolution      640x360 (original 16:9 aspect)
undistortion    disabled (matched raw pinhole control)
cache           sparse_anchors/P8_TEMPORAL_TRACKS_FIXED
epochs          12
batch size      4
k               1
seed            same per-fold schedule as Fixed P8
output          runs/P8_ASPECT_640x360_PINHOLE
```

Jobs:

```text
fold0 gpu partition 5169945 (running)
fold1 gpu partition 5169946 (running)
fold2 gpu partition 5169974 (queued behind account node limit)
fold3 gpu partition 5169975 (queued behind account node limit)
```

The first two folds are running at about 180 training steps in under two
minutes. The remaining folds are queued on the same partition and will start
as soon as the account's two-node limit frees.

## Gate 2: Undistorted Camera-Model Control

Gate 1 completed. Alone, `640x360` pinhole regressed test AbsRel on 4/4 folds
(mean `0.18179` vs Fixed P8 `0.16748`). Gate 2 is therefore the controlled
test of whether the missing radtan camera model explains that regression.

```text
resolution      640x360
undistortion    enabled
cache           sparse_anchors/P8_TEMPORAL_TRACKS_FIXED
epochs          12
output          runs/P8_ASPECT_640x360_UNDISTORT
```

Jobs:

```text
fold0 gpu partition 5175471 (running)
fold1 gpu partition 5175472 (running)
fold2 gpu partition 5175473 (queued)
fold3 gpu partition 5175474 (queued)
```

Final Gate 2 result:

```text
640x360 undistort test AbsRel    0.17004
640x360 pinhole test AbsRel      0.18179
Fixed P8 640x320 test AbsRel     0.16748
```

Undistortion recovered most of the pure 640x360 regression
(`-0.01175` vs pinhole) and improved fold1/fold2, but the final mean remains
`+0.00256` worse than Fixed P8 and only 2/4 folds beat Fixed P8. Therefore do
not expand to 960x540; keep Fixed P8 640x320 + E0 range calibration.

The offline stereo-depth projection audit favored radtan in all four folds.
The temporal self-supervised path still needs the full retrain because PoseNet,
depth parameters, and sparse supervision all interact with the coordinate
system.
