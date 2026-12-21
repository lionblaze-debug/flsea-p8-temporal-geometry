#!/usr/bin/env bash

export ARC_DEPTH_ROOT="$HOME/project/ARC-Depth"
export ARC_DEPTH_DATA="$HOME/project/datasets/FLSea"
export PATH="$ARC_DEPTH_ROOT/venv/bin:$PATH"
export PYTHONPATH="$ARC_DEPTH_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$ARC_DEPTH_ROOT/.matplotlib"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

mkdir -p "$MPLCONFIGDIR"
CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$MPLCONFIGDIR"
