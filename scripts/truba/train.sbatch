#!/bin/bash
# One training run on one V100. The training code itself is YOUR TURN (vocalpilot/training/train.py).
# Submit:  sbatch -A $TRUBA_USER ~/vocalpilot/scripts/truba/train.sbatch configs/e2_frozen.json
# Three seeds of the same experiment at once:  sbatch --array=0-2 -A $TRUBA_USER ... (seed = array index)
#SBATCH -p akya-cuda
#SBATCH -J vp-train
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10                     # 10 cores per GPU (akya-cuda rule); also feeds the data loader workers
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00         # 1 day; the queue maximum is 3 days
#SBATCH -o vp-train-%A_%a.out
set -euo pipefail
source "$HOME/vocalpilot/scripts/truba/config.sh"
CONFIG="${1:?give a config file, e.g. configs/e2_frozen.json}"   # which experiment
SEED="${SLURM_ARRAY_TASK_ID:-0}"                                  # which seed
OUT="$RUNS/$(basename "$CONFIG" .json)/seed${SEED}"               # where results go (persistent home)
mkdir -p "$OUT"
# Copy the dataset to the node's own NVMe disk (/tmp, 1.4 TB on akya-cuda): much faster reading than shared disk.
tar -xf "$DATA_ARCHIVE/musdb18hq.tar" -C /tmp
trap 'rm -rf /tmp/musdb18hq' EXIT                                 # clean the node when the job ends
vp_python -m vocalpilot.training.train --config "$CONFIG" --data /tmp/musdb18hq --out "$OUT" --seed "$SEED"
