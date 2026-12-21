#!/bin/bash
# Download MUSDB18-HQ (22.7 GB) + build the dataset + save it as one .tar in home (scratch is wiped after 30 days).
# Submit from arf-ui:   sbatch -A $TRUBA_USER ~/vocalpilot/scripts/truba/data.sbatch
# FIRST check that compute nodes can reach the internet (see docs/TRUBA.md, step 6). If not, run the download
# line by hand on arf-ui and submit this job again: it skips the download when the zip is complete.
#SBATCH -p barbun                 # CPU queue (no GPU needed); minimum 20 cores there
#SBATCH -J vp-data
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --time=0-06:00:00
#SBATCH -o vp-data-%j.out          # log file (%j = job number)
set -euo pipefail
source "$HOME/vocalpilot/scripts/truba/config.sh"
mkdir -p "$SCRATCH/data" "$DATA_ARCHIVE"
vp_python -m vocalpilot.data.download musdb18hq --root "$SCRATCH/data" --delete-zip   # zip -> vocal stems
vp_python -m vocalpilot.data.build musdb18hq --root "$SCRATCH/data"                    # stems -> pairs + manifest
tar -cf "$DATA_ARCHIVE/musdb18hq.tar" -C "$SCRATCH/data/datasets" musdb18hq           # one file, safe in home
cat "$SCRATCH/data/datasets/musdb18hq/dataset.json"                                     # summary into the log
