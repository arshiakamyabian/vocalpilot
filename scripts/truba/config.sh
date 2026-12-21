#!/bin/bash
# VocalPilot on TRUBA: shared settings. Every other script loads this file first.
# EDIT the first line once you have your TRUBA user name.

TRUBA_USER="${TRUBA_USER:-YOUR_TRUBA_USERNAME}"        # your TRUBA user name (also the Slurm account, -A)
TRUBA_HOST="${TRUBA_HOST:-172.16.6.11}"                # arf-ui1 (only reachable with the TRUBA OpenVPN on)

PROJECT="/arf/home/${TRUBA_USER}/vocalpilot"            # the code (copied from the Mac with sync_to_truba.sh)
CONTAINER="/arf/home/${TRUBA_USER}/containers/vocalpilot.sif"  # all Python packages in ONE file (TRUBA rule:
                                                         # no conda/pip installs on /arf, they create too many files)
SCRATCH="/arf/scratch/${TRUBA_USER}/vocalpilot"         # fast work space. WARNING: auto-deleted after 30 days
DATA_ARCHIVE="/arf/home/${TRUBA_USER}/vocalpilot-data"  # the built dataset as one .tar (home is not auto-deleted)
RUNS="${PROJECT}/runs"                                  # checkpoints + logs of every training run
export HF_HOME="/arf/home/${TRUBA_USER}/hf-cache"       # pretrained models (CLAP, MERT) are cached here

# Run a Python command inside the container. --nv gives the container the GPU; --bind makes the folders visible.
vp_python() {
    apptainer exec --nv \
        --bind "/arf/home/${TRUBA_USER},/arf/scratch/${TRUBA_USER},/tmp" \
        --env "HF_HOME=${HF_HOME},PYTHONPATH=${PROJECT}" \
        --pwd "${PROJECT}" \
        "${CONTAINER}" python "$@"
}
