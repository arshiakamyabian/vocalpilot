#!/bin/bash
# Build the container. TRUBA rule: NOT on arf-ui. First open an interactive job on a compute node:
#   srun -p debug -C barbun -N 1 -n 1 -c 20 -A $TRUBA_USER -J build --time=1:00:00 --pty /usr/bin/bash -i
# then, inside that session:
#   bash ~/vocalpilot/scripts/truba/build_container.sh
set -euo pipefail                                   # stop at the first error
source "$(dirname "$0")/config.sh"                  # shared settings
mkdir -p "$(dirname "$CONTAINER")"                  # ~/containers
cd "$(dirname "$CONTAINER")"                        # build there
apptainer build --fakeroot "$CONTAINER" "$PROJECT/scripts/truba/vocalpilot.def"   # recipe -> one .sif file
apptainer exec "$CONTAINER" python -c "import torch, dasp_pytorch, pedalboard, transformers; print('container OK, torch', torch.__version__)"
# If --fakeroot is refused: follow the "Kopyala - Aç - Yaz - Kapat" steps on docs.truba.gov.tr (Python page),
# installing the same packages as in vocalpilot.def.
