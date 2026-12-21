#!/bin/bash
# Run on the MAC: copy finished runs (logs, metrics, checkpoints) back from TRUBA into runs/.
set -euo pipefail                                   # stop at the first error
source "$(dirname "$0")/config.sh"                  # shared settings
cd "$(dirname "$0")/../.."                          # the project folder
mkdir -p runs                                       # local runs folder (ignored by git)
rsync -av "${TRUBA_USER}@${TRUBA_HOST}:${RUNS}/" runs/   # bring everything new home
