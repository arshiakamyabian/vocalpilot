#!/bin/bash
# Run on the MAC (with the TRUBA OpenVPN connected): copy the code to TRUBA. Data and audio stay behind.
set -euo pipefail                                   # stop at the first error
source "$(dirname "$0")/config.sh"                  # shared settings
cd "$(dirname "$0")/../.."                          # the project folder
rsync -av --delete \
    --exclude ".venv" --exclude "data" --exclude "web_runs" --exclude "samples" --exclude "runs" \
    --exclude "__pycache__" --exclude ".pytest_cache" --exclude "*.docx" \
    ./ "${TRUBA_USER}@${TRUBA_HOST}:${PROJECT}/"     # mirror the code (only changed files travel)
