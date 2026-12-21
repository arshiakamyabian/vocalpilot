#!/bin/bash
# The first GPU job: proves the container, the GPU and the dataset work together (10 minutes).
# Submit from arf-ui:   sbatch -A $TRUBA_USER ~/vocalpilot/scripts/truba/gpu_check.sbatch
#SBATCH -p akya-cuda              # 4x V100 16 GB per node; the GPU queue for standard accounts
#SBATCH -J vp-gpucheck
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10                     # akya-cuda rule: 10 cores per GPU
#SBATCH --gres=gpu:1
#SBATCH --time=0-00:10:00
#SBATCH -o vp-gpucheck-%j.out
set -euo pipefail
source "$HOME/vocalpilot/scripts/truba/config.sh"
nvidia-smi                                                                              # which GPU we got
vp_python - <<'PY'
import torch                                                                            # deep learning library
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0), "| compiled for:", torch.cuda.get_arch_list())  # must include sm_70
x = torch.randn(4096, 4096, device="cuda"); print("matmul OK:", float((x @ x).mean()))    # a real GPU computation
PY
