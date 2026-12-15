#!/bin/bash
#SBATCH -J geotarget_s2_utr
#SBATCH --partition=gpu
#SBATCH --account=fms_data-1vcth8r1xcm-default-gpu
#SBATCH --qos=default-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=unified_cleanroom/logs/slurm_s2_utr_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s2_utr_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/usr/bin/python3.12 -u -c "import torch, RNA; assert torch.cuda.is_available(), 'CUDA GPU required'; print('GPU:', torch.cuda.get_device_name(0), 'RNA:', RNA.__version__)"
/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage2_pipeline.py --epochs 20 --batch-size 512 --num-workers 64 --n-boot 2000 --seeds 42,43,44
/usr/bin/python3.12 -u unified_cleanroom/verify_unified_pipeline.py --stage all
