#!/bin/bash
#SBATCH -J geotarget_s2_gpu
#SBATCH --partition=gpu
#SBATCH --account=fms_data-1vcth8r1xcm-default-gpu
#SBATCH --qos=intr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:59:00
#SBATCH --output=unified_cleanroom/logs/slurm_s2_gpu_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s2_gpu_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/usr/bin/python3.12 -u -c "import torch, RNA; assert torch.cuda.is_available(), 'CUDA GPU required'; print('GPU:', torch.cuda.get_device_name(0), 'RNA:', RNA.__version__)"
/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage2_pipeline.py --epochs 20 --batch-size 512 --num-workers 16 --n-boot 2000 --seeds 42,43,44
/usr/bin/python3.12 -u unified_cleanroom/verify_unified_pipeline.py --stage all
