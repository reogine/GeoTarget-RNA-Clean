#!/bin/bash
#SBATCH -J geotarget_s1_i1
#SBATCH --partition=gpu
#SBATCH --account=fms_data-1vcth8r1xcm-default-gpu
#SBATCH --qos=intr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --output=unified_cleanroom/logs/slurm_s1_i1_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s1_i1_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

/usr/bin/apptainer exec --nv --bind $HOME pytorch.sif \
    bash -c "unset PYTHONUSERBASE && export PYTHONPATH=. && python3 -u -c \"import torch; assert torch.cuda.is_available(), 'GPU required'; print('GPU:', torch.cuda.get_device_name(0))\" && python3 -u unified_cleanroom/scripts/run_stage1_train.py --nograph-seeds 42,43 --duplex-only"
