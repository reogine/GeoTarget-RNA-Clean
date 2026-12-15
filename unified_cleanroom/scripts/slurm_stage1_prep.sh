#!/bin/bash
#SBATCH -J geotarget_s1_prep
#SBATCH --partition=compute
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=unified_cleanroom/logs/slurm_s1_prep_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s1_prep_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

/usr/bin/apptainer exec --bind $HOME pytorch.sif \
    bash -c "unset PYTHONUSERBASE && export PYTHONPATH=. && python3 -u unified_cleanroom/scripts/prepare_stage1_data.py --flat-cache"
