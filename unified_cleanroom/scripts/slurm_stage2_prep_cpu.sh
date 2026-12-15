#!/bin/bash
#SBATCH -J gt_s2_prep
#SBATCH --partition=compute
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=unified_cleanroom/logs/slurm_s2_prep_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s2_prep_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage2_distributed.py --mode prep
