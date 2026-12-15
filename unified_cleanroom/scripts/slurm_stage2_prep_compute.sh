#!/bin/bash
#SBATCH -J geotarget_s2_prep
#SBATCH --partition=compute
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=56
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=unified_cleanroom/logs/slurm_s2_prep_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s2_prep_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage2_pipeline.py --vienna-only --num-workers "${SLURM_CPUS_PER_TASK:-56}"
