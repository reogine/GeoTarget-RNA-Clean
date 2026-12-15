#!/bin/bash
#SBATCH -J gt_s2_shards
#SBATCH --partition=compute
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --qos=low-cpu
#SBATCH --array=0-11%12
#SBATCH --cpus-per-task=56
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=unified_cleanroom/logs/slurm_s2_shard_%A_%a.out
#SBATCH --error=unified_cleanroom/logs/slurm_s2_shard_%A_%a.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage2_distributed.py \
    --mode shard \
    --shard-id "${SLURM_ARRAY_TASK_ID}" \
    --n-train-shards 6 \
    --n-test-shards 5 \
    --num-workers 56
