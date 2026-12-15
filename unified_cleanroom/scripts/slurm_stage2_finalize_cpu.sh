#!/bin/bash
#SBATCH -J gt_s2_final
#SBATCH --partition=compute
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=56
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=unified_cleanroom/logs/slurm_s2_final_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s2_final_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=56
export MKL_NUM_THREADS=56
export PYTHONUNBUFFERED=1

/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage2_distributed.py \
    --mode finalize \
    --n-train-shards 6 \
    --n-test-shards 5 \
    --num-workers 56 \
    --epochs 20 \
    --batch-size 512 \
    --n-boot 2000 \
    --seeds 42,43,44

/usr/bin/python3.12 -u unified_cleanroom/verify_unified_pipeline.py --stage all
