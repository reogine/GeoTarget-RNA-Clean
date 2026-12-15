#!/bin/bash
#SBATCH -J geotarget_s1_eval_cpu
#SBATCH --partition=compute
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --output=unified_cleanroom/logs/slurm_s1_eval_cpu_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s1_eval_cpu_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32

/usr/bin/python3.12 -u unified_cleanroom/scripts/run_stage1_eval.py
/usr/bin/python3.12 -u unified_cleanroom/verify_unified_pipeline.py --stage 1
