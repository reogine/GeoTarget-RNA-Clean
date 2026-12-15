#!/bin/bash
#SBATCH -J geotarget_s1_eval
#SBATCH --partition=gpu
#SBATCH --account=fms_data-1vcth8r1xcm-default-gpu
#SBATCH --qos=default-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=unified_cleanroom/logs/slurm_s1_eval_%j.out
#SBATCH --error=unified_cleanroom/logs/slurm_s1_eval_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

/usr/bin/python3.12 unified_cleanroom/scripts/run_stage1_eval.py
/usr/bin/python3.12 unified_cleanroom/verify_unified_pipeline.py --stage 1
