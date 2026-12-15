#!/bin/bash
#SBATCH --job-name=gt_mb2_cpu
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --partition=compute
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=56
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=peer_review_revisions/logs/mirbind2_v7_cpu_%j.out
#SBATCH --error=peer_review_revisions/logs/mirbind2_v7_cpu_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
/usr/bin/apptainer exec --bind $HOME,/srv/software pytorch.sif bash -c \
  "unset PYTHONPATH PYTHONUSERBASE && ${GEOTARGET_ROOT:-.}/GeneExpression_Repression_Experiment/.venv/bin/python -u mirbench_scale_experiment/train_mirbind2_v7.py"
