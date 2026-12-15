#!/bin/bash
#SBATCH --job-name=gt_tab8b
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --partition=compute
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=56
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=peer_review_revisions/logs/table8b_balanced_%j.out
#SBATCH --error=peer_review_revisions/logs/table8b_balanced_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
/usr/bin/apptainer exec --bind $HOME,/srv/software pytorch.sif bash -c \
  "unset PYTHONUSERBASE && ${GEOTARGET_ROOT:-.}/GeneExpression_Repression_Experiment/.venv/bin/python -u mirbench_scale_experiment/eval_table8b_balanced.py"
