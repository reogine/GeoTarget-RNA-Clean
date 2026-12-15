#!/bin/bash
#SBATCH --job-name=gt_r3_diag
#SBATCH --account=fms_data-1vcth8r1xcm-low-gpu
#SBATCH --partition=gpu
#SBATCH --qos=low-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=peer_review_revisions/logs/stage2_r3_diag_%j.out
#SBATCH --error=peer_review_revisions/logs/stage2_r3_diag_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}
/usr/bin/apptainer exec --nv --bind $HOME,/srv/software pytorch.sif bash -c \
  "unset PYTHONUSERBASE && ${GEOTARGET_ROOT:-.}/GeneExpression_Repression_Experiment/.venv/bin/python -u peer_review_revisions/scripts/run_stage2_round3_diagnostics.py"
