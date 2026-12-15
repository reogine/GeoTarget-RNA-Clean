#!/bin/bash
#SBATCH --job-name=gt_r3_dcpu
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --partition=compute
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=56
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=peer_review_revisions/logs/stage2_r3_diag_cpu_%j.out
#SBATCH --error=peer_review_revisions/logs/stage2_r3_diag_cpu_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}
export OMP_NUM_THREADS=48
export MKL_NUM_THREADS=48
/usr/bin/apptainer exec --bind $HOME,/srv/software pytorch.sif bash -c \
  "unset PYTHONPATH PYTHONUSERBASE && ${GEOTARGET_ROOT:-.}/GeneExpression_Repression_Experiment/.venv/bin/python -u peer_review_revisions/scripts/run_stage2_round3_diagnostics.py"
