#!/bin/bash
#SBATCH --job-name=gt_mb2_v7
#SBATCH --account=fms_data-1vcth8r1xcm-default-gpu
#SBATCH --partition=gpu
#SBATCH --qos=default-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=peer_review_revisions/logs/mirbind2_v7_%j.out
#SBATCH --error=peer_review_revisions/logs/mirbind2_v7_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}
/usr/bin/apptainer exec --nv --bind $HOME,/srv/software pytorch.sif bash -c \
  "unset PYTHONUSERBASE && ${GEOTARGET_ROOT:-.}/GeneExpression_Repression_Experiment/.venv/bin/python -u mirbench_scale_experiment/train_mirbind2_v7.py"
