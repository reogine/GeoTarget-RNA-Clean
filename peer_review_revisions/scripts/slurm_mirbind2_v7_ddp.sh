#!/bin/bash
#SBATCH --job-name=gt_mb2_ddp
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --partition=compute
#SBATCH --qos=low-cpu
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=peer_review_revisions/logs/mirbind2_v7_ddp_%j.out
#SBATCH --error=peer_review_revisions/logs/mirbind2_v7_ddp_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((29600 + (SLURM_JOB_ID % 1000)))
export MASTER_ADDR MASTER_PORT
export TORCH_THREADS=16
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

srun /usr/bin/apptainer exec --bind $HOME,/srv/software pytorch.sif bash -c \
  "unset PYTHONPATH PYTHONUSERBASE && ${GEOTARGET_ROOT:-.}/GeneExpression_Repression_Experiment/.venv/bin/python -u mirbench_scale_experiment/train_mirbind2_v7_ddp.py"
