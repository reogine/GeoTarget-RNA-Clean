#!/bin/bash
#SBATCH --job-name=gt_scanmir
#SBATCH --account=fms_data-1vcth8r1xcm-low-cpu
#SBATCH --partition=compute
#SBATCH --qos=low-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=peer_review_revisions/logs/scanmir_%j.out
#SBATCH --error=peer_review_revisions/logs/scanmir_%j.err

set -euo pipefail
cd ${GEOTARGET_ROOT:-.}
source peer_review_revisions/scripts/r_env.sh
export SCANMIR_CORES=16
Rscript peer_review_revisions/scripts/run_scanmir.R
