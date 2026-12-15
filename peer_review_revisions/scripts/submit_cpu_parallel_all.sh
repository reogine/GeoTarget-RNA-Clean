#!/usr/bin/env bash
set -euo pipefail
ROOT=${GEOTARGET_ROOT:-.}
PY=${ROOT}/GeneExpression_Repression_Experiment/.venv/bin/python

# 1. 4-Dataset miRBench v7 Evaluation
sbatch --job-name=gt_mb_ev4 --account=fms_data-1vcth8r1xcm-low-cpu --partition=compute --qos=low-cpu \
  --cpus-per-task=48 --mem=64G --time=01:30:00 \
  --output=${ROOT}/peer_review_revisions/logs/ev4_%j.out --error=${ROOT}/peer_review_revisions/logs/ev4_%j.err \
  --wrap="export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48; /usr/bin/apptainer exec --bind $HOME ${ROOT}/pytorch.sif bash -c 'unset PYTHONUSERBASE && ${PY} ${ROOT}/mirbench_scale_experiment/eval_all_4_mirbench_sets.py'"

# 2. 6-way Sharded Stage-2 Aggregator Ablations
sbatch --job-name=gt_pr_abl --account=fms_data-1vcth8r1xcm-low-cpu --partition=compute --qos=low-cpu \
  --array=0-5 --cpus-per-task=48 --mem=48G --time=02:00:00 \
  --output=${ROOT}/peer_review_revisions/logs/abl_%A_%a.out --error=${ROOT}/peer_review_revisions/logs/abl_%A_%a.err \
  --wrap="export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48; /usr/bin/apptainer exec --bind $HOME ${ROOT}/pytorch.sif bash -c 'unset PYTHONUSERBASE && ${PY} ${ROOT}/peer_review_revisions/scripts/run_stage2_ablations_and_hek293.py --task ablation_\${SLURM_ARRAY_TASK_ID}'"

# 3. 3,000-nt Coverage + 12 HEK293FT (GSE140218) Benchmark
sbatch --job-name=gt_pr_hek --account=fms_data-1vcth8r1xcm-low-cpu --partition=compute --qos=low-cpu \
  --cpus-per-task=48 --mem=48G --time=01:30:00 \
  --output=${ROOT}/peer_review_revisions/logs/hek_%j.out --error=${ROOT}/peer_review_revisions/logs/hek_%j.err \
  --wrap="export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48; /usr/bin/apptainer exec --bind $HOME ${ROOT}/pytorch.sif bash -c 'unset PYTHONUSERBASE && ${PY} ${ROOT}/peer_review_revisions/scripts/run_stage2_ablations_and_hek293.py --task 3000nt_hek293'"

# 4. Params/Latency + Zero-Test-Seed Stage-1 -> Stage-2 Control
sbatch --job-name=gt_pr_zs1 --account=fms_data-1vcth8r1xcm-low-cpu --partition=compute --qos=low-cpu \
  --cpus-per-task=48 --mem=64G --time=02:00:00 \
  --output=${ROOT}/peer_review_revisions/logs/zs1_%j.out --error=${ROOT}/peer_review_revisions/logs/zs1_%j.err \
  --wrap="export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48; /usr/bin/apptainer exec --bind $HOME ${ROOT}/pytorch.sif bash -c 'unset PYTHONUSERBASE && ${PY} ${ROOT}/peer_review_revisions/scripts/run_stage1_controls_and_zero_seed_s2.py'"
