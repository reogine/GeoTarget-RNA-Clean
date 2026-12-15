import os
"""Canonical paths, hyperparameters, and dynamic calibration helpers for unified_cleanroom."""
from __future__ import annotations

from pathlib import Path
import numpy as np

# Workspace & external resource roots
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UNIFIED_ROOT = Path(__file__).resolve().parent

# Legacy read-only data & cache sources
V26_DATASET_PATH = PROJECT_ROOT / "v26_massive_genomic_dataset.csv"
PROVENANCE_DIR = PROJECT_ROOT / "GeoTarget-RNA-reproduction-experiment" / "06_provenance"
V2_CACHE_DIR = PROJECT_ROOT / "GeoTarget-RNA-reproduction-experiment" / "v2_cache"
PROD_FEAT_DIR = PROJECT_ROOT / "GeoTarget-RNA-reproduction-experiment" / "03_regenerated_features" / "production_v1"
MIRBENCH_CACHE_PATH = V2_CACHE_DIR / "mirbench_v7_v2_eval_cache.pt"

MIRBENCH_RAW_DIR = Path(os.environ.get("MIRBENCH_V7_DIR", str(Path.home() / ".miRBench/datasets/20540907")))
MANAKOV_TSV_PATH = MIRBENCH_RAW_DIR / "AGO2_eCLIP_Manakov2022" / "leftout" / "dataset.tsv"
KLIMENTOVA_TSV_PATH = MIRBENCH_RAW_DIR / "AGO2_eCLIP_Klimentova2022" / "test" / "dataset.tsv"
KLIMENTOVA_LEGACY_PARQUET = PROJECT_ROOT / "ExternalBenchmarks" / "data" / "processed" / "klimentova_benchmark.parquet"

# Offline baseline checkpoints & code paths
MIRBIND2_CKPT_PATH = (
    PROJECT_ROOT / "GeneExpression_Repression_Experiment" / "external" / "miRBind_2.0"
    / "models" / "pairwise_onehot_model_20260105_200141.pt"
)
MIRBIND2_CODE_DIR = (
    PROJECT_ROOT / "GeneExpression_Repression_Experiment" / "external" / "miRBind_2.0"
    / "code" / "pairwise_binding_site_model"
)
MIRBENCH_CNN_KERAS_PATH = Path(
    os.environ.get("MIRBENCH_CNN_MODEL", str(Path.home() / ".miRBench/models/20612339/miRBenchCNN_Manakov/miRBenchCNN_Manakov_v7.keras"))
)
MIRBENCH_PKG_DIR = (
    PROJECT_ROOT / "ExternalBenchmarks" / "apptainer_python_packages_prob"
    / "lib" / "python3.10" / "site-packages" / "miRBench"
)
DEEPEXOMIR_DIR = PROJECT_ROOT / "Experimentation_Distillation" / "models" / "DeepExoMir"
DEEPEXOMIR_CKPT_PATH = DEEPEXOMIR_DIR / "checkpoints" / "v19" / "checkpoint_epoch034_val_auc_0.8521.pt"
DEEPEXOMIR_CFG_PATH = DEEPEXOMIR_DIR / "configs" / "model_config_v19.yaml"

# Unified outputs
OUTPUTS_DIR = UNIFIED_ROOT / "outputs"
STAGE1_DIR = OUTPUTS_DIR / "stage1"
STAGE1_CKPT_DIR = STAGE1_DIR / "checkpoints"
STAGE1_DATA_DIR = UNIFIED_ROOT / "data" / "artifacts"
STAGE1_SPLIT_MANIFEST = STAGE1_DIR / "stage1_split_manifest.json"

STAGE2_DIR = OUTPUTS_DIR / "stage2"
STAGE2_CKPT_DIR = STAGE2_DIR / "checkpoints"

# Stage 1 training schedule
STAGE1_SEEDS = [42, 43, 44, 45, 46]
STAGE1_EPOCHS = 4
STAGE1_BATCH_SIZE = 256
STAGE1_LR = 1.0e-3
STAGE1_ETA_MIN = 8.0e-5
STAGE1_WEIGHT_DECAY = 3.0e-4
STAGE1_EMA_DECAY = 0.996
STAGE1_DROPOUT = 0.25
BOOTSTRAP_RESAMPLES = 2000
TOST_MARGIN = 0.01


def compute_bayes_params(y_train: np.ndarray, pi_test: float = 0.5) -> tuple[float, float]:
    """Compute empirical training positive rate and Bayes prior-shift log-odds offset."""
    arr = np.asarray(y_train, dtype=np.float64)
    pi_train = float(np.mean(arr))
    pi_train_c = float(np.clip(pi_train, 1e-6, 1.0 - 1e-6))
    pi_test_c = float(np.clip(pi_test, 1e-6, 1.0 - 1e-6))
    logit_train = float(np.log(pi_train_c / (1.0 - pi_train_c)))
    logit_test = float(np.log(pi_test_c / (1.0 - pi_test_c)))
    return pi_train, logit_train - logit_test
