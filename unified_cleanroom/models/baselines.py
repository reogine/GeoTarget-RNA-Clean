"""Offline Stage 1 literature and domain baseline models."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import yaml

from unified_cleanroom.config import (
    DEEPEXOMIR_CFG_PATH,
    DEEPEXOMIR_CKPT_PATH,
    DEEPEXOMIR_DIR,
    MIRBENCH_CNN_KERAS_PATH,
    MIRBENCH_PKG_DIR,
    MIRBIND2_CKPT_PATH,
    MIRBIND2_CODE_DIR,
)
from unified_cleanroom.data.features import (
    classify_seed_type,
    compute_rnaduplex_energy,
    normalize_rna,
)
from unified_cleanroom.eval.metrics import apply_bayes_shift


def _load_module_from_path(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def predict_canonical_seed_baseline(
    train_targets: np.ndarray,
    train_mirnas: np.ndarray,
    train_labels: np.ndarray,
    eval_targets: np.ndarray,
    eval_mirnas: np.ndarray,
    log_shift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated Bartel 5-tier seed hierarchy baseline mapped to [0, 1]."""
    tr_tiers = [classify_seed_type(t, m) for t, m in zip(train_targets, train_mirnas)]
    tr_df = pd.DataFrame({"tier": tr_tiers, "y": np.asarray(train_labels, dtype=np.float64)})
    tier_rates = {}
    for tier, grp in tr_df.groupby("tier"):
        n_pos = float(grp["y"].sum())
        n_tot = float(len(grp))
        tier_rates[tier] = float(np.clip((n_pos + 1.0) / (n_tot + 2.0), 1e-6, 1.0 - 1e-6))

    eval_tiers = [classify_seed_type(t, m) for t, m in zip(eval_targets, eval_mirnas)]
    raw_probs = np.array([tier_rates.get(t, 0.5) for t in eval_tiers], dtype=np.float64)
    cal_probs = apply_bayes_shift(raw_probs, log_shift=log_shift)
    return raw_probs, cal_probs


def predict_viennarna_rnaduplex_baseline(
    train_duplex_energy: np.ndarray,
    train_labels: np.ndarray,
    eval_targets: np.ndarray,
    eval_mirnas: np.ndarray,
    log_shift: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ViennaRNA 2.7.2 RNA.duplexfold energy calibrated via 1D logistic regression + Bayes shift."""
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(np.asarray(train_duplex_energy, dtype=np.float64).reshape(-1, 1), np.asarray(train_labels, dtype=int))

    eval_energies = np.array(
        [compute_rnaduplex_energy(t, m) for t, m in zip(eval_targets, eval_mirnas)],
        dtype=np.float64,
    )
    raw_probs = lr.predict_proba(eval_energies.reshape(-1, 1))[:, 1].astype(np.float64)
    raw_probs = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
    cal_probs = apply_bayes_shift(raw_probs, log_shift=log_shift)
    return raw_probs, cal_probs, eval_energies


def predict_physics6d_xgb_baseline(
    x_train_6d: np.ndarray,
    y_train: np.ndarray,
    x_val_6d: np.ndarray,
    y_val: np.ndarray,
    x_eval_6d: np.ndarray,
    log_shift: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train XGBClassifier over the 6D sequence-only biophysical vector."""
    clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        early_stopping_rounds=25,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=8,
    )
    clf.fit(
        np.asarray(x_train_6d, dtype=np.float32),
        np.asarray(y_train, dtype=int),
        eval_set=[(np.asarray(x_val_6d, dtype=np.float32), np.asarray(y_val, dtype=int))],
        verbose=False,
    )
    raw_probs = clf.predict_proba(np.asarray(x_eval_6d, dtype=np.float32))[:, 1].astype(np.float64)
    raw_probs = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
    cal_probs = apply_bayes_shift(raw_probs, log_shift=log_shift)
    return raw_probs, cal_probs


def predict_mirbind2_offline(
    eval_targets: list[str] | np.ndarray,
    eval_mirnas: list[str] | np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Run genuine offline PyTorch inference for miRBind2 using 5'->3' DNA alphabet (U->T)."""
    models_mod = _load_module_from_path("mirbind2_models", MIRBIND2_CODE_DIR / "shared" / "models.py")
    constants_mod = _load_module_from_path("mirbind2_constants", MIRBIND2_CODE_DIR / "shared" / "constants.py")
    encoding_mod = _load_module_from_path("mirbind2_encoding", MIRBIND2_CODE_DIR / "shared" / "encoding.py")

    pair_to_index = constants_mod.get_pair_to_index()
    num_pairs = constants_mod.get_num_pairs()
    ckpt = torch.load(MIRBIND2_CKPT_PATH, map_location=device, weights_only=False)
    model_params = ckpt["model_params"]
    model = models_mod.get_model("pairwise_onehot", **model_params)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    mirna_len = int(model_params["mirna_length"])
    target_len = int(model_params["target_length"])
    n_rows = len(eval_targets)
    encoded_idx = np.zeros((n_rows, mirna_len, target_len), dtype=np.int64)

    for idx, (t_raw, m_raw) in enumerate(zip(eval_targets, eval_mirnas)):
        t_dna = str(t_raw).strip().upper().replace("U", "T")
        m_dna = str(m_raw).strip().upper().replace("U", "T")
        t_pad = encoding_mod.pad_or_trim(t_dna, target_len)
        m_pad = encoding_mod.pad_or_trim(m_dna, mirna_len)
        encoded_idx[idx] = encoding_mod.encode_complementarity(
            t_pad, m_pad, target_len, mirna_len, pair_to_index, num_pairs
        )

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            x_idx = torch.from_numpy(encoded_idx[start:start + batch_size]).to(device)
            x_oh = F.one_hot(x_idx, num_classes=num_pairs + 1).float()
            out = model(x_oh).squeeze(-1)
            preds.append(out.cpu().numpy())
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0)


def predict_mirbench_cnn_offline(
    eval_targets: list[str] | np.ndarray,
    eval_mirnas: list[str] | np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Run genuine offline TF/Keras inference for miRBenchCNN_Manakov_v7.keras."""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    builder_mod = _load_module_from_path("mirbench_cnn_builder", MIRBENCH_PKG_DIR / "mirbench_cnn_builder.py")
    encoder_mod = _load_module_from_path("mirbench_encoder", MIRBENCH_PKG_DIR / "encoder.py")

    df_in = pd.DataFrame(
        {
            "gene": [str(t).strip().upper() for t in eval_targets],
            "noncodingRNA": [str(m).strip().upper() for m in eval_mirnas],
        }
    )
    encoder = encoder_mod.miRBenchCNN_ManakovEncoder()
    x_mat = encoder(df_in, miRNA_col="noncodingRNA", gene_col="gene", tensor_dim=(50, 20, 1))
    with tf.device("/CPU:0"):
        model = builder_mod.load_mirbenchcnn_model(str(MIRBENCH_CNN_KERAS_PATH))
        probs = model.predict(x_mat, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float64)
    return np.clip(probs, 0.0, 1.0)


def predict_deepexomir_v19_offline(
    eval_targets: list[str] | np.ndarray,
    eval_mirnas: list[str] | np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, dict]:
    """Run genuine offline PyTorch inference for DeepExoMir v19 in zero-backbone/zero-struct mode.

    multimolecule/rinalmo-giga weights are absent from ~/.cache/huggingface/hub/, so
    backbone embeddings and 33D struct features are passed as zeros identically to
    DeepExoMir/scripts/evaluate_mirbench.py:predict_batch.
    """
    deepexomir_str = str(DEEPEXOMIR_DIR)
    if deepexomir_str not in sys.path:
        sys.path.insert(0, deepexomir_str)
    from deepexomir.model.deepexomir_v8 import DeepExoMirModelV8

    with open(DEEPEXOMIR_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = DeepExoMirModelV8(cfg, load_backbone=False, precomputed_embeddings=True)
    ckpt = torch.load(DEEPEXOMIR_CKPT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    max_m = model.max_mirna_len
    max_t = model.max_target_len
    embed_dim = model.backbone_embed_dim
    struct_dim = model.struct_mlp.in_dim

    mir_rna = [normalize_rna(m) for m in eval_mirnas]
    tgt_rna = [normalize_rna(t) for t in eval_targets]
    n_rows = len(tgt_rna)
    preds: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            b_mir = mir_rna[start:end]
            b_tgt = tgt_rna[start:end]
            bsz = len(b_mir)

            mirna_pt = torch.zeros(bsz, max_m, embed_dim, device=device)
            target_pt = torch.zeros(bsz, max_t, embed_dim, device=device)
            mirna_mask = torch.ones(bsz, max_m, dtype=torch.bool, device=device)
            target_mask = torch.ones(bsz, max_t, dtype=torch.bool, device=device)
            for i, (m_s, t_s) in enumerate(zip(b_mir, b_tgt)):
                mirna_mask[i, :min(len(m_s), max_m)] = False
                target_mask[i, :min(len(t_s), max_t)] = False

            mirna_pooled = torch.zeros(bsz, embed_dim, device=device)
            target_pooled = torch.zeros(bsz, embed_dim, device=device)
            struct_feat = torch.zeros(bsz, struct_dim, device=device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(
                    mirna_seqs=b_mir,
                    target_seqs=b_tgt,
                    struct_features=struct_feat,
                    mirna_pertoken_emb=mirna_pt,
                    mirna_pertoken_mask=~mirna_mask,
                    target_pertoken_emb=target_pt,
                    target_pertoken_mask=~target_mask,
                    mirna_pooled_emb=mirna_pooled,
                    target_pooled_emb=target_pooled,
                )
                probs = torch.softmax(out["logits"].float(), dim=-1)[:, 1].cpu().numpy()
            preds.append(probs)

    meta = {
        "mode": "zero_backbone_zero_struct",
        "reason": "multimolecule/rinalmo-giga weights absent from ~/.cache/huggingface/hub/",
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0), meta
