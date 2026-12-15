#!/usr/bin/env python3
"""Retrain exact official BioGeMT/miRBind_2.0 PairwiseOneHotCNN (147,249 params)
on our exact 2,173,137-row miRBench v7 Manakov2022 2D block-disjoint train split
(3,282-row disjoint val split), using official architecture & training hyperparameters:
- Input: 28 x 50 x (17+1) pairwise one-hot encoding (5'->3' DNA T alphabet)
- Architecture: PairwiseOneHotCNN(num_pairs=17, mirna_length=28, target_length=50,
  embedding_dim=8, dropout_rate=0.2, filter_sizes=[128, 64, 32], kernel_sizes=[6, 3, 3])
- Optimization: Adam(lr=0.001), BCELoss, batch_size=32, num_epochs=30,
  early stopping patience=5 on val_auprc (identical to official train.py).
Evaluates best checkpoint on all 4 miRBench v7 test sets side-by-side with
official v5-trained miRBind2, MB-NoGraph, and MB-DuplexOnly.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
import torch
import torch.nn as nn
from torch.optim import Adam

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import MIRBIND2_CKPT_PATH, MIRBIND2_CODE_DIR, STAGE1_CKPT_DIR, STAGE1_DATA_DIR, STAGE1_DIR
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import eval_flat_model, set_seed

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_DIR = EXP_DIR / "cache"
CKPT_DIR = EXP_DIR / "outputs" / "checkpoints"
OUT_DIR = EXP_DIR / "outputs"

MANAKOV_TRAIN_TSV = EXP_DIR / "data" / "Manakov2022_train.tsv"
MANAKOV_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_eCLIP_Manakov2022/test/dataset.tsv")
HEJRET_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_CLASH_Hejret2023/test/dataset.tsv")


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encode_pairwise_indices_vectorized(
    targets: list[str] | np.ndarray,
    mirnas: list[str] | np.ndarray,
    target_length: int = 50,
    mirna_length: int = 28,
    num_pairs: int = 17,
) -> np.ndarray:
    """Bit-for-bit identical vectorized equivalent of BioGeMT/miRBind_2.0 encode_complementarity."""
    n = len(targets)
    # Lookup ASCII -> {A:0, T/U:1, C:2, G:3, other:4}
    lut = np.full(256, 4, dtype=np.uint8)
    lut[ord("A")] = 0
    lut[ord("a")] = 0
    lut[ord("T")] = 1
    lut[ord("t")] = 1
    lut[ord("U")] = 1
    lut[ord("u")] = 1
    lut[ord("C")] = 2
    lut[ord("c")] = 2
    lut[ord("G")] = 3
    lut[ord("g")] = 3

    # Pair table: m_code in 0..3, t_code in 0..3 -> 4*m_code + t_code; else num_pairs (17)
    pair_lut = np.full((5, 5), num_pairs, dtype=np.uint8)
    for m_c in range(4):
        for t_c in range(4):
            pair_lut[m_c, t_c] = 4 * m_c + t_c

    m_mat = np.full((n, mirna_length), 4, dtype=np.uint8)
    t_mat = np.full((n, target_length), 4, dtype=np.uint8)
    for i, s in enumerate(mirnas):
        b = str(s).strip().encode("ascii", errors="replace")[:mirna_length]
        if b:
            m_mat[i, :len(b)] = lut[np.frombuffer(b, dtype=np.uint8)]
    for i, s in enumerate(targets):
        b = str(s).strip().encode("ascii", errors="replace")[:target_length]
        if b:
            t_mat[i, :len(b)] = lut[np.frombuffer(b, dtype=np.uint8)]

    out = np.empty((n, mirna_length, target_length), dtype=np.uint8)
    chunk = 100_000
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        out[s0:s1] = pair_lut[m_mat[s0:s1, :, None], t_mat[s0:s1, None, :]]
    return out


def verify_vectorized_encoder(
    targets: list[str],
    mirnas: list[str],
    enc_vec: np.ndarray,
    encoding_mod,
    constants_mod,
    n_check: int = 500,
) -> None:
    pair_to_index = constants_mod.get_pair_to_index()
    num_pairs = constants_mod.get_num_pairs()
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(targets), size=min(n_check, len(targets)), replace=False)
    for idx in idxs:
        t_dna = str(targets[idx]).strip().upper().replace("U", "T")
        m_dna = str(mirnas[idx]).strip().upper().replace("U", "T")
        t_pad = encoding_mod.pad_or_trim(t_dna, 50)
        m_pad = encoding_mod.pad_or_trim(m_dna, 28)
        ref = encoding_mod.encode_complementarity(t_pad, m_pad, 50, 28, pair_to_index, num_pairs)
        if not np.array_equal(ref, enc_vec[idx]):
            raise AssertionError(f"Mismatch at row {idx}: target={t_dna}, mirna={m_dna}")
    print(f"[VerifyEncoder] PASS: bit-for-bit identical to BioGeMT/miRBind_2.0 on {len(idxs)} random rows.", flush=True)


def evaluate_gpu_tensors(
    model: nn.Module,
    x_u8: torch.Tensor,
    y_f32: torch.Tensor,
    eye18: torch.Tensor,
    criterion: nn.Module,
    batch_size: int = 2048,
) -> tuple[float, float, float, np.ndarray]:
    model.eval()
    n = x_u8.shape[0]
    preds_list = []
    tot_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            bx = eye18[x_u8[s0:s1].long()]
            by = y_f32[s0:s1]
            out = model(bx).squeeze(-1)
            tot_loss += float(criterion(out, by).item())
            n_batches += 1
            preds_list.append(out.detach().cpu().numpy())
    preds = np.concatenate(preds_list).astype(np.float64)
    y_np = y_f32.detach().cpu().numpy().astype(np.float64)
    prec, rec, _ = precision_recall_curve(y_np, preds)
    auprc = float(auc(rec, prec))
    aps = float(average_precision_score(y_np, preds))
    return tot_loss / max(1, n_batches), auprc, aps, preds


def predict_pair_arrays(
    model: nn.Module,
    targets: list[str] | np.ndarray,
    mirnas: list[str] | np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    x_np = encode_pairwise_indices_vectorized(targets, mirnas, 50, 28, 17)
    eye18 = torch.eye(18, device=device, dtype=torch.float32)
    model.eval()
    preds = []
    n = len(targets)
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            bx_idx = torch.from_numpy(x_np[s0:s1]).to(device=device, dtype=torch.long)
            bx = eye18[bx_idx]
            out = model(bx).squeeze(-1)
            preds.append(out.cpu().numpy())
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0)


def _prep_flat(d: dict) -> dict:
    out = dict(d)
    out["t_tok"] = out["t_tok"].to(torch.long)
    out["m_tok"] = out["m_tok"].to(torch.long)
    out["stem_mask"] = out["stem_mask"].to(torch.float32)
    out["physics_6"] = out["physics_6"].to(torch.float32)
    out["physics_30_fixed"] = out["physics_30_fixed"].to(torch.float32)
    out["y"] = out["y"].to(torch.float32)
    return out


def main() -> None:
    t0 = time.monotonic()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[miRBind2-v7] Device={device} | Torch={torch.__version__}", flush=True)

    models_mod = _load_mod("mirbind2_models", MIRBIND2_CODE_DIR / "shared" / "models.py")
    constants_mod = _load_mod("mirbind2_constants", MIRBIND2_CODE_DIR / "shared" / "constants.py")
    encoding_mod = _load_mod("mirbind2_encoding", MIRBIND2_CODE_DIR / "shared" / "encoding.py")

    official_ckpt = torch.load(MIRBIND2_CKPT_PATH, map_location="cpu", weights_only=False)
    model_params = dict(official_ckpt["model_params"])
    print(f"[miRBind2-v7] Official model_params={model_params}", flush=True)
    assert model_params == {
        "num_pairs": 17,
        "mirna_length": 28,
        "target_length": 50,
        "embedding_dim": 8,
        "dropout_rate": 0.2,
        "filter_sizes": [128, 64, 32],
        "kernel_sizes": [6, 3, 3],
    }, f"Unexpected official model_params: {model_params}"

    # Load exact 2.17M train / 3,282 val split used for MB-NoGraph and MB-DuplexOnly
    needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
    tr_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy(dtype=np.int64)
    va_idx = needed[needed["split_role"].isin(["val", "val_disjoint"])]["orig_idx"].to_numpy(dtype=np.int64)
    assert len(tr_idx) == 2173137 and len(va_idx) == 3282, f"Unexpected split sizes: train={len(tr_idx)}, val={len(va_idx)}"
    print(f"[miRBind2-v7] Loading Manakov2022_train.tsv (train={len(tr_idx):,}, val={len(va_idx):,})...", flush=True)
    df_all = pd.read_csv(MANAKOV_TRAIN_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_tr = df_all.iloc[tr_idx].reset_index(drop=True)
    df_va = df_all.iloc[va_idx].reset_index(drop=True)
    tr_clusts = set(df_tr["gene_cluster_ID"].astype(str).str.strip().unique())
    del df_all

    tr_targets = df_tr["gene"].astype(str).tolist()
    tr_mirnas = df_tr["noncodingRNA"].astype(str).tolist()
    tr_y = df_tr["label"].to_numpy(dtype=np.float32)

    va_targets = df_va["gene"].astype(str).tolist()
    va_mirnas = df_va["noncodingRNA"].astype(str).tolist()
    va_y = df_va["label"].to_numpy(dtype=np.float32)

    t_enc = time.monotonic()
    x_tr_np = encode_pairwise_indices_vectorized(tr_targets, tr_mirnas, 50, 28, 17)
    x_va_np = encode_pairwise_indices_vectorized(va_targets, va_mirnas, 50, 28, 17)
    print(f"[miRBind2-v7] Vectorized encoding done in {time.monotonic()-t_enc:.1f}s (train={x_tr_np.nbytes/1e9:.2f} GB)", flush=True)
    verify_vectorized_encoder(tr_targets, tr_mirnas, x_tr_np, encoding_mod, constants_mod, n_check=500)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_save_path = CKPT_DIR / "mirbind2_v7_retrained_seed42.pt"
    hist_save_path = OUT_DIR / "mirbind2_v7_retrained_history.json"

    model = models_mod.get_model("pairwise_onehot", **model_params).to(device)
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(f"[miRBind2-v7] PairwiseOneHotCNN params: total={total_params:,}, trainable={trainable_params:,}", flush=True)

    # Exact official BioGeMT/miRBind_2.0 training hyperparameters
    batch_size = 32
    num_epochs = 30
    lr = 0.001
    patience = 5

    if ckpt_save_path.exists() and hist_save_path.exists():
        print(f"[miRBind2-v7] Reusing existing converged checkpoint {ckpt_save_path}", flush=True)
        history = json.loads(hist_save_path.read_text())
        saved = torch.load(ckpt_save_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
    else:
        x_tr_gpu = torch.from_numpy(x_tr_np).to(device)  # 3.04 GB on 80 GB A100
        y_tr_gpu = torch.from_numpy(tr_y).to(device)
        x_va_gpu = torch.from_numpy(x_va_np).to(device)
        y_va_gpu = torch.from_numpy(va_y).to(device)
        eye18 = torch.eye(18, device=device, dtype=torch.float32)

        optimizer = Adam(model.parameters(), lr=lr)
        criterion = nn.BCELoss()

        history = {
            "hyperparams": {
                "batch_size": batch_size,
                "num_epochs_max": num_epochs,
                "learning_rate": lr,
                "optimizer": "Adam",
                "loss": "BCELoss",
                "early_stopping_metric": "val_auprc",
                "patience": patience,
                "seed": 42,
                "n_train": int(len(tr_y)),
                "pi_train": float(tr_y.mean()),
                "n_val_disjoint": int(len(va_y)),
                "pi_val_disjoint": float(va_y.mean()),
                "total_params": total_params,
                "trainable_params": trainable_params,
            },
            "epochs": [],
        }

        best_val_auprc = -1.0
        best_epoch = -1
        patience_counter = 0
        n_tr = x_tr_gpu.shape[0]
        gen = torch.Generator(device=device)
        gen.manual_seed(42)

        for epoch in range(1, num_epochs + 1):
            t_ep = time.monotonic()
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            tot_loss = 0.0
            n_batches = 0
            for s0 in range(0, n_tr, batch_size):
                idx = perm[s0:s0 + batch_size]
                bx = eye18[x_tr_gpu[idx].long()]
                by = y_tr_gpu[idx]
                optimizer.zero_grad(set_to_none=True)
                out = model(bx).squeeze(-1)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                tot_loss += float(loss.item())
                n_batches += 1
                if epoch == 1 and n_batches in (2000, 10000):
                    dt = time.monotonic() - t_ep
                    est_ep = dt * (n_tr / (n_batches * batch_size))
                    print(f"  [Ep 1 progress] batch={n_batches}/{n_tr//batch_size} ({dt:.1f}s, est {est_ep:.0f}s/ep)", flush=True)

            train_loss = tot_loss / max(1, n_batches)
            val_loss, val_auprc, val_aps, _ = evaluate_gpu_tensors(
                model, x_va_gpu, y_va_gpu, eye18, criterion, batch_size=1024
            )
            ep_sec = time.monotonic() - t_ep
            ep_rec = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auprc": val_auprc,
                "val_aps": val_aps,
                "seconds": round(ep_sec, 2),
            }
            history["epochs"].append(ep_rec)
            print(
                f"[miRBind2-v7] Ep {epoch:02d}/{num_epochs} ({ep_sec:.1f}s) | "
                f"tr_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
                f"val_AUPRC={val_auprc:.5f} | val_APS={val_aps:.5f}",
                flush=True,
            )

            if val_auprc > best_val_auprc:
                best_val_auprc = val_auprc
                best_epoch = epoch
                patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch - 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_auprc": val_auprc,
                        "val_aps": val_aps,
                        "model_params": model_params,
                    },
                    ckpt_save_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"[miRBind2-v7] Early stopping triggered at epoch {epoch} (best={best_epoch}, val_auprc={best_val_auprc:.5f})", flush=True)
                    break

        history["best_epoch"] = best_epoch
        history["best_val_auprc"] = best_val_auprc
        history["converged_early_stop"] = bool(patience_counter >= patience)
        hist_save_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        del x_tr_gpu, y_tr_gpu, x_va_gpu, y_va_gpu
        torch.cuda.empty_cache()

        saved = torch.load(ckpt_save_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state_dict"])

    # Evaluate best v7-retrained miRBind2 on all 4 miRBench v7 test sets
    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_man_lo = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)

    df_mt_raw = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_mt = pd.DataFrame({
        "target": df_mt_raw["gene"].astype(str),
        "miRNA": df_mt_raw["noncodingRNA"].astype(str),
        "label": df_mt_raw["label"].astype(int),
        "gene_cluster_ID": df_mt_raw["gene_cluster_ID"].astype(str),
    })
    df_hj_raw = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_hj = pd.DataFrame({
        "target": df_hj_raw["gene"].astype(str),
        "miRNA": df_hj_raw["noncodingRNA"].astype(str),
        "label": df_hj_raw["label"].astype(int),
        "gene_cluster_ID": df_hj_raw["gene_cluster_ID"].astype(str),
    })
    dfs = {
        "Manakov2022_leftout": df_man_lo,
        "Klimentova2022_test": df_klim,
        "Manakov2022_test": df_mt,
        "Hejret2023_test": df_hj,
    }

    preds_v7_mb2: dict[str, np.ndarray] = {}
    for dname, sdf in dfs.items():
        t_p = time.monotonic()
        preds_v7_mb2[dname] = predict_pair_arrays(
            model, sdf["target"].tolist(), sdf["miRNA"].tolist(), device=device, batch_size=2048
        )
        print(f"[miRBind2-v7] Scored {dname} (N={len(sdf):,}) in {time.monotonic()-t_p:.1f}s", flush=True)

    np.savez_compressed(
        CACHE_DIR / "mirbind2_v7_retrained_preds.npz",
        Manakov2022_leftout=preds_v7_mb2["Manakov2022_leftout"],
        Klimentova2022_test=preds_v7_mb2["Klimentova2022_test"],
        Manakov2022_test=preds_v7_mb2["Manakov2022_test"],
        Hejret2023_test=preds_v7_mb2["Hejret2023_test"],
    )

    # Load MB-NoGraph (4-seed & Seed42), MB-DuplexOnly, and official v5 miRBind2 predictions for paired bootstrap
    manifest_mb = json.loads((OUT_DIR / "mirbench_split_manifest.json").read_text())
    pi_mb = float(manifest_mb["pi_train"])
    shift_mb = float(np.log(pi_mb / (1.0 - pi_mb)))

    eval_c1 = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    eval_c2 = torch.load(CACHE_DIR / "mirbench_extra2_tests_flat_cache.pt", map_location="cpu", weights_only=False)
    flats = {
        "Manakov2022_leftout": _prep_flat(eval_c1["man_flat"]),
        "Klimentova2022_test": _prep_flat(eval_c1["klim_flat"]),
        "Manakov2022_test": _prep_flat(eval_c2["manakov_test_flat"]),
        "Hejret2023_test": _prep_flat(eval_c2["hejret_test_flat"]),
    }

    avail_lupi_seeds = sorted(
        int(p.stem.split("seed")[-1])
        for p in CKPT_DIR.glob("mirbench_nograph_student_lupi_6d_seed*.pt")
        if p.stat().st_size > 1024 and p.with_suffix(".pt.done").exists()
    )

    preds_cmp: dict[str, dict[str, np.ndarray]] = {k: {} for k in flats}
    for s in avail_lupi_seeds:
        m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True))
        for dname, fdata in flats.items():
            _, pr, _ = eval_flat_model(m, fdata, device, "physics_6", batch_size=2048)
            preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}_raw"] = pr
            preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}"] = apply_bayes_shift(pr, shift_mb)
    for dname in flats:
        ens_r = np.mean([preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}_raw"] for s in avail_lupi_seeds], axis=0)
        preds_cmp[dname]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_r, shift_mb)

    m_dup = DuplexOnlyModel(dropout=0.25).to(device)
    m_dup.load_state_dict(torch.load(CKPT_DIR / "duplex_only_seed42.pt", map_location=device, weights_only=True))
    for dname, fdata in flats.items():
        _, pr, _ = eval_flat_model(m_dup, fdata, device, None, batch_size=2048)
        preds_cmp[dname]["MB_DuplexOnly_Seed42"] = apply_bayes_shift(pr, shift_mb)

    bz = np.load(CACHE_DIR / "extra2_baselines_preds.npz")
    preds_cmp["Manakov2022_leftout"]["miRBind2_Official_v5"] = df_man_lo["prob_miRBind2"].to_numpy(dtype=np.float64)
    preds_cmp["Klimentova2022_test"]["miRBind2_Official_v5"] = df_klim["prob_miRBind2"].to_numpy(dtype=np.float64)
    preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"] = bz["mt_mb2"].astype(np.float64)
    preds_cmp["Hejret2023_test"]["miRBind2_Official_v5"] = bz["hj_mb2"].astype(np.float64)

    for dname in flats:
        preds_cmp[dname]["miRBind2_v7_Retrained"] = preds_v7_mb2[dname]

    out = {
        "training_history": history,
        "cohorts": {},
        "manakov_leftout_seed_strata": {},
        "paired_bootstrap_and_tost": {},
    }

    for dname, sdf in dfs.items():
        y = sdf["label"].to_numpy(dtype=int)
        out["cohorts"][dname] = {
            "n_samples": int(len(y)),
            "pi_test": float(y.mean()),
            "miRBind2_v7_Retrained": evaluate_stage1_metrics(y, preds_v7_mb2[dname], preds_v7_mb2[dname]),
            "miRBind2_Official_v5": evaluate_stage1_metrics(
                y, preds_cmp[dname]["miRBind2_Official_v5"], preds_cmp[dname]["miRBind2_Official_v5"]
            ),
        }

    mt_cdisj_mask = ~df_mt["gene_cluster_ID"].str.strip().isin(tr_clusts).to_numpy()
    ym_c = df_mt["label"].to_numpy(dtype=int)[mt_cdisj_mask]
    out["cohorts"]["Manakov2022_test_cluster_disjoint"] = {
        "n_samples": int(mt_cdisj_mask.sum()),
        "pi_test": float(ym_c.mean()),
        "miRBind2_v7_Retrained": evaluate_stage1_metrics(
            ym_c, preds_v7_mb2["Manakov2022_test"][mt_cdisj_mask], preds_v7_mb2["Manakov2022_test"][mt_cdisj_mask]
        ),
        "miRBind2_Official_v5": evaluate_stage1_metrics(
            ym_c,
            preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"][mt_cdisj_mask],
            preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"][mt_cdisj_mask],
        ),
    }

    # Seed strata on Manakov2022_leftout
    for sk in sorted(df_man_lo["seed_type"].unique()):
        sm = (df_man_lo["seed_type"] == sk).to_numpy()
        yk = df_man_lo["label"].to_numpy(dtype=int)[sm]
        out["manakov_leftout_seed_strata"][sk] = {
            "n": int(sm.sum()),
            "miRBind2_v7_Retrained_aps": float(evaluate_stage1_metrics(yk, preds_v7_mb2["Manakov2022_leftout"][sm])["aps"]),
            "miRBind2_Official_v5_aps": float(evaluate_stage1_metrics(yk, preds_cmp["Manakov2022_leftout"]["miRBind2_Official_v5"][sm])["aps"]),
        }

    # Paired clustered bootstrap across Manakov2022_leftout, Klimentova2022_test, Hejret2023_test
    comp_pairs = [
        ("MB_NoGraph_LUPI_Seed42_vs_miRBind2_v7_Retrained", "MB_NoGraph_LUPI_Seed42", "miRBind2_v7_Retrained"),
        ("MB_NoGraph_LUPI_Ensemble_vs_miRBind2_v7_Retrained", "MB_NoGraph_LUPI_Ensemble", "miRBind2_v7_Retrained"),
        ("MB_DuplexOnly_Seed42_vs_miRBind2_v7_Retrained", "MB_DuplexOnly_Seed42", "miRBind2_v7_Retrained"),
        ("miRBind2_v7_Retrained_vs_miRBind2_Official_v5", "miRBind2_v7_Retrained", "miRBind2_Official_v5"),
    ]
    for cname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        sdf = dfs[cname]
        yc = sdf["label"].to_numpy(dtype=int)
        fam = {}
        raw_p = {}
        for comp, ma, mb in comp_pairs:
            r10 = clustered_bootstrap_comparison(yc, preds_cmp[cname][ma], preds_cmp[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.01)
            r05 = clustered_bootstrap_comparison(yc, preds_cmp[cname][ma], preds_cmp[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.005)
            r10["p_tost_equiv_aps_005"] = r05["p_tost_equiv_aps"]
            fam[comp] = r10
            raw_p[comp] = r10["p_raw_aps"]
        holm_p = holm_bonferroni(raw_p)
        for comp, hp in holm_p.items():
            fam[comp]["p_holm_aps"] = hp
        out["paired_bootstrap_and_tost"][cname] = fam

    out_path = OUT_DIR / "mirbind2_v7_retrained_eval.json"
    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp_p.replace(out_path)

    print("\n=== MIRBIND2 v7-RETRAINED VS OFFICIAL v5 SUMMARY ===", flush=True)
    for cname in ("Manakov2022_leftout", "Manakov2022_test", "Manakov2022_test_cluster_disjoint", "Hejret2023_test", "Klimentova2022_test"):
        c = out["cohorts"][cname]
        r_v7 = c["miRBind2_v7_Retrained"]
        r_v5 = c["miRBind2_Official_v5"]
        print(
            f"  {cname:35s} (N={c['n_samples']:>7,}) | "
            f"v7-Retrained APS={r_v7['aps']:.4f} AUROC={r_v7['auroc']:.4f} ECE={r_v7['ece']:.4f} | "
            f"v5-Official APS={r_v5['aps']:.4f} AUROC={r_v5['auroc']:.4f} ECE={r_v5['ece']:.4f}",
            flush=True,
        )
    print(f"[DONE] miRBind2 v7 retraining + eval finished in {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
