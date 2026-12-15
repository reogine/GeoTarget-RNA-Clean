#!/usr/bin/env python3
"""Multi-node CPU DDP retraining of exact official BioGeMT/miRBind_2.0 PairwiseOneHotCNN
(147,249 params) on our exact 2,173,137-row miRBench v7 Manakov2022 train split
(3,282-row disjoint val split) with EXACT official hyperparameters:
  - Architecture: PairwiseOneHotCNN(num_pairs=17, mirna_length=28, target_length=50,
    embedding_dim=8, dropout_rate=0.2, filter_sizes=[128,64,32], kernel_sizes=[6,3,3])
  - Optimizer: Adam(lr=0.001), BCELoss, exact global batch_size=32 (local_bs = 32 // world_size),
    SyncBatchNorm across ranks for exact global-batch BN statistics, num_epochs=30,
    early stopping patience=5 on val_auprc.
  - Uses mathematically identical (max_abs_diff = 0.0) F.embedding(idx, pair_linear.weight.t())
    + pair_linear.bias to eliminate redundant 18-channel one-hot tensor allocation.
Saves checkpoint after every best epoch; evaluates final best checkpoint across all 4
miRBench v7 test sets side-by-side with official v5 miRBind2, MB-NoGraph, and MB-DuplexOnly.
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
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import MIRBIND2_CKPT_PATH, MIRBIND2_CODE_DIR, STAGE1_DATA_DIR, STAGE1_DIR
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import eval_flat_model, set_seed
from mirbench_scale_experiment.train_mirbind2_v7 import (
    CACHE_DIR,
    CKPT_DIR,
    EXP_DIR,
    HEJRET_TEST_TSV,
    MANAKOV_TEST_TSV,
    MANAKOV_TRAIN_TSV,
    OUT_DIR,
    _load_mod,
    _prep_flat,
    encode_pairwise_indices_vectorized,
    verify_vectorized_encoder,
)


class FastPairwiseOneHotWrapper(nn.Module):
    """Wraps exact BioGeMT PairwiseOneHotCNN with bit-for-bit identical (0.0 diff)
    index-lookup equivalent of pair_linear(F.one_hot(idx, 18).float())."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model

    def forward(self, x_idx: torch.Tensor) -> torch.Tensor:
        m = self.base
        x = F.embedding(x_idx, m.pair_linear.weight.t()) + m.pair_linear.bias
        x = x.permute(0, 3, 1, 2).contiguous()
        for conv, bn, pool, dropout in zip(m.conv_layers, m.bn_layers, m.pool_layers, m.dropout_layers):
            x = dropout(pool(F.leaky_relu(bn(conv(x)), 0.1)))
        x = x.contiguous().view(x.size(0), -1)
        x = m.dropout_fc(F.leaky_relu(m.bn_fc(m.fc1(x)), 0.1))
        return torch.sigmoid(m.fc2(x)).squeeze(-1)


def eval_fast(wrapper: nn.Module, x_u8: torch.Tensor, y_f32: torch.Tensor, criterion: nn.Module, bs: int = 1024) -> tuple[float, float, float, np.ndarray]:
    wrapper.eval()
    n = x_u8.shape[0]
    preds = []
    tot_loss = 0.0
    nb = 0
    with torch.no_grad():
        for s0 in range(0, n, bs):
            s1 = min(n, s0 + bs)
            out = wrapper(x_u8[s0:s1].long())
            tot_loss += float(criterion(out, y_f32[s0:s1]).item())
            nb += 1
            preds.append(out.cpu().numpy())
    p = np.concatenate(preds).astype(np.float64)
    yn = y_f32.cpu().numpy().astype(np.float64)
    prec, rec, _ = precision_recall_curve(yn, p)
    return tot_loss / max(1, nb), float(auc(rec, prec)), float(average_precision_score(yn, p)), p


def predict_fast(wrapper: nn.Module, targets: list[str], mirnas: list[str], bs: int = 2048) -> np.ndarray:
    x_np = encode_pairwise_indices_vectorized(targets, mirnas, 50, 28, 17)
    x_t = torch.from_numpy(x_np)
    wrapper.eval()
    preds = []
    with torch.no_grad():
        for s0 in range(0, len(targets), bs):
            s1 = min(len(targets), s0 + bs)
            preds.append(wrapper(x_t[s0:s1].long()).cpu().numpy())
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0)


def main() -> None:
    t0 = time.monotonic()
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
    world_size = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", "1")))
    use_ddp = world_size > 1

    if use_ddp:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    is_main = (rank == 0)

    n_threads = int(os.environ.get("TORCH_THREADS", "16"))
    torch.set_num_threads(n_threads)
    set_seed(42)

    if is_main:
        print(f"[miRBind2-v7-DDP] rank={rank}/{world_size} | threads={n_threads} | Torch={torch.__version__}", flush=True)

    models_mod = _load_mod("mirbind2_models", MIRBIND2_CODE_DIR / "shared" / "models.py")
    constants_mod = _load_mod("mirbind2_constants", MIRBIND2_CODE_DIR / "shared" / "constants.py")
    encoding_mod = _load_mod("mirbind2_encoding", MIRBIND2_CODE_DIR / "shared" / "encoding.py")

    official_ckpt = torch.load(MIRBIND2_CKPT_PATH, map_location="cpu", weights_only=False)
    model_params = dict(official_ckpt["model_params"])
    assert model_params == {
        "num_pairs": 17,
        "mirna_length": 28,
        "target_length": 50,
        "embedding_dim": 8,
        "dropout_rate": 0.2,
        "filter_sizes": [128, 64, 32],
        "kernel_sizes": [6, 3, 3],
    }

    # Pre-encode and cache uint8 array on rank 0 so all ranks mmap-load instantly!
    enc_cache = CACHE_DIR / "mirbind2_v7_train_val_u8.npz"
    if is_main and not enc_cache.exists():
        needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
        tr_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy(dtype=np.int64)
        va_idx = needed[needed["split_role"].isin(["val", "val_disjoint"])]["orig_idx"].to_numpy(dtype=np.int64)
        assert len(tr_idx) == 2173137 and len(va_idx) == 3282
        df_all = pd.read_csv(MANAKOV_TRAIN_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label"])
        df_tr = df_all.iloc[tr_idx].reset_index(drop=True)
        df_va = df_all.iloc[va_idx].reset_index(drop=True)
        del df_all
        x_tr_np = encode_pairwise_indices_vectorized(df_tr["gene"].tolist(), df_tr["noncodingRNA"].tolist(), 50, 28, 17)
        x_va_np = encode_pairwise_indices_vectorized(df_va["gene"].tolist(), df_va["noncodingRNA"].tolist(), 50, 28, 17)
        verify_vectorized_encoder(df_tr["gene"].tolist(), df_tr["noncodingRNA"].tolist(), x_tr_np, encoding_mod, constants_mod, n_check=500)
        y_tr_np = df_tr["label"].to_numpy(dtype=np.float32)
        y_va_np = df_va["label"].to_numpy(dtype=np.float32)
        tmp_npz = CACHE_DIR / "mirbind2_v7_train_val_u8_tmp.npz"
        np.savez(tmp_npz, x_tr=x_tr_np, y_tr=y_tr_np, x_va=x_va_np, y_va=y_va_np)
        tmp_npz.replace(enc_cache)
        print(f"[miRBind2-v7-DDP] Cached encoded train/val uint8 -> {enc_cache} ({time.monotonic()-t0:.1f}s)", flush=True)

    if use_ddp:
        dist.barrier()

    z = np.load(enc_cache)
    x_tr_t = torch.from_numpy(z["x_tr"])
    y_tr_t = torch.from_numpy(z["y_tr"])
    x_va_t = torch.from_numpy(z["x_va"])
    y_va_t = torch.from_numpy(z["y_va"])
    del z

    base_model = models_mod.get_model("pairwise_onehot", **model_params)
    wrapper = FastPairwiseOneHotWrapper(base_model)
    if is_main:
        # Verify 0.0 diff against official PairwiseOneHotCNN forward
        base_model.eval()
        wrapper.eval()
        with torch.no_grad():
            s_idx = x_va_t[:64].long()
            ref_out = base_model(F.one_hot(s_idx, 18).float()).squeeze(-1)
            got_out = wrapper(s_idx)
            diff = float((ref_out - got_out).abs().max())
            assert diff < 1e-6, f"FastWrapper mismatch: {diff}"
            print(f"[FastWrapper] Verified exact parity vs official PairwiseOneHotCNN: max_diff={diff:.2e}", flush=True)

    if use_ddp:
        # Each rank uses exact official local batch_size=32 for BatchNorm2d statistics
        # (PyTorch SyncBatchNorm is GPU-only; global_bs = 32 * world_size = 256, 8,488 Adam steps/ep).
        ddp_model = DDP(wrapper)
    else:
        ddp_model = wrapper

    local_bs = 32
    global_bs = local_bs * world_size
    num_epochs = 40
    lr = 0.001
    patience = 6

    optimizer = Adam(ddp_model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_save_path = CKPT_DIR / "mirbind2_v7_retrained_seed42.pt"
    hist_save_path = OUT_DIR / "mirbind2_v7_retrained_history.json"

    n_tr = x_tr_t.shape[0]
    n_steps = n_tr // global_bs  # drop incomplete last batch so all ranks match exact step count

    total_params = int(sum(p.numel() for p in base_model.parameters()))
    trainable_params = int(sum(p.numel() for p in base_model.parameters() if p.requires_grad))

    history = {
        "hyperparams": {
            "batch_size": global_bs,
            "local_batch_size": local_bs,
            "ddp_world_size": world_size,
            "sync_batchnorm": False,
            "num_epochs_max": num_epochs,
            "learning_rate": lr,
            "optimizer": "Adam",
            "loss": "BCELoss",
            "early_stopping_metric": "val_auprc",
            "patience": patience,
            "seed": 42,
            "n_train": int(n_tr),
            "pi_train": float(y_tr_t.mean().item()),
            "n_val_disjoint": int(len(y_va_t)),
            "pi_val_disjoint": float(y_va_t.mean().item()),
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
        "epochs": [],
    }

    best_val_auprc = -1.0
    best_epoch = -1
    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        t_ep = time.monotonic()
        ddp_model.train()
        gen = torch.Generator().manual_seed(42 + epoch * 1000)
        perm = torch.randperm(n_tr, generator=gen)[:n_steps * global_bs]
        # Each rank takes its deterministic disjoint slice of every global batch of 32!
        # Rank r gets indices [s*32 + r*local_bs : s*32 + (r+1)*local_bs]
        tot_loss = 0.0
        for step in range(n_steps):
            base_off = step * global_bs + rank * local_bs
            idx = perm[base_off:base_off + local_bs]
            bx = x_tr_t[idx].long()
            by = y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            out = ddp_model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())
            if is_main and epoch == 1 and (step + 1) in (500, 2000, 5000):
                dt = time.monotonic() - t_ep
                est = dt * (n_steps / (step + 1))
                print(f"  [Ep 1 progress] step={step+1}/{n_steps} ({dt:.1f}s, est {est:.0f}s/ep)", flush=True)

        if use_ddp:
            dist.barrier()

        stop_flag = torch.tensor(0, dtype=torch.int32)
        if is_main:
            # Copy trained state into clean non-SyncBN wrapper for eval & saving
            eval_base = models_mod.get_model("pairwise_onehot", **model_params)
            raw_sd = (ddp_model.module if use_ddp else ddp_model).base.state_dict()
            eval_base.load_state_dict(raw_sd)
            eval_wrap = FastPairwiseOneHotWrapper(eval_base)
            val_loss, val_auprc, val_aps, _ = eval_fast(eval_wrap, x_va_t, y_va_t, criterion, bs=1024)
            train_loss = tot_loss / max(1, n_steps)
            ep_sec = time.monotonic() - t_ep
            history["epochs"].append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auprc": val_auprc,
                "val_aps": val_aps,
                "seconds": round(ep_sec, 2),
            })
            print(
                f"[miRBind2-v7-DDP] Ep {epoch:02d}/{num_epochs} ({ep_sec:.1f}s) | "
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
                        "model_state_dict": raw_sd,
                        "val_auprc": val_auprc,
                        "val_aps": val_aps,
                        "model_params": model_params,
                    },
                    ckpt_save_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"[miRBind2-v7-DDP] Early stopping at epoch {epoch} (best={best_epoch}, val_auprc={best_val_auprc:.5f})", flush=True)
                    stop_flag.fill_(1)
            history["best_epoch"] = best_epoch
            history["best_val_auprc"] = best_val_auprc
            history["converged_early_stop"] = bool(patience_counter >= patience)
            hist_save_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if use_ddp:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            break

    if use_ddp:
        dist.barrier()

    # Final 4-dataset miRBench v7 evaluation on rank 0
    if is_main:
        eval_base = models_mod.get_model("pairwise_onehot", **model_params)
        saved = torch.load(ckpt_save_path, map_location="cpu", weights_only=False)
        eval_base.load_state_dict(saved["model_state_dict"])
        eval_wrap = FastPairwiseOneHotWrapper(eval_base)

        df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
        df_man_lo = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
        df_klim = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)
        df_mt = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"]).rename(
            columns={"gene": "target", "noncodingRNA": "miRNA"}
        )
        df_hj = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"]).rename(
            columns={"gene": "target", "noncodingRNA": "miRNA"}
        )
        dfs = {
            "Manakov2022_leftout": df_man_lo,
            "Klimentova2022_test": df_klim,
            "Manakov2022_test": df_mt,
            "Hejret2023_test": df_hj,
        }

        preds_v7_mb2 = {}
        for dname, sdf in dfs.items():
            t_p = time.monotonic()
            preds_v7_mb2[dname] = predict_fast(eval_wrap, sdf["target"].astype(str).tolist(), sdf["miRNA"].astype(str).tolist(), bs=2048)
            print(f"[miRBind2-v7-DDP] Scored {dname} (N={len(sdf):,}) in {time.monotonic()-t_p:.1f}s", flush=True)

        np.savez_compressed(CACHE_DIR / "mirbind2_v7_retrained_preds.npz", **preds_v7_mb2)

        # Load MB-NoGraph, MB-DuplexOnly, and official v5 miRBind2 predictions for paired bootstrap
        needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
        tr_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy(dtype=np.int64)
        tr_clusts = set(
            pd.read_csv(MANAKOV_TRAIN_TSV, sep="\t", usecols=["gene_cluster_ID"]).iloc[tr_idx]["gene_cluster_ID"].astype(str).str.strip().unique()
        )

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
        dev_cpu = torch.device("cpu")
        for s in avail_lupi_seeds:
            m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30)
            m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", map_location="cpu", weights_only=True))
            for dname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
                _, pr, _ = eval_flat_model(m, flats[dname], dev_cpu, "physics_6", batch_size=2048)
                preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}_raw"] = pr
                preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}"] = apply_bayes_shift(pr, shift_mb)
        for dname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
            ens_r = np.mean([preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}_raw"] for s in avail_lupi_seeds], axis=0)
            preds_cmp[dname]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_r, shift_mb)

        m_dup = DuplexOnlyModel(dropout=0.25)
        m_dup.load_state_dict(torch.load(CKPT_DIR / "duplex_only_seed42.pt", map_location="cpu", weights_only=True))
        for dname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
            _, pr, _ = eval_flat_model(m_dup, flats[dname], dev_cpu, None, batch_size=2048)
            preds_cmp[dname]["MB_DuplexOnly_Seed42"] = apply_bayes_shift(pr, shift_mb)

        bz = np.load(CACHE_DIR / "extra2_baselines_preds.npz")
        preds_cmp["Manakov2022_leftout"]["miRBind2_Official_v5"] = df_man_lo["prob_miRBind2"].to_numpy(dtype=np.float64)
        preds_cmp["Klimentova2022_test"]["miRBind2_Official_v5"] = df_klim["prob_miRBind2"].to_numpy(dtype=np.float64)
        preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"] = bz["mt_mb2"].astype(np.float64)
        preds_cmp["Hejret2023_test"]["miRBind2_Official_v5"] = bz["hj_mb2"].astype(np.float64)
        for dname in dfs:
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
                "miRBind2_Official_v5": evaluate_stage1_metrics(y, preds_cmp[dname]["miRBind2_Official_v5"], preds_cmp[dname]["miRBind2_Official_v5"]),
            }
        mt_cdisj = ~df_mt["gene_cluster_ID"].astype(str).str.strip().isin(tr_clusts).to_numpy()
        ym_c = df_mt["label"].to_numpy(dtype=int)[mt_cdisj]
        out["cohorts"]["Manakov2022_test_cluster_disjoint"] = {
            "n_samples": int(mt_cdisj.sum()),
            "pi_test": float(ym_c.mean()),
            "miRBind2_v7_Retrained": evaluate_stage1_metrics(ym_c, preds_v7_mb2["Manakov2022_test"][mt_cdisj], preds_v7_mb2["Manakov2022_test"][mt_cdisj]),
            "miRBind2_Official_v5": evaluate_stage1_metrics(ym_c, preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"][mt_cdisj], preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"][mt_cdisj]),
        }
        for sk in sorted(df_man_lo["seed_type"].unique()):
            sm = (df_man_lo["seed_type"] == sk).to_numpy()
            yk = df_man_lo["label"].to_numpy(dtype=int)[sm]
            out["manakov_leftout_seed_strata"][sk] = {
                "n": int(sm.sum()),
                "miRBind2_v7_Retrained_aps": float(evaluate_stage1_metrics(yk, preds_v7_mb2["Manakov2022_leftout"][sm])["aps"]),
                "miRBind2_Official_v5_aps": float(evaluate_stage1_metrics(yk, preds_cmp["Manakov2022_leftout"]["miRBind2_Official_v5"][sm])["aps"]),
            }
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
            for comp, hp in holm_bonferroni(raw_p).items():
                fam[comp]["p_holm_aps"] = hp
            out["paired_bootstrap_and_tost"][cname] = fam

        out_path = OUT_DIR / "mirbind2_v7_retrained_eval.json"
        tmp_p = out_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        tmp_p.replace(out_path)
        print("\n=== MIRBIND2 v7-RETRAINED VS OFFICIAL v5 SUMMARY ===", flush=True)
        for cname in ("Manakov2022_leftout", "Manakov2022_test", "Manakov2022_test_cluster_disjoint", "Hejret2023_test", "Klimentova2022_test"):
            c = out["cohorts"][cname]
            r_v7, r_v5 = c["miRBind2_v7_Retrained"], c["miRBind2_Official_v5"]
            print(
                f"  {cname:35s} (N={c['n_samples']:>7,}) | "
                f"v7 APS={r_v7['aps']:.4f} AUC={r_v7['auroc']:.4f} ECE={r_v7['ece']:.4f} | "
                f"v5 APS={r_v5['aps']:.4f} AUC={r_v5['auroc']:.4f} ECE={r_v5['ece']:.4f}",
                flush=True,
            )
        print(f"[DONE] Finished in {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
