#!/usr/bin/env python3
"""Stage 1 & Cross-Stage Peer-Review Controls:
1. Exact parameter counts & wall-clock ViennaRNA + neural inference latency benchmark (18-channel miRBind2 fixed!).
2. Zero-Test-Seed Stage-1 -> Stage-2 end-to-end control (purging 100% of rows in Stage-1 v26 sharing
   ANY 7mer-m8 or 6mer seed with all 7 McGeary2019 test miRNAs, retraining Stage-1 NoGraph + DuplexOnly,
   re-encoding Stage-2 windows from cached *_vienna.pt, retraining 3-seed GeoTarget-RNA-3UTR, and
   evaluating on McGeary2019 Full & Strictly UTR-Disjoint).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _extra_sp in (
    ROOT / "ExternalBenchmarks" / "apptainer_python_packages_prob" / "lib" / "python3.10" / "site-packages",
    ROOT / "GeoTarget-RNA-Probabilistic-Optimized" / "apptainer_packages",
):
    if str(_extra_sp) not in sys.path:
        sys.path.append(str(_extra_sp))

from unified_cleanroom.config import STAGE1_DATA_DIR, STAGE1_DIR, compute_bayes_params
from unified_cleanroom.data.features import extract_canonical_physics_6d, normalize_rna
from unified_cleanroom.data.stage2_dataset import CSRUTRDataset, make_csr_collate_fn, unpack_stem_bits
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.models.geotarget_stage2 import (
    GeoTarget3UTRRepressionNet,
    Stage2WindowEncoder,
    load_mirbind2_site_cnn_model,
    load_mirbind2_v4_model,
)
from unified_cleanroom.train.trainer_stage1 import set_seed, train_duplex_only_seed, train_nograph_seed

REV_DIR = ROOT / "peer_review_revisions"
OUT_DIR = REV_DIR / "outputs"
ART_DIR = ROOT / "unified_cleanroom" / "data" / "artifacts"
ZERO_CKPT_DIR = OUT_DIR / "zero_seed_checkpoints"

MCGEARY_7_MIRNAS_DNA = {
    "hsa-miR-16-5p": "TAGCAGCACGTAAATATTGGCG",
    "hsa-miR-106b-5p": "TAAAGTGCTGACAGTGCAGAT",
    "hsa-miR-200a-3p": "TAACACTGTCTGGTAACGATGT",
    "hsa-miR-200b-3p": "TAATACTGCCTGGTAATGATGA",
    "hsa-miR-215-5p": "ATGACCTATGAATTGACAGAC",
    "hsa-let-7c-5p": "TGAGGTAGTAGGTTGTATGGTT",
    "hsa-miR-103a-3p": "AGCAGCATTGTACAGGGCTATGA",
}


def run_latency_and_params_audit() -> dict:
    import RNA
    m_ng = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).eval()
    m_dp = DuplexOnlyModel(dropout=0.25).eval()
    m_s2 = GeoTarget3UTRRepressionNet().eval()
    mb2_site, mb2_params = load_mirbind2_site_cnn_model(device=torch.device("cpu"))
    mb2_v4, _ = load_mirbind2_v4_model(device=torch.device("cpu"))

    ng_total = sum(p.numel() for p in m_ng.parameters())
    ng_aux = sum(p.numel() for p in m_ng.aux_physics_head.parameters())
    ng_active = ng_total - ng_aux
    dp_active = sum(p.numel() for p in m_dp.parameters())
    mb2_site_params = sum(p.numel() for p in mb2_site.parameters())
    mb2_v4_params = sum(p.numel() for p in mb2_v4.parameters())
    s2_params = sum(p.numel() for p in m_s2.parameters())

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    sub = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].iloc[:500]
    targets = sub["target"].map(normalize_rna).tolist()
    mirnas = sub["miRNA"].map(normalize_rna).tolist()

    t0 = time.perf_counter()
    for g, m in zip(targets, mirnas):
        RNA.fold_compound(g + m).mfe()
    vienna_stem_only_ms = (time.perf_counter() - t0) * 1000.0 / len(targets)

    t0 = time.perf_counter()
    for g, m in zip(targets, mirnas):
        RNA.fold_compound(g + m).mfe()
        extract_canonical_physics_6d(g, m)
    vienna_full_6d_ms = (time.perf_counter() - t0) * 1000.0 / len(targets)

    t_tok = torch.randint(0, 4, (500, 50), dtype=torch.long)
    m_tok = torch.randint(0, 4, (500, 26), dtype=torch.long)
    stem = torch.zeros((500, 50), dtype=torch.float32)
    p6 = torch.zeros((500, 6), dtype=torch.float32)
    with torch.no_grad():
        _ = m_ng(t_tok[:32], m_tok[:32], stem[:32], p6[:32])
        t0 = time.perf_counter()
        _ = m_ng(t_tok, m_tok, stem, p6)
        ng_cpu_1seed_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

        _ = m_dp(t_tok[:32], m_tok[:32], stem[:32])
        t0 = time.perf_counter()
        _ = m_dp(t_tok, m_tok, stem)
        dp_cpu_1seed_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

        mb_m_len = int(mb2_params["mirna_length"])
        mb_t_len = int(mb2_params["target_length"])
        mb_ch = int(mb2_params["num_pairs"]) + 1
        x_mb = torch.zeros((500, mb_m_len, mb_t_len, mb_ch), dtype=torch.float32)
        _ = mb2_site(x_mb[:32])
        t0 = time.perf_counter()
        _ = mb2_site(x_mb)
        mb2_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

        from unified_cleanroom.models.baselines import predict_mirbind2_offline
        _ = predict_mirbind2_offline(targets[:32], mirnas[:32], device=torch.device("cpu"), batch_size=500)
        t0 = time.perf_counter()
        _ = predict_mirbind2_offline(targets, mirnas, device=torch.device("cpu"), batch_size=500)
        mb2_e2e_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    torch.set_num_threads(prev_threads)
    return {
        "parameters": {
            "miRBind2_site_1ckpt": int(mb2_site_params),
            "GeoTarget_DuplexOnly_1seed": int(dp_active),
            "GeoTarget_NoGraph_1seed_active": int(ng_active),
            "GeoTarget_NoGraph_1seed_total_with_aux": int(ng_total),
            "GeoTarget_NoGraph_5seed_ensemble_active": int(5 * ng_active),
            "miRBind2_3UTR_V4_total": int(mb2_v4_params),
            "GeoTarget_3UTR_head_1seed": int(s2_params),
            "GeoTarget_3UTR_head_3seed": int(3 * s2_params),
        },
        "cpu_1thread_latency_ms_per_pair": {
            "vienna_stem_openness_only_ms": round(vienna_stem_only_ms, 4),
            "vienna_stem_plus_6d_physics_ms": round(vienna_full_6d_ms, 4),
            "duplexonly_neural_1seed_cpu_ms": round(dp_cpu_1seed_ms, 4),
            "duplexonly_total_1seed_cpu_ms": round(vienna_stem_only_ms + dp_cpu_1seed_ms, 4),
            "nograph_neural_1seed_cpu_ms": round(ng_cpu_1seed_ms, 4),
            "nograph_total_1seed_cpu_ms": round(vienna_full_6d_ms + ng_cpu_1seed_ms, 4),
            "nograph_total_5seed_cpu_ms": round(vienna_full_6d_ms + 5.0 * ng_cpu_1seed_ms, 4),
            "mirbind2_neural_1ckpt_cpu_ms": round(mb2_cpu_ms, 4),
            "mirbind2_total_1ckpt_cpu_ms": round(mb2_e2e_cpu_ms, 4),
        },
    }


def _reencode_vienna_precomp(vienna_pt: Path, encoder: Stage2WindowEncoder, bayes_shift: float) -> dict:
    pre = torch.load(vienna_pt, map_location="cpu", weights_only=False)
    offsets = pre["offsets"]
    all_t, all_m, meta, stem_bits = pre["t_tok"], pre["m_tok"], pre["win_local_meta"], pre["stem_bits"]
    g_feats, labels = pre["global_feats"].copy(), pre["labels"]
    total_win = int(offsets[-1])
    n_pairs = len(offsets) - 1

    emb_f16 = np.empty((total_win, 256), dtype=np.float16)
    aux_f16 = np.empty((total_win, 10), dtype=np.float16)
    dev = encoder.device
    bs = 2048 if dev.type == "cuda" else 1024
    for s in range(0, total_win, bs):
        e = min(total_win, s + bs)
        stem_np = unpack_stem_bits(stem_bits[s:e])
        open_f = 1.0 - stem_np.mean(axis=1)
        d_emb, z_np = encoder.encode_batch(
            torch.from_numpy(all_t[s:e]).to(dev),
            torch.from_numpy(all_m[s:e]).to(dev),
            torch.from_numpy(stem_np).to(dev),
        )
        pb = 1.0 / (1.0 + np.exp(-(z_np - bayes_shift)))
        nls = -np.log(1.0 - np.clip(pb, 1e-6, 1.0 - 1e-6))
        emb_f16[s:e] = d_emb.astype(np.float16)
        aux_f16[s:e] = np.column_stack(
            [z_np, pb, nls, meta[s:e, 0], meta[s:e, 1], meta[s:e, 2], meta[s:e, 3], open_f, meta[s:e, 4], meta[s:e, 5]]
        ).astype(np.float16)

    nls_all = aux_f16[:, 2].astype(np.float32)
    for i in range(n_pairs):
        g_feats[i, 2] = float(nls_all[int(offsets[i]):int(offsets[i + 1])].sum())
    return {"offsets": offsets, "emb_f16": emb_f16, "aux_f16": aux_f16, "global_feats": g_feats, "labels": labels}


def run_zero_test_seed_stage1_to_stage2_control(device: torch.device) -> dict:
    if (OUT_DIR / "stage2_zero_test_seed_control.json").exists():
        return json.loads((OUT_DIR / "stage2_zero_test_seed_control.json").read_text())

    t0 = time.monotonic()
    ZERO_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    flat_cache = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    tr_idx = np.load(ART_DIR / "stage1_train_indices.npy")
    v26 = pd.read_csv(ROOT / "v26_massive_genomic_dataset.csv", usecols=["noncodingRNA"])
    tr_mirs = v26["noncodingRNA"].iloc[tr_idx].map(normalize_rna).to_numpy()

    forbidden_seed7 = {normalize_rna(s)[1:8] for s in MCGEARY_7_MIRNAS_DNA.values()}
    forbidden_seed6 = {normalize_rna(s)[1:7] for s in MCGEARY_7_MIRNAS_DNA.values()}
    keep_mask = np.array([(m[1:8] not in forbidden_seed7) and (m[1:7] not in forbidden_seed6) for m in tr_mirs], dtype=bool)
    n_before, n_purged, n_after = int(len(tr_mirs)), int((~keep_mask).sum()), int(keep_mask.sum())
    print(f"[ZeroSeedControl] Stage 1 train rows: {n_before:,} -> purged {n_purged:,} -> {n_after:,} kept.", flush=True)

    keep_t = torch.from_numpy(keep_mask)
    tr_purged = {k: v[keep_t].contiguous() for k, v in flat_cache["tr_flat"].items()}
    for k in ("t_tok", "m_tok"):
        tr_purged[k] = tr_purged[k].to(torch.long)
    for k in ("stem_mask", "physics_6", "physics_30_fixed", "y"):
        if k in tr_purged:
            tr_purged[k] = tr_purged[k].to(torch.float32)

    val_flat = {
        "t_tok": flat_cache["val_disj_flat"]["t_tok"].to(torch.long),
        "m_tok": flat_cache["val_disj_flat"]["m_tok"].to(torch.long),
        "stem_mask": flat_cache["val_disj_flat"]["stem_mask"].to(torch.float32),
        "physics_6": flat_cache["val_disj_flat"]["physics_6"].to(torch.float32),
        "physics_30_fixed": flat_cache["val_disj_flat"]["physics_30_fixed"].to(torch.float32),
        "y": flat_cache["val_disj_flat"]["y"].to(torch.float32),
    }

    mean_30, std_30 = tr_purged["physics_30_fixed"].mean(dim=0), tr_purged["physics_30_fixed"].std(dim=0).clamp(min=1e-6)
    mean_6, std_6 = tr_purged["physics_6"].mean(dim=0), tr_purged["physics_6"].std(dim=0).clamp(min=1e-6)
    pi_tr, bayes_shift = compute_bayes_params(tr_purged["y"].numpy(), pi_test=0.5)

    ng_lupi_ckpt = ZERO_CKPT_DIR / "zeroseed_student_lupi_6d_seed42.pt"
    dp_ckpt = ZERO_CKPT_DIR / "duplex_only_seed42.pt"
    if not (ng_lupi_ckpt.exists() and dp_ckpt.exists()):
        train_nograph_seed(
            seed=42, tr_flat=tr_purged, val_flat=val_flat, mean_30=mean_30, std_30=std_30, mean_6=mean_6, std_6=std_6,
            ckpt_dir=ZERO_CKPT_DIR, device=device, epochs=4, batch_size=512, physics30_key="physics_30_fixed",
            prefix="zeroseed", train_students=True,
        )
        train_duplex_only_seed(seed=42, tr_flat=tr_purged, val_flat=val_flat, ckpt_dir=ZERO_CKPT_DIR, device=device, epochs=4, batch_size=512)
    del flat_cache, tr_purged

    print("[ZeroSeedControl] Re-encoding Stage 2 Agarwal train/val & McGeary test windows...", flush=True)
    enc = Stage2WindowEncoder(device=device, nograph_ckpt=ng_lupi_ckpt, duplex_ckpt=dp_ckpt)
    tr_csr = _reencode_vienna_precomp(ART_DIR / "stage2_agarwal_train_csr_vienna.pt", enc, bayes_shift)
    va_csr = _reencode_vienna_precomp(ART_DIR / "stage2_agarwal_val_csr_vienna.pt", enc, bayes_shift)
    te_csr = _reencode_vienna_precomp(ART_DIR / "stage2_mcgeary_test_csr_vienna.pt", enc, bayes_shift)

    ds_tr, ds_va, ds_te = CSRUTRDataset(tr_csr), CSRUTRDataset(va_csr), CSRUTRDataset(te_csr)
    tr_ld = DataLoader(ds_tr, batch_size=256, shuffle=True, collate_fn=make_csr_collate_fn(ds_tr))
    va_ld = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_va))
    te_ld = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_te))

    seed_preds = []
    crit = nn.MSELoss()
    for s in (42, 43, 44):
        set_seed(s)
        model = GeoTarget3UTRRepressionNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
        best_r, best_sd = -1e9, None
        for _ in range(1, 21):
            model.train()
            for xb, mb, gb, yb in tr_ld:
                opt.zero_grad(set_to_none=True)
                p, _ = model(xb.to(device), mb.to(device), gb.to(device))
                loss = crit(p, yb.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            vpl, vtl = [], []
            with torch.no_grad():
                for xb, mb, gb, yb in va_ld:
                    p, _ = model(xb.to(device), mb.to(device), gb.to(device))
                    vpl.append(p.cpu().numpy())
                    vtl.append(yb.numpy())
            vr = float(pearsonr(np.concatenate(vtl), np.concatenate(vpl))[0])
            if vr > best_r:
                best_r = vr
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_sd)
        model.eval()
        tpl = []
        with torch.no_grad():
            for xb, mb, gb, _ in te_ld:
                p, _ = model(xb.to(device), mb.to(device), gb.to(device))
                tpl.append(p.cpu().numpy())
        seed_preds.append(np.concatenate(tpl).astype(np.float64))

    ens_p = np.mean(seed_preds, axis=0)
    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
    disj_m = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)

    def _m(yt: np.ndarray, yp: np.ndarray) -> dict:
        return {
            "pearson_r": float(pearsonr(yt, yp)[0]),
            "spearman_rho": float(spearmanr(yt, yp)[0]),
            "r2": float(r2_score(yt, yp)),
            "rmse": math.sqrt(float(mean_squared_error(yt, yp))),
            "auroc": float(roc_auc_score((yt < -0.05).astype(int), -yp)),
        }

    per_mir = {}
    for mir in sorted(df_s2["miRNA"].unique()):
        mm = (df_s2["miRNA"] == mir).to_numpy()
        per_mir[mir] = {
            "zero_seed_s1_r": float(pearsonr(y_test[mm], ens_p[mm])[0]),
            "baseline_s1_r": float(pearsonr(y_test[mm], df_s2["GeoTarget_3UTR"].to_numpy()[mm])[0]),
            "mirbind2_r": float(pearsonr(y_test[mm], df_s2["miRBind2_3UTR"].to_numpy()[mm])[0]),
            "zero_seed_s1_rho": float(spearmanr(y_test[mm], ens_p[mm])[0]),
            "baseline_s1_rho": float(spearmanr(y_test[mm], df_s2["GeoTarget_3UTR"].to_numpy()[mm])[0]),
            "mirbind2_rho": float(spearmanr(y_test[mm], df_s2["miRBind2_3UTR"].to_numpy()[mm])[0]),
        }

    return {
        "stage1_n_before_purge": n_before,
        "stage1_n_purged_7mir_seed6_seed7": n_purged,
        "stage1_n_after_purge": n_after,
        "pi_train_purged": pi_tr,
        "Full_McGeary2019_ZeroSeedS1": _m(y_test, ens_p),
        "Full_McGeary2019_BaselineS1": _m(y_test, df_s2["GeoTarget_3UTR"].to_numpy()),
        "Strictly_UTR_Disjoint_ZeroSeedS1": _m(y_test[disj_m], ens_p[disj_m]),
        "Strictly_UTR_Disjoint_BaselineS1": _m(y_test[disj_m], df_s2["GeoTarget_3UTR"].to_numpy()[disj_m]),
        "per_mirna": per_mir,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(48, os.cpu_count() or 16))
    torch.set_num_threads(workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not (OUT_DIR / "stage1_params_and_latency.json").exists():
        lat_res = run_latency_and_params_audit()
        tmp = OUT_DIR / "stage1_params_and_latency.json.tmp"
        tmp.write_text(json.dumps(lat_res, indent=2), encoding="utf-8")
        tmp.replace(OUT_DIR / "stage1_params_and_latency.json")
        print("[ParamsLatency] Saved stage1_params_and_latency.json", flush=True)

    zs_res = run_zero_test_seed_stage1_to_stage2_control(device=device)
    tmpz = OUT_DIR / "stage2_zero_test_seed_control.json.tmp"
    tmpz.write_text(json.dumps(zs_res, indent=2), encoding="utf-8")
    tmpz.replace(OUT_DIR / "stage2_zero_test_seed_control.json")
    print("[ZeroSeedControl] Saved stage2_zero_test_seed_control.json", flush=True)


if __name__ == "__main__":
    main()
