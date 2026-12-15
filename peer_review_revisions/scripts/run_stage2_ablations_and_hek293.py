#!/usr/bin/env python3
"""Stage 2 Peer-Review Revision Suite (Part B — Sharded & GPU/CPU Parallelizable):
Supports --task all | ablation_0..5 | 3000nt_hek293 | merge_ablations
so all 6 Stage-2 aggregator ablations + 3,000nt/HEK293FT run either in 1 GPU job (~4m)
or simultaneously across 7 parallel 48-core CPU SLURM tasks (~15m).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import STAGE2_CKPT_DIR
from unified_cleanroom.data.features import normalize_rna
from unified_cleanroom.data.stage2_dataset import (
    CSRUTRDataset,
    STRIDE,
    WINDOW_SIZE,
    _worker_fold_stem_chunk,
    build_mirna_seed_motifs,
    count_canonical_seeds_utr,
    load_dynamic_bayes_shift,
    make_csr_collate_fn,
    tokenize_rna_fixed,
    unpack_stem_bits,
)
from unified_cleanroom.models.geotarget_stage2 import (
    GeoTarget3UTRRepressionNet,
    Stage2WindowEncoder,
    _ensure_mirbind2_paths,
    load_mirbind2_v4_model,
)
from unified_cleanroom.train.trainer_stage1 import set_seed
from peer_review_revisions.scripts.run_stage2_biochem_and_stats import (
    BIOCHEM_JSON,
    _rev_comp_dna,
    _score_one_utr_biochem,
    compute_mcgeary_kd_dicts,
)

REV_DIR = ROOT / "peer_review_revisions"
OUT_DIR = REV_DIR / "outputs"
ABL_PART_DIR = OUT_DIR / "abl_parts"
ART_DIR = ROOT / "unified_cleanroom" / "data" / "artifacts"

HEK293_MIRNAS = {
    "mir122": "TGGAGTGTGACAATGGTGTTTG",
    "mir133": "TTGGTCCCCTTCAACCAGCTGT",
    "mir138": "AGCTGGTGTTGTGAATCAGGCCG",
    "mir145": "GTCCAGTTTTCCCAGGAATCCCT",
    "mir184": "TGGACGGAGAACTGATAAGGGT",
    "mir190a": "TGATATGTTTGATATATTAGGT",
    "mir200b": "TAATACTGCCTGGTAATGATGA",
    "mir216a": "TAATCTCAGCTGGCAACTGTGA",
    "mir217": "TACTGCATCAGGAACTGATTGGA",
    "mir219a": "TGATTGTCCAAACGCAATTCT",
    "mir375": "TTTGTTCGTTCGGCTCGCGTGA",
    "mir451a": "AAACCGTTACCATTACTGAGTT",
}

ABLATION_VARIANTS = [
    ("No_Gated_Additive", dict(use_conv=True, use_attn=True, use_add=False, use_max=True)),
    ("No_MultiHead_Attn", dict(use_conv=True, use_attn=False, use_add=True, use_max=True)),
    ("No_Max_Branch", dict(use_conv=True, use_attn=True, use_add=True, use_max=False)),
    ("No_Local_Conv1D", dict(use_conv=False, use_attn=True, use_add=True, use_max=True)),
    ("Gated_Additive_Only", dict(use_conv=True, use_attn=False, use_add=True, use_max=False)),
    ("Attention_Only", dict(use_conv=True, use_attn=True, use_add=False, use_max=False)),
]


class AblatableGeoTarget3UTRNet(nn.Module):
    def __init__(
        self,
        use_conv: bool = True,
        use_attn: bool = True,
        use_add: bool = True,
        use_max: bool = True,
        in_dim: int = 266,
        hidden_dim: int = 192,
        num_heads: int = 4,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.use_conv = use_conv
        self.use_attn = use_attn
        self.use_add = use_add
        self.use_max = use_max

        self.emb_norm = nn.LayerNorm(256)
        self.aux_norm = nn.LayerNorm(10)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        if use_conv:
            self.conv_ctx1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False)
            self.conv_norm1 = nn.LayerNorm(hidden_dim)
            self.conv_ctx2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, bias=False)
            self.conv_norm2 = nn.LayerNorm(hidden_dim)
            self.ctx_drop = nn.Dropout(dropout)

        fc_in = 4
        if use_attn:
            self.attn_heads = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, num_heads),
            )
            self.head_mix = nn.Parameter(torch.ones(num_heads) / num_heads)
            self.attn_out_norm = nn.LayerNorm(hidden_dim)
            fc_in += hidden_dim
        if use_add:
            self.add_gate = nn.Linear(hidden_dim, 64)
            self.add_val = nn.Linear(hidden_dim, 64)
            self.add_norm = nn.LayerNorm(64)
            fc_in += 64
        if use_max:
            self.max_proj = nn.Linear(hidden_dim, 64)
            self.max_norm = nn.LayerNorm(64)
            fc_in += 64

        self.head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x_win: torch.Tensor, mask: torch.Tensor, g_feats: torch.Tensor) -> torch.Tensor:
        m_float = mask.unsqueeze(-1).float()
        x_normed = torch.cat([self.emb_norm(x_win[..., :256]), self.aux_norm(x_win[..., 256:])], dim=-1)
        h = self.in_proj(x_normed) * m_float
        if self.use_conv:
            c1 = F.silu(self.conv_norm1(self.conv_ctx1(h.transpose(1, 2)).transpose(1, 2))) * m_float
            c2 = F.silu(self.conv_norm2(self.conv_ctx2(c1.transpose(1, 2)).transpose(1, 2))) * m_float
            h = (h + self.ctx_drop(0.5 * (c1 + c2))) * m_float
        parts: list[torch.Tensor] = []
        if self.use_attn:
            attn_logits = self.attn_heads(h).masked_fill(~mask.unsqueeze(-1), -1e9)
            attn_w = F.softmax(attn_logits, dim=1)
            head_w = F.softmax(self.head_mix, dim=0).view(1, 1, -1)
            comb = (attn_w * head_w).sum(dim=-1)
            parts.append(self.attn_out_norm((h * comb.unsqueeze(-1)).sum(dim=1)))
        if self.use_add:
            contrib = torch.sigmoid(self.add_gate(h)) * F.silu(self.add_val(h)) * m_float
            raw_sum = contrib.sum(dim=1)
            parts.append(self.add_norm(torch.sign(raw_sum) * torch.log1p(raw_sum.abs())))
        if self.use_max:
            h_max_in = self.max_proj(h).masked_fill(~mask.unsqueeze(-1), -1e9)
            parts.append(self.max_norm(h_max_in.amax(dim=1)))
        parts.append(g_feats)
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    r = float(pearsonr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    rho = float(spearmanr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    r2 = float(r2_score(y, p))
    yb = (y < -0.05).astype(int)
    auroc = float(roc_auc_score(yb, -p)) if (0 < yb.sum() < len(yb)) else 0.5
    return {
        "pearson_r": r,
        "spearman_rho": rho,
        "r2": r2,
        "r2_retention_pct": float(100.0 * r2 / (r * r)) if (r * r > 1e-8 and r2 > 0) else 0.0,
        "rmse": math.sqrt(float(mean_squared_error(y, p))),
        "auroc": auroc,
    }


def run_ablation_indices(indices: list[int], device: torch.device) -> None:
    ABL_PART_DIR.mkdir(parents=True, exist_ok=True)
    todo = [i for i in indices if not (ABL_PART_DIR / f"abl_{i}_{ABLATION_VARIANTS[i][0]}.json").exists()]
    if not todo:
        print("[Ablations] Requested ablation parts already exist.", flush=True)
        return

    tr_csr = torch.load(ART_DIR / "stage2_agarwal_train_csr.pt", map_location="cpu", weights_only=False)
    va_csr = torch.load(ART_DIR / "stage2_agarwal_val_csr.pt", map_location="cpu", weights_only=False)
    te_csr = torch.load(ART_DIR / "stage2_mcgeary_test_csr.pt", map_location="cpu", weights_only=False)
    ds_tr, ds_va, ds_te = CSRUTRDataset(tr_csr), CSRUTRDataset(va_csr), CSRUTRDataset(te_csr)
    tr_loader = DataLoader(ds_tr, batch_size=256, shuffle=True, collate_fn=make_csr_collate_fn(ds_tr))
    va_loader = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_va))
    te_loader = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_te))

    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
    disj_mask = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)

    for idx in todo:
        vname, kwargs = ABLATION_VARIANTS[idx]
        part_p = ABL_PART_DIR / f"abl_{idx}_{vname}.json"
        if part_p.exists():
            continue
        t_v = time.monotonic()
        seed_preds = []
        n_params = 0
        for s in (42, 43, 44):
            set_seed(s)
            model = AblatableGeoTarget3UTRNet(**kwargs).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
            crit = nn.MSELoss()
            best_r, best_sd = -1e9, None
            for _ in range(1, 21):
                model.train()
                for xb, mb, gb, yb in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(xb.to(device), mb.to(device), gb.to(device)), yb.to(device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                vp_l, vt_l = [], []
                with torch.no_grad():
                    for xb, mb, gb, yb in va_loader:
                        vp_l.append(model(xb.to(device), mb.to(device), gb.to(device)).cpu().numpy())
                        vt_l.append(yb.numpy())
                vp, vt = np.concatenate(vp_l), np.concatenate(vt_l)
                vr = float(pearsonr(vt, vp)[0]) if np.std(vp) > 1e-12 else 0.0
                if vr > best_r:
                    best_r = vr
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_sd)
            model.eval()
            tp_l = []
            with torch.no_grad():
                for xb, mb, gb, _ in te_loader:
                    tp_l.append(model(xb.to(device), mb.to(device), gb.to(device)).cpu().numpy())
            seed_preds.append(np.concatenate(tp_l).astype(np.float64))

        ens_p = np.mean(seed_preds, axis=0)
        res_v = {
            "trainable_params": int(n_params),
            "Full_McGeary2019": _metrics(y_test, ens_p),
            "Strictly_UTR_Disjoint": _metrics(y_test[disj_mask], ens_p[disj_mask]),
            "Seed42_Full": _metrics(y_test, seed_preds[0]),
            "Seed42_Disjoint": _metrics(y_test[disj_mask], seed_preds[0][disj_mask]),
            "elapsed_sec": round(time.monotonic() - t_v, 1),
        }
        tmp = part_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res_v, indent=2), encoding="utf-8")
        tmp.replace(part_p)
        print(f"[Ablation] {vname} saved ({res_v['elapsed_sec']}s): Full R2={res_v['Full_McGeary2019']['r2']:.4f}, Disj R2={res_v['Strictly_UTR_Disjoint']['r2']:.4f}", flush=True)


def merge_ablation_parts() -> None:
    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
    disj_mask = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)
    results = {
        "Full_GeoTarget_3UTR": {
            "trainable_params": 454781,
            "Full_McGeary2019": _metrics(y_test, df_s2["GeoTarget_3UTR"].to_numpy(dtype=np.float64)),
            "Strictly_UTR_Disjoint": _metrics(y_test[disj_mask], df_s2["GeoTarget_3UTR"].to_numpy(dtype=np.float64)[disj_mask]),
            "Seed42_Full": _metrics(y_test, df_s2["GeoTarget_3UTR_Seed42"].to_numpy(dtype=np.float64)),
            "Seed42_Disjoint": _metrics(y_test[disj_mask], df_s2["GeoTarget_3UTR_Seed42"].to_numpy(dtype=np.float64)[disj_mask]),
        }
    }
    for idx, (vname, _) in enumerate(ABLATION_VARIANTS):
        p = ABL_PART_DIR / f"abl_{idx}_{vname}.json"
        if p.exists():
            results[vname] = json.loads(p.read_text())
    if len(results) == 1 + len(ABLATION_VARIANTS):
        tmp = OUT_DIR / "stage2_aggregator_ablations.json.tmp"
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp.replace(OUT_DIR / "stage2_aggregator_ablations.json")
        print("[MergeAblations] Saved complete 7-variant stage2_aggregator_ablations.json", flush=True)


def _count_seeds_len(u: str, mir_u: str) -> tuple[int, int, int, int]:
    _, m8, m7m8, m7a1, m6 = build_mirna_seed_motifs(mir_u)
    used = np.zeros(len(u), dtype=bool)
    counts = [0, 0, 0, 0]
    for motif, code in ((m8, 0), (m7m8, 1), (m7a1, 2), (m6, 3)):
        mlen = len(motif)
        st = 0
        while True:
            idx = u.find(motif, st)
            if idx == -1:
                break
            if not used[idx:idx + mlen].any():
                used[idx:idx + mlen] = True
                counts[code] += 1
            st = idx + 1
    return counts[0], counts[1], counts[2], counts[3]


def _build_csr_arbitrary_maxlen(
    utr_seqs: list[str],
    mirna_seqs: list[str],
    labels: np.ndarray,
    window_encoder: Stage2WindowEncoder,
    bayes_log_shift: float,
    max_gene_len: int,
    num_workers: int = 16,
) -> dict:
    max_win = (max_gene_len - WINDOW_SIZE) // STRIDE + 1
    unique_utrs = list(dict.fromkeys(utr_seqs))
    utr_to_slice = {}
    for u in unique_utrs:
        s = normalize_rna(u)
        ulen = min(len(s), max_gene_len)
        s = s[:ulen]
        if ulen <= WINDOW_SIZE:
            wins, vlens, starts, ulen_eff = [s + "N" * (WINDOW_SIZE - ulen)], [min(ulen, WINDOW_SIZE)], [0], max(ulen, 1)
        else:
            starts = list(range(0, ulen - WINDOW_SIZE + 1, STRIDE))
            if starts[-1] + WINDOW_SIZE < ulen and len(starts) < max_win:
                starts.append(starts[-1] + STRIDE)
            starts = starts[:max_win]
            wins, vlens = [], []
            for st in starts:
                sub = s[st:st + WINDOW_SIZE]
                vl = len(sub)
                if vl < WINDOW_SIZE:
                    sub = sub + "N" * (WINDOW_SIZE - vl)
                wins.append(sub)
                vlens.append(vl)
            ulen_eff = ulen
        t_toks = np.stack([tokenize_rna_fixed(w, 50) for w in wins], axis=0)
        utr_to_slice[u] = (wins, np.array(vlens, dtype=np.int16), np.array(starts, dtype=np.int16), ulen_eff, t_toks)

    unique_mirs = list(dict.fromkeys(mirna_seqs))
    mir_info = {}
    for m in unique_mirs:
        mir_u, m_8mer, m_7m8, m_7a1, m_6mer = build_mirna_seed_motifs(m)
        mir_info[m] = (mir_u, tokenize_rna_fixed(mir_u, 26), m_8mer, m_7m8, m_7a1, m_6mer)

    n_pairs = len(utr_seqs)
    offsets = np.zeros(n_pairs + 1, dtype=np.int64)
    global_feats = np.zeros((n_pairs, 4), dtype=np.float32)
    for i in range(n_pairs):
        wins, _, _, ulen_eff, _ = utr_to_slice[utr_seqs[i]]
        offsets[i + 1] = offsets[i] + len(wins)
        mir_u = mir_info[mirna_seqs[i]][0]
        u_sub = normalize_rna(utr_seqs[i])[:max_gene_len]
        c8, c7m8, c7a1, c6 = count_canonical_seeds_utr(u_sub, mir_u) if max_gene_len <= 2000 else _count_seeds_len(u_sub, mir_u)
        seed_sum = 3.0 * c8 + 2.0 * c7m8 + 1.5 * c7a1 + 0.75 * c6
        global_feats[i, 0] = math.log1p(ulen_eff) / math.log1p(2000)
        global_feats[i, 1] = len(wins) / 79.0
        global_feats[i, 3] = float(seed_sum)

    total_win = int(offsets[-1])
    all_t_tok = np.empty((total_win, 50), dtype=np.uint8)
    all_m_tok = np.empty((total_win, 26), dtype=np.uint8)
    win_local_meta = np.empty((total_win, 6), dtype=np.float32)
    concat_to_id: dict[str, int] = {}
    unique_concats: list[str] = []
    win_cid = np.empty(total_win, dtype=np.int32)

    cur = 0
    for i in range(n_pairs):
        wins, vlens, starts, ulen_eff, t_toks = utr_to_slice[utr_seqs[i]]
        mir_u, m_tok, m_8mer, m_7m8, m_7a1, m_6mer = mir_info[mirna_seqs[i]]
        nw = len(wins)
        all_t_tok[cur:cur + nw] = t_toks
        all_m_tok[cur:cur + nw] = m_tok[None, :]
        for w_idx in range(nw):
            ws = wins[w_idx]
            vl, st = int(vlens[w_idx]), int(starts[w_idx])
            wv = ws[:vl]
            is8 = 1.0 if (m_8mer in wv) else 0.0
            is7m8 = 1.0 if (not is8 and (m_7m8 in wv)) else 0.0
            is7a1 = 1.0 if (not is8 and (m_7a1 in wv)) else 0.0
            is6 = 1.0 if (not is8 and not is7m8 and not is7a1 and (m_6mer in wv)) else 0.0
            center = min(float(ulen_eff), st + 0.5 * vl)
            rel_pos = center / max(float(ulen_eff), 50.0)
            dist_end = min(center, max(0.0, float(ulen_eff) - center))
            win_local_meta[cur + w_idx] = (is8, is7m8, is7a1, is6, rel_pos, math.exp(-dist_end / 300.0))
            cs = ws + mir_u
            cid = concat_to_id.get(cs)
            if cid is None:
                cid = len(unique_concats)
                concat_to_id[cs] = cid
                unique_concats.append(cs)
            win_cid[cur + w_idx] = cid
        cur += nw

    chunk_sz = max(256, (len(unique_concats) + num_workers * 8 - 1) // (num_workers * 8))
    chunks = [unique_concats[j:j + chunk_sz] for j in range(0, len(unique_concats), chunk_sz)]
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        stem_parts = list(ex.map(_worker_fold_stem_chunk, chunks))
    all_stem_bits = np.concatenate(stem_parts, axis=0)[win_cid]

    device = window_encoder.device
    emb_f16 = np.empty((total_win, 256), dtype=np.float16)
    aux_f16 = np.empty((total_win, 10), dtype=np.float16)
    bs = 2048 if device.type == "cuda" else 1024
    for s in range(0, total_win, bs):
        e = min(total_win, s + bs)
        stem_np = unpack_stem_bits(all_stem_bits[s:e])
        open_frac = 1.0 - stem_np.mean(axis=1)
        d_emb, z_np = window_encoder.encode_batch(
            torch.from_numpy(all_t_tok[s:e]).to(device),
            torch.from_numpy(all_m_tok[s:e]).to(device),
            torch.from_numpy(stem_np).to(device),
        )
        pb = 1.0 / (1.0 + np.exp(-(z_np - bayes_log_shift)))
        nls = -np.log(1.0 - np.clip(pb, 1e-6, 1.0 - 1e-6))
        emb_f16[s:e] = d_emb.astype(np.float16)
        aux_f16[s:e] = np.column_stack(
            [z_np, pb, nls, win_local_meta[s:e, 0], win_local_meta[s:e, 1], win_local_meta[s:e, 2], win_local_meta[s:e, 3], open_frac, win_local_meta[s:e, 4], win_local_meta[s:e, 5]]
        ).astype(np.float16)

    nls_all = aux_f16[:, 2].astype(np.float32)
    for i in range(n_pairs):
        global_feats[i, 2] = float(nls_all[int(offsets[i]):int(offsets[i + 1])].sum())
    return {"offsets": offsets, "emb_f16": emb_f16, "aux_f16": aux_f16, "global_feats": global_feats, "labels": labels.astype(np.float32)}


def _predict_3utr_ensemble(csr_dict: dict, device: torch.device) -> np.ndarray:
    ds = CSRUTRDataset(csr_dict)
    loader = DataLoader(ds, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds))
    seed_preds = []
    for s in (42, 43, 44):
        m = GeoTarget3UTRRepressionNet().to(device)
        m.load_state_dict(torch.load(STAGE2_CKPT_DIR / f"geotarget_3utr_seed{s}.pt", map_location=device, weights_only=True))
        m.eval()
        pl = []
        with torch.no_grad():
            for xb, mb, gb, _ in loader:
                p, _ = m(xb.to(device), mb.to(device), gb.to(device))
                pl.append(p.cpu().numpy())
        seed_preds.append(np.concatenate(pl).astype(np.float64))
    return np.mean(seed_preds, axis=0)


def run_3000nt_and_hek293(device: torch.device, workers: int) -> None:
    if (OUT_DIR / "stage2_3000nt_coverage.json").exists() and (OUT_DIR / "stage2_hek293ft_gse140218.json").exists():
        print("[3000nt+HEK293] Already completed.", flush=True)
        return

    _, bayes_shift = load_dynamic_bayes_shift()
    win_enc = Stage2WindowEncoder(device=device)

    if not (OUT_DIR / "stage2_3000nt_coverage.json").exists():
        df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
        df_long_tsv = pd.read_csv(
            ROOT / "GeneExpression_Repression_Experiment" / "data" / "reconstructed_test_set_long.tsv",
            sep="\t",
            usecols=["miRNA", "miRNA_sequence"],
        ).drop_duplicates(subset=["miRNA"])
        mir_seq_lookup = dict(zip(df_long_tsv["miRNA"], df_long_tsv["miRNA_sequence"]))
        gt2k_mask = (df_s2["UTR_sequence"].str.len() > 2000).to_numpy()
        sub_gt2k = df_s2[gt2k_mask].reset_index(drop=True)
        print(f"[3000nt] Re-encoding {len(sub_gt2k):,} McGeary2019 pairs (>2,000 nt) up to 3,000 nt...", flush=True)
        csr_3k_sub = _build_csr_arbitrary_maxlen(
            utr_seqs=sub_gt2k["UTR_sequence"].tolist(),
            mirna_seqs=[mir_seq_lookup[m] for m in sub_gt2k["miRNA"].tolist()],
            labels=sub_gt2k["log2fc"].to_numpy(dtype=np.float32),
            window_encoder=win_enc,
            bayes_log_shift=bayes_shift,
            max_gene_len=3000,
            num_workers=workers,
        )
        preds_3k_sub = _predict_3utr_ensemble(csr_3k_sub, device=device)
        preds_full_3k = df_s2["GeoTarget_3UTR"].to_numpy(dtype=np.float64).copy()
        preds_full_3k[gt2k_mask] = preds_3k_sub

        y_all = df_s2["log2fc"].to_numpy(dtype=np.float64)
        disj_m = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)
        len3k_res = {
            "n_pairs_gt_2000": int(gt2k_mask.sum()),
            "GT2000_subset_2000nt_cap": _metrics(y_all[gt2k_mask], df_s2["GeoTarget_3UTR"].to_numpy(dtype=np.float64)[gt2k_mask]),
            "GT2000_subset_3000nt_cap": _metrics(y_all[gt2k_mask], preds_3k_sub),
            "GT2000_subset_miRBind2_3000nt": _metrics(y_all[gt2k_mask], df_s2["miRBind2_3UTR"].to_numpy(dtype=np.float64)[gt2k_mask]),
            "Full54920_2000nt_cap": _metrics(y_all, df_s2["GeoTarget_3UTR"].to_numpy(dtype=np.float64)),
            "Full54920_3000nt_cap": _metrics(y_all, preds_full_3k),
            "Disjoint33446_2000nt_cap": _metrics(y_all[disj_m], df_s2["GeoTarget_3UTR"].to_numpy(dtype=np.float64)[disj_m]),
            "Disjoint33446_3000nt_cap": _metrics(y_all[disj_m], preds_full_3k[disj_m]),
        }
        tmp3k = OUT_DIR / "stage2_3000nt_coverage.json.tmp"
        tmp3k.write_text(json.dumps(len3k_res, indent=2), encoding="utf-8")
        tmp3k.replace(OUT_DIR / "stage2_3000nt_coverage.json")

    if (OUT_DIR / "stage2_hek293ft_gse140218.json").exists():
        return

    print("[HEK293FT] Loading GSE140218 batch-normalized logTPM and mapping ENST -> hg19 3' UTRs...", flush=True)
    with gzip.open(REV_DIR / "data" / "GSE140218_HEK293FT_transfection_logtpm_batchnormalized.txt.gz", "rt") as f:
        tpm_df = pd.read_csv(f, sep="\t", index_col=0)
    fc_mat = tpm_df.sub(tpm_df.mean(axis=1), axis=0)
    fc_mat["enst_base"] = [str(x).split(".")[0] for x in fc_mat.index]
    fc_mat = fc_mat.drop_duplicates(subset=["enst_base"])

    wide_df = pd.read_csv(
        ROOT / "GeneExpression_Repression_Experiment" / "data" / "reconstructed_test_set_wide.tsv",
        sep="\t",
        usecols=["RefSeq_ID", "UTR_sequence"],
    ).drop_duplicates(subset=["RefSeq_ID"])
    refseq_to_utr = dict(zip(wide_df["RefSeq_ID"].astype(str), wide_df["UTR_sequence"].astype(str)))

    enst_to_refseq: dict[str, str] = {}
    zip_p = ROOT / "GeneExpression_Repression_Experiment" / "data" / "stage1_raw" / "stage1_inputs.zip"
    with zipfile.ZipFile(zip_p, "r") as zf:
        with zf.open("data/id_map") as f_id:
            id_df = pd.read_csv(f_id, sep="\t", dtype=str).fillna("")
    for enst_raw, rs_a, rs_b in zip(
        id_df["hg19.knownToEnsembl.value"],
        id_df["hg19.knownToRefSeq.value"],
        id_df["hg19.kgXref.refseq"],
    ):
        eb = enst_raw.split(".")[0].strip()
        cand = rs_a.split(".")[0].strip() or rs_b.split(".")[0].strip()
        if eb and cand in refseq_to_utr and eb not in enst_to_refseq:
            enst_to_refseq[eb] = cand

    fc_mapped = fc_mat[fc_mat["enst_base"].isin(enst_to_refseq)].copy()
    fc_mapped["RefSeq_ID"] = fc_mapped["enst_base"].map(enst_to_refseq)
    fc_mapped = fc_mapped.drop_duplicates(subset=["RefSeq_ID"]).reset_index(drop=True)
    fc_mapped["UTR_sequence"] = fc_mapped["RefSeq_ID"].map(refseq_to_utr)

    mir_cols = [c for c in HEK293_MIRNAS.keys() if c in fc_mapped.columns]
    long_rows = []
    for mc in mir_cols:
        sub = fc_mapped[["enst_base", "RefSeq_ID", "UTR_sequence", mc]].dropna()
        for eb, rs, utr, val in zip(sub["enst_base"], sub["RefSeq_ID"], sub["UTR_sequence"], sub[mc]):
            long_rows.append((eb, rs, mc, HEK293_MIRNAS[mc], utr, float(val)))
    hek_df = pd.DataFrame(long_rows, columns=["ENST", "RefSeq_ID", "miRNA", "miRNA_sequence", "UTR_sequence", "log2fc"])
    print(f"[HEK293FT] Mapped {len(hek_df):,} pairs ({hek_df['miRNA'].nunique()} miRNAs x {hek_df['RefSeq_ID'].nunique():,} genes).", flush=True)

    ag_all_seeds = set(json.loads((ART_DIR / "stage2_agarwal_train_seeds.json").read_text())) | set(
        json.loads((ART_DIR / "stage2_agarwal_val_seeds.json").read_text())
    )
    ag_all_refseqs = set(json.loads((ART_DIR / "stage2_agarwal_train_refseqs.json").read_text())) | set(
        json.loads((ART_DIR / "stage2_agarwal_val_refseqs.json").read_text())
    )
    ag_all_utrs = set(json.loads((ART_DIR / "stage2_agarwal_train_utrs.json").read_text())) | set(
        json.loads((ART_DIR / "stage2_agarwal_val_utrs.json").read_text())
    )

    hek_df["seed7"] = hek_df["miRNA_sequence"].map(normalize_rna).str[1:8]
    hek_df["is_seed_disjoint_agarwal"] = ~hek_df["seed7"].isin(ag_all_seeds)
    hek_df["is_utr_disjoint_agarwal"] = (~hek_df["RefSeq_ID"].isin(ag_all_refseqs)) & (
        ~hek_df["UTR_sequence"].map(normalize_rna).isin(ag_all_utrs)
    )
    hek_df["is_4axis_disjoint_agarwal"] = hek_df["is_seed_disjoint_agarwal"] & hek_df["is_utr_disjoint_agarwal"]

    csr_hek = _build_csr_arbitrary_maxlen(
        utr_seqs=hek_df["UTR_sequence"].tolist(),
        mirna_seqs=hek_df["miRNA_sequence"].tolist(),
        labels=hek_df["log2fc"].to_numpy(dtype=np.float32),
        window_encoder=win_enc,
        bayes_log_shift=bayes_shift,
        max_gene_len=2000,
        num_workers=workers,
    )
    hek_df["GeoTarget_3UTR"] = _predict_3utr_ensemble(csr_hek, device=device)

    print("[HEK293FT] Running official miRBind2-3UTR V4 inference...", flush=True)
    from unified_cleanroom.eval.stage2_metrics import predict_mirbind2_v4
    hek_df["miRBind2_3UTR_V4"], _ = predict_mirbind2_v4(hek_df, device=device, tmp_dir=OUT_DIR, batch_size=128)

    print("[HEK293FT] Running official TargetScan 8.0 Biochemical CNN...", flush=True)
    hek_kds = compute_mcgeary_kd_dicts(HEK293_MIRNAS, kd_cutoff=0.0, cache_name="hek293_12mir_kd_dicts_full.json")
    biochem_params = json.loads(BIOCHEM_JSON.read_text())
    log_decay = float(biochem_params["log_decay"])
    site8_hek = {m: _rev_comp_dna(s[1:8]) + "A" for m, s in HEK293_MIRNAS.items()}
    b_tasks = [(utr, hek_kds[m], site8_hek[m], log_decay, -6.5) for m, utr in zip(hek_df["miRNA"].tolist(), hek_df["UTR_sequence"].tolist())]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        b_res = list(ex.map(_score_one_utr_biochem, b_tasks, chunksize=512))
    hek_df["TargetScan8_Biochem_log2"] = np.array([r[1] for r in b_res], dtype=np.float64)
    hek_df["full_utr_seed_stratum"] = [r[2] for r in b_res]
    hek_df.to_parquet(OUT_DIR / "hek293ft_gse140218_predictions.parquet", index=False)

    y_h = hek_df["log2fc"].to_numpy(dtype=np.float64)
    hek_cohorts = {
        "All_12_miRNAs_Full": np.ones(len(hek_df), dtype=bool),
        "Seed_Disjoint_Agarwal": hek_df["is_seed_disjoint_agarwal"].to_numpy(dtype=bool),
        "FourAxis_Seed_and_UTR_Disjoint": hek_df["is_4axis_disjoint_agarwal"].to_numpy(dtype=bool),
        "FourAxis_Strict_Seedless_NonCanonical": (
            hek_df["is_4axis_disjoint_agarwal"].to_numpy(dtype=bool) & (hek_df["full_utr_seed_stratum"] == "strict_seedless").to_numpy()
        ),
    }
    hek_summary: dict = {
        "n_total_pairs": int(len(hek_df)),
        "n_unique_genes": int(hek_df["RefSeq_ID"].nunique()),
        "unseen_seed_mirnas_vs_agarwal": sorted(hek_df[hek_df["is_seed_disjoint_agarwal"]]["miRNA"].unique().tolist()),
        "seen_seed_mirnas_vs_agarwal": sorted(hek_df[~hek_df["is_seed_disjoint_agarwal"]]["miRNA"].unique().tolist()),
        "cohorts": {},
        "per_mirna": [],
    }
    for cname, cm in hek_cohorts.items():
        if cm.sum() > 0:
            hek_summary["cohorts"][cname] = {
                "n_pairs": int(cm.sum()),
                "GeoTarget_3UTR": _metrics(y_h[cm], hek_df["GeoTarget_3UTR"].to_numpy()[cm]),
                "miRBind2_3UTR_V4": _metrics(y_h[cm], hek_df["miRBind2_3UTR_V4"].to_numpy()[cm]),
                "TargetScan8_BiochemCNN": _metrics(y_h[cm], hek_df["TargetScan8_Biochem_log2"].to_numpy()[cm]),
            }
    for m in sorted(hek_df["miRNA"].unique()):
        mm = (hek_df["miRNA"] == m).to_numpy()
        ym = y_h[mm]
        hek_summary["per_mirna"].append({
            "miRNA": m,
            "is_seed_disjoint_agarwal": bool(hek_df[mm]["is_seed_disjoint_agarwal"].iloc[0]),
            "n": int(mm.sum()),
            "gt_r": float(pearsonr(ym, hek_df["GeoTarget_3UTR"].to_numpy()[mm])[0]),
            "mb2_r": float(pearsonr(ym, hek_df["miRBind2_3UTR_V4"].to_numpy()[mm])[0]),
            "ts8_r": float(pearsonr(ym, hek_df["TargetScan8_Biochem_log2"].to_numpy()[mm])[0]),
            "gt_rho": float(spearmanr(ym, hek_df["GeoTarget_3UTR"].to_numpy()[mm])[0]),
            "mb2_rho": float(spearmanr(ym, hek_df["miRBind2_3UTR_V4"].to_numpy()[mm])[0]),
            "ts8_rho": float(spearmanr(ym, hek_df["TargetScan8_Biochem_log2"].to_numpy()[mm])[0]),
            "gt_r2": float(r2_score(ym, hek_df["GeoTarget_3UTR"].to_numpy()[mm])),
            "mb2_r2": float(r2_score(ym, hek_df["miRBind2_3UTR_V4"].to_numpy()[mm])),
            "ts8_r2": float(r2_score(ym, hek_df["TargetScan8_Biochem_log2"].to_numpy()[mm])),
        })
    pm_df = pd.DataFrame(hek_summary["per_mirna"])
    hek_summary["mirna_paired_tests_all12"] = {
        "GT_vs_miRBind2_r_wins": int((pm_df["gt_r"] > pm_df["mb2_r"]).sum()),
        "GT_vs_miRBind2_r_wilcoxon_p": float(wilcoxon(pm_df["gt_r"] - pm_df["mb2_r"]).pvalue),
        "GT_vs_miRBind2_rho_wins": int((pm_df["gt_rho"] > pm_df["mb2_rho"]).sum()),
        "GT_vs_miRBind2_rho_wilcoxon_p": float(wilcoxon(pm_df["gt_rho"] - pm_df["mb2_rho"]).pvalue),
        "GT_vs_miRBind2_r2_wins": int((pm_df["gt_r2"] > pm_df["mb2_r2"]).sum()),
        "GT_vs_miRBind2_r2_wilcoxon_p": float(wilcoxon(pm_df["gt_r2"] - pm_df["mb2_r2"]).pvalue),
    }
    tmph = OUT_DIR / "stage2_hek293ft_gse140218.json.tmp"
    tmph.write_text(json.dumps(hek_summary, indent=2), encoding="utf-8")
    tmph.replace(OUT_DIR / "stage2_hek293ft_gse140218.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(48, os.cpu_count() or 16))
    torch.set_num_threads(workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.task == "all":
        run_ablation_indices(list(range(len(ABLATION_VARIANTS))), device=device)
        merge_ablation_parts()
        run_3000nt_and_hek293(device=device, workers=min(16, workers))
    elif args.task.startswith("ablation_"):
        idx = int(args.task.split("_")[1])
        run_ablation_indices([idx], device=device)
        merge_ablation_parts()
    elif args.task == "3000nt_hek293":
        run_3000nt_and_hek293(device=device, workers=min(16, workers))
    elif args.task == "merge_ablations":
        merge_ablation_parts()


if __name__ == "__main__":
    main()
