#!/usr/bin/env python3
"""Single-socket sharded accelerator reusing run_stage2_ablations_and_hek293 primitives:
- --mode abl_seed --id <0..17>: trains 1 (variant, seed) pair on 16 single-socket threads (~10m)
- --mode abl_merge: merges 18 seed .npy predictions into stage2_aggregator_ablations.json
- --mode hek_mir --id <0..11>: encodes & scores 1 HEK293FT miRNA (~7.5k pairs, ~3.5m)
- --mode hek_merge: merges all 12 HEK293FT miRNA shards into stage2_hek293ft_gse140218.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.data.features import normalize_rna
from unified_cleanroom.data.stage2_dataset import CSRUTRDataset, load_dynamic_bayes_shift, make_csr_collate_fn
from unified_cleanroom.models.geotarget_stage2 import Stage2WindowEncoder, _ensure_mirbind2_paths, load_mirbind2_v4_model
from unified_cleanroom.train.trainer_stage1 import set_seed
from peer_review_revisions.scripts.run_stage2_biochem_and_stats import (
    BIOCHEM_JSON, _rev_comp_dna, _score_one_utr_biochem, compute_mcgeary_kd_dicts,
)
from peer_review_revisions.scripts.run_stage2_ablations_and_hek293 import (
    ABL_PART_DIR, ABLATION_VARIANTS, ART_DIR, HEK293_MIRNAS, OUT_DIR, REV_DIR,
    AblatableGeoTarget3UTRNet, _build_csr_arbitrary_maxlen, _metrics, _predict_3utr_ensemble, merge_ablation_parts,
)

FAST_DIR = OUT_DIR / "fast_shards"


def run_one_abl_seed(task_id: int) -> None:
    FAST_DIR.mkdir(parents=True, exist_ok=True)
    v_idx = task_id // 3
    seed = (42, 43, 44)[task_id % 3]
    vname, kwargs = ABLATION_VARIANTS[v_idx]
    out_npy = FAST_DIR / f"abl_{v_idx}_{vname}_seed{seed}.npy"
    meta_json = FAST_DIR / f"abl_{v_idx}_{vname}_meta.json"
    if out_npy.exists():
        return

    t0 = time.monotonic()
    tr_csr = torch.load(ART_DIR / "stage2_agarwal_train_csr.pt", map_location="cpu", weights_only=False)
    va_csr = torch.load(ART_DIR / "stage2_agarwal_val_csr.pt", map_location="cpu", weights_only=False)
    te_csr = torch.load(ART_DIR / "stage2_mcgeary_test_csr.pt", map_location="cpu", weights_only=False)
    ds_tr, ds_va, ds_te = CSRUTRDataset(tr_csr), CSRUTRDataset(va_csr), CSRUTRDataset(te_csr)
    tr_ld = DataLoader(ds_tr, batch_size=256, shuffle=True, collate_fn=make_csr_collate_fn(ds_tr))
    va_ld = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_va))
    te_ld = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_te))

    set_seed(seed)
    model = AblatableGeoTarget3UTRNet(**kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
    crit = nn.MSELoss()
    best_r, best_sd = -1e9, None
    for _ in range(1, 21):
        model.train()
        for xb, mb, gb, yb in tr_ld:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, mb, gb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        vpl, vtl = [], []
        with torch.no_grad():
            for xb, mb, gb, yb in va_ld:
                vpl.append(model(xb, mb, gb).numpy())
                vtl.append(yb.numpy())
        vp, vt = np.concatenate(vpl), np.concatenate(vtl)
        vr = float(pearsonr(vt, vp)[0]) if np.std(vp) > 1e-12 else 0.0
        if vr > best_r:
            best_r = vr
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()
    tpl = []
    with torch.no_grad():
        for xb, mb, gb, _ in te_ld:
            tpl.append(model(xb, mb, gb).numpy())
    tmp = FAST_DIR / f"abl_{v_idx}_{vname}_seed{seed}.tmp.npy"
    np.save(tmp, np.concatenate(tpl).astype(np.float64))
    tmp.replace(out_npy)
    if seed == 42:
        meta_json.write_text(json.dumps({"trainable_params": int(n_params), "elapsed_s42": round(time.monotonic() - t0, 1)}))
    print(f"[FastAbl] {vname} seed={seed} finished in {time.monotonic()-t0:.1f}s (best Val r={best_r:.4f})", flush=True)


def try_merge_fast_abl() -> None:
    ABL_PART_DIR.mkdir(parents=True, exist_ok=True)
    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
    disj_m = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)
    for v_idx, (vname, kwargs) in enumerate(ABLATION_VARIANTS):
        part_p = ABL_PART_DIR / f"abl_{v_idx}_{vname}.json"
        if part_p.exists():
            continue
        npys = [FAST_DIR / f"abl_{v_idx}_{vname}_seed{s}.npy" for s in (42, 43, 44)]
        if all(p.exists() for p in npys):
            sp = [np.load(p) for p in npys]
            ens_p = np.mean(sp, axis=0)
            n_params = sum(p.numel() for p in AblatableGeoTarget3UTRNet(**kwargs).parameters() if p.requires_grad)
            res_v = {
                "trainable_params": int(n_params),
                "Full_McGeary2019": _metrics(y_test, ens_p),
                "Strictly_UTR_Disjoint": _metrics(y_test[disj_m], ens_p[disj_m]),
                "Seed42_Full": _metrics(y_test, sp[0]),
                "Seed42_Disjoint": _metrics(y_test[disj_m], sp[0][disj_m]),
            }
            tmp = part_p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res_v, indent=2))
            tmp.replace(part_p)
    merge_ablation_parts()


def run_one_hek_mirna(mir_idx: int, workers: int) -> None:
    FAST_DIR.mkdir(parents=True, exist_ok=True)
    mir_names = sorted(HEK293_MIRNAS.keys())
    mc = mir_names[mir_idx]
    out_pq = FAST_DIR / f"hek_mir_{mir_idx}_{mc}.parquet"
    if out_pq.exists():
        return

    t0 = time.monotonic()
    with gzip.open(REV_DIR / "data" / "GSE140218_HEK293FT_transfection_logtpm_batchnormalized.txt.gz", "rt") as f:
        tpm_df = pd.read_csv(f, sep="\t", index_col=0)
    fc_mat = tpm_df.sub(tpm_df.mean(axis=1), axis=0)
    fc_mat["enst_base"] = [str(x).split(".")[0] for x in fc_mat.index]
    fc_mat = fc_mat.drop_duplicates(subset=["enst_base"])

    wide_df = pd.read_csv(
        ROOT / "GeneExpression_Repression_Experiment" / "data" / "reconstructed_test_set_wide.tsv",
        sep="\t", usecols=["RefSeq_ID", "UTR_sequence"],
    ).drop_duplicates(subset=["RefSeq_ID"])
    refseq_to_utr = dict(zip(wide_df["RefSeq_ID"].astype(str), wide_df["UTR_sequence"].astype(str)))

    enst_to_refseq: dict[str, str] = {}
    with zipfile.ZipFile(ROOT / "GeneExpression_Repression_Experiment" / "data" / "stage1_raw" / "stage1_inputs.zip", "r") as zf:
        with zf.open("data/id_map") as f_id:
            id_df = pd.read_csv(f_id, sep="\t", dtype=str).fillna("")
    for enst_raw, rs_a, rs_b in zip(id_df["hg19.knownToEnsembl.value"], id_df["hg19.knownToRefSeq.value"], id_df["hg19.kgXref.refseq"]):
        eb = enst_raw.split(".")[0].strip()
        cand = rs_a.split(".")[0].strip() or rs_b.split(".")[0].strip()
        if eb and cand in refseq_to_utr and eb not in enst_to_refseq:
            enst_to_refseq[eb] = cand

    fc_mapped = fc_mat[fc_mat["enst_base"].isin(enst_to_refseq)].copy()
    fc_mapped["RefSeq_ID"] = fc_mapped["enst_base"].map(enst_to_refseq)
    fc_mapped = fc_mapped.drop_duplicates(subset=["RefSeq_ID"]).reset_index(drop=True)
    fc_mapped["UTR_sequence"] = fc_mapped["RefSeq_ID"].map(refseq_to_utr)

    sub = fc_mapped[["enst_base", "RefSeq_ID", "UTR_sequence", mc]].dropna()
    hek_df = pd.DataFrame({
        "ENST": sub["enst_base"].astype(str),
        "RefSeq_ID": sub["RefSeq_ID"].astype(str),
        "miRNA": mc,
        "miRNA_sequence": HEK293_MIRNAS[mc],
        "UTR_sequence": sub["UTR_sequence"].astype(str),
        "log2fc": sub[mc].astype(float),
    }).reset_index(drop=True)

    _, bayes_shift = load_dynamic_bayes_shift()
    win_enc = Stage2WindowEncoder(device=torch.device("cpu"))
    csr_hek = _build_csr_arbitrary_maxlen(
        utr_seqs=hek_df["UTR_sequence"].tolist(),
        mirna_seqs=hek_df["miRNA_sequence"].tolist(),
        labels=hek_df["log2fc"].to_numpy(dtype=np.float32),
        window_encoder=win_enc,
        bayes_log_shift=bayes_shift,
        max_gene_len=2000,
        num_workers=workers,
    )
    hek_df["GeoTarget_3UTR"] = _predict_3utr_ensemble(csr_hek, device=torch.device("cpu"))

    from unified_cleanroom.eval.stage2_metrics import predict_mirbind2_v4
    hek_df["miRBind2_3UTR_V4"], _ = predict_mirbind2_v4(hek_df, device=torch.device("cpu"), tmp_dir=FAST_DIR, batch_size=128)

    hek_kd = compute_mcgeary_kd_dicts({mc: HEK293_MIRNAS[mc]}, kd_cutoff=0.0, cache_name=f"hek_kd_{mc}.json")
    log_decay = float(json.loads(BIOCHEM_JSON.read_text())["log_decay"])
    site8 = _rev_comp_dna(HEK293_MIRNAS[mc][1:8]) + "A"
    b_tasks = [(utr, hek_kd[mc], site8, log_decay, -6.5) for utr in hek_df["UTR_sequence"].tolist()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        b_res = list(ex.map(_score_one_utr_biochem, b_tasks, chunksize=256))
    hek_df["TargetScan8_Biochem_log2"] = np.array([r[1] for r in b_res], dtype=np.float64)
    hek_df["full_utr_seed_stratum"] = [r[2] for r in b_res]

    tmp = out_pq.with_suffix(".tmp.parquet")
    hek_df.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    print(f"[FastHEK] {mc} ({len(hek_df):,} genes) finished in {time.monotonic()-t0:.1f}s!", flush=True)


def try_merge_hek() -> None:
    if (OUT_DIR / "stage2_hek293ft_gse140218.json").exists():
        return
    mir_names = sorted(HEK293_MIRNAS.keys())
    pqs = [FAST_DIR / f"hek_mir_{i}_{m}.parquet" for i, m in enumerate(mir_names)]
    if not all(p.exists() for p in pqs):
        return
    hek_df = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)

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
    print("[FastHEK] Merged all 12 miRNAs into stage2_hek293ft_gse140218.json!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--id", type=int, default=0)
    args = ap.parse_args()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    torch.set_num_threads(threads)
    if args.mode == "abl_seed":
        run_one_abl_seed(args.id)
        try_merge_fast_abl()
    elif args.mode == "abl_merge":
        try_merge_fast_abl()
    elif args.mode == "hek_mir":
        run_one_hek_mirna(args.id, workers=threads)
        try_merge_hek()
    elif args.mode == "hek_merge":
        try_merge_hek()


if __name__ == "__main__":
    main()
