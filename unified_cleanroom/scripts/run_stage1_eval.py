"""Stage 1 comprehensive evaluation, offline baselines, bootstrap/TOST/Holm, and error analysis."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader as PyGDataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unified_cleanroom.config import (
    BOOTSTRAP_RESAMPLES,
    KLIMENTOVA_LEGACY_PARQUET,
    KLIMENTOVA_TSV_PATH,
    MANAKOV_TSV_PATH,
    STAGE1_CKPT_DIR,
    STAGE1_DATA_DIR,
    STAGE1_DIR,
    STAGE1_SEEDS,
    STAGE1_SPLIT_MANIFEST,
    TOST_MARGIN,
    V26_DATASET_PATH,
    compute_bayes_params,
)
from unified_cleanroom.data.dataset import load_stage1_mirbench_pyg_data
from unified_cleanroom.data.features import classify_seed_type, normalize_rna
from unified_cleanroom.data.splits import check_leakage
from unified_cleanroom.eval.error_analysis import compute_stage1_error_analysis
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.baselines import (
    predict_canonical_seed_baseline,
    predict_deepexomir_v19_offline,
    predict_mirbench_cnn_offline,
    predict_mirbind2_offline,
    predict_physics6d_xgb_baseline,
    predict_viennarna_rnaduplex_baseline,
)
from unified_cleanroom.models.geotarget_stage1 import (
    DuplexOnlyModel,
    NoGraphModel,
    NoPhysicsModel,
)
from unified_cleanroom.train.trainer_stage1 import (
    eval_flat_model,
    eval_pyg_model,
    write_checkpoint_manifest,
)


def compute_d11_klimentova_reconciliation(df_klim: pd.DataFrame) -> dict:
    """Reconcile mirbench_v7 Klimentova2022_test against legacy klimentova_benchmark.parquet (D11)."""
    v7_pairs = set(
        zip(
            df_klim["gene"].map(normalize_rna),
            df_klim["noncodingRNA"].map(normalize_rna),
        )
    )
    if not KLIMENTOVA_LEGACY_PARQUET.exists():
        return {"available": False, "n_v7_rows": int(len(df_klim))}

    df_leg = pd.read_parquet(KLIMENTOVA_LEGACY_PARQUET)
    leg_pairs_all = list(
        zip(
            df_leg["target_seq"].map(normalize_rna),
            df_leg["mirna_seq"].map(normalize_rna),
        )
    )
    leg_pairs_uniq = set(leg_pairs_all)
    overlap_pairs = v7_pairs & leg_pairs_uniq

    v7_pos_pairs = set(
        zip(
            df_klim.loc[df_klim["label"] == 1, "gene"].map(normalize_rna),
            df_klim.loc[df_klim["label"] == 1, "noncodingRNA"].map(normalize_rna),
        )
    )
    v7_neg_pairs = set(
        zip(
            df_klim.loc[df_klim["label"] == 0, "gene"].map(normalize_rna),
            df_klim.loc[df_klim["label"] == 0, "noncodingRNA"].map(normalize_rna),
        )
    )

    return {
        "available": True,
        "mirbench_v7_rows": int(len(df_klim)),
        "mirbench_v7_unique_pairs": int(len(v7_pairs)),
        "legacy_parquet_rows": int(len(df_leg)),
        "legacy_parquet_unique_pairs": int(len(leg_pairs_uniq)),
        "shared_unique_pairs": int(len(overlap_pairs)),
        "shared_positive_pairs": int(len(overlap_pairs & v7_pos_pairs)),
        "shared_negative_pairs": int(len(overlap_pairs & v7_neg_pairs)),
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1 Eval] Device: {device}", flush=True)

    # 1. Verify split manifest & write SHA-256 checkpoint manifest
    manifest = json.loads(STAGE1_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    leak_info = check_leakage(root=PROJECT_ROOT, manifest_path=STAGE1_SPLIT_MANIFEST)
    print(f"[Stage 1 Eval] Leakage check passed: {leak_info}", flush=True)

    ckpt_manifest_path = write_checkpoint_manifest(STAGE1_CKPT_DIR)
    print(f"[Stage 1 Eval] Checkpoint manifest written: {ckpt_manifest_path}", flush=True)

    train_mirnas = json.loads((PROJECT_ROOT / manifest["train_mirnas_path"]).read_text(encoding="utf-8"))
    train_targets = json.loads((PROJECT_ROOT / manifest["train_targets_path"]).read_text(encoding="utf-8"))
    train_tgt_set = {normalize_rna(t) for t in train_targets}

    # 2. Load flat cache and raw miRBench TSVs
    fc = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu")
    tr_flat = fc["tr_flat"]
    val_flat = fc["val_disj_flat"]
    man_flat = fc["man_flat"]
    klim_flat = fc["klim_flat"]

    y_train_arr = tr_flat["y"].numpy().astype(int)
    pi_train, bayes_log_shift = compute_bayes_params(y_train_arr, pi_test=0.5)
    print(f"[Stage 1 Eval] Dynamic PI_TRAIN={pi_train:.6f}, BAYES_LOG_SHIFT={bayes_log_shift:.6f}", flush=True)

    df_man = pd.read_csv(MANAKOV_TSV_PATH, sep="\t")
    df_klim = pd.read_csv(KLIMENTOVA_TSV_PATH, sep="\t")
    d11_recon = compute_d11_klimentova_reconciliation(df_klim)

    assert np.array_equal(df_man["label"].to_numpy(dtype=int), man_flat["y"].numpy().astype(int))
    assert np.array_equal(df_klim["label"].to_numpy(dtype=int), klim_flat["y"].numpy().astype(int))

    # Build base prediction dataframe
    def build_meta_df(df_src: pd.DataFrame, ds_label: str) -> pd.DataFrame:
        tgts = df_src["gene"].astype(str).tolist()
        mirs = df_src["noncodingRNA"].astype(str).tolist()
        return pd.DataFrame(
            {
                "dataset": ds_label,
                "miRNA": [normalize_rna(m) for m in mirs],
                "target": [normalize_rna(t) for t in tgts],
                "label": df_src["label"].to_numpy(dtype=int),
                "is_target_disjoint_from_train": [
                    normalize_rna(t) not in train_tgt_set for t in tgts
                ],
                "seed_type": [classify_seed_type(t, m) for t, m in zip(tgts, mirs)],
            }
        )

    man_meta = build_meta_df(df_man, "Manakov2022_leftout")
    klim_meta = build_meta_df(df_klim, "Klimentova2022_test")
    n_man = len(man_meta)

    raw_preds: dict[str, np.ndarray] = {}
    cal_preds: dict[str, np.ndarray] = {}

    def register_calibrated(name: str, p_man_raw: np.ndarray, p_klim_raw: np.ndarray, do_shift: bool = True) -> None:
        raw_all = np.clip(np.concatenate([p_man_raw, p_klim_raw]).astype(np.float64), 0.0, 1.0)
        raw_preds[name] = raw_all
        if do_shift:
            cal_all = np.clip(apply_bayes_shift(raw_all, log_shift=bayes_log_shift), 0.0, 1.0)
        else:
            cal_all = raw_all
        cal_preds[name] = cal_all

    # 3. Evaluate trained Stage 1 NoGraph seeds (LUPI, Native, Teacher)
    avail_seeds = [
        s for s in STAGE1_SEEDS
        if (STAGE1_CKPT_DIR / f"nograph_student_lupi_6d_seed{s}.pt").exists()
    ]
    if len(avail_seeds) < 2:
        raise RuntimeError(f"Expected >=2 NoGraph seed checkpoints in {STAGE1_CKPT_DIR}, found {avail_seeds}")
    print(f"[Stage 1 Eval] Evaluating NoGraph seeds: {avail_seeds}", flush=True)

    lupi_m_list, lupi_k_list = [], []
    nat_m_list, nat_k_list = [], []
    for s in avail_seeds:
        m_lupi = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m_lupi.load_state_dict(
            torch.load(STAGE1_CKPT_DIR / f"nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True)
        )
        _, p_m, _ = eval_flat_model(m_lupi, man_flat, device, "physics_6")
        _, p_k, _ = eval_flat_model(m_lupi, klim_flat, device, "physics_6")
        lupi_m_list.append(p_m)
        lupi_k_list.append(p_k)
        register_calibrated(f"NoGraph_Seed{s}", p_m, p_k, do_shift=True)

        nat_path = STAGE1_CKPT_DIR / f"nograph_student_native_6d_seed{s}.pt"
        if nat_path.exists():
            m_nat = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
            m_nat.load_state_dict(torch.load(nat_path, map_location=device, weights_only=True))
            _, pn_m, _ = eval_flat_model(m_nat, man_flat, device, "physics_6")
            _, pn_k, _ = eval_flat_model(m_nat, klim_flat, device, "physics_6")
            nat_m_list.append(pn_m)
            nat_k_list.append(pn_k)
            if s == 42:
                register_calibrated("NoGraph_Native", pn_m, pn_k, do_shift=True)

        if s == 42:
            register_calibrated("NoGraph", p_m, p_k, do_shift=True)
            tea_path = STAGE1_CKPT_DIR / "nograph_teacher_30d_seed42.pt"
            if tea_path.exists():
                m_tea = NoGraphModel(physics_dim=30, dropout=0.25, aux_phys_dim=30).to(device)
                m_tea.load_state_dict(torch.load(tea_path, map_location=device, weights_only=True))
                _, pt_m, _ = eval_flat_model(m_tea, man_flat, device, "physics_30")
                _, pt_k, _ = eval_flat_model(m_tea, klim_flat, device, "physics_30")
                register_calibrated("NoGraph_Teacher30D", pt_m, pt_k, do_shift=True)

    register_calibrated(
        "NoGraph_Ensemble",
        np.mean(lupi_m_list, axis=0),
        np.mean(lupi_k_list, axis=0),
        do_shift=True,
    )
    if nat_m_list:
        register_calibrated(
            "NoGraph_Native_Ensemble",
            np.mean(nat_m_list, axis=0),
            np.mean(nat_k_list, axis=0),
            do_shift=True,
        )

    # 4. Evaluate DuplexOnly, FixedTeacher30D (+ FixedLUPI), and NoPhysics
    dup_ckpt = STAGE1_CKPT_DIR / "duplex_only_seed42.pt"
    m_dup = DuplexOnlyModel(dropout=0.25).to(device)
    m_dup.load_state_dict(torch.load(dup_ckpt, map_location=device, weights_only=True))
    _, pd_m, _ = eval_flat_model(m_dup, man_flat, device, None)
    _, pd_k, _ = eval_flat_model(m_dup, klim_flat, device, None)
    register_calibrated("DuplexOnly", pd_m, pd_k, do_shift=True)

    ft_ckpt = STAGE1_CKPT_DIR / "fixed_d5_teacher_30d_seed42.pt"
    m_ft = NoGraphModel(physics_dim=30, dropout=0.25, aux_phys_dim=30).to(device)
    m_ft.load_state_dict(torch.load(ft_ckpt, map_location=device, weights_only=True))
    _, pft_m, _ = eval_flat_model(m_ft, man_flat, device, "physics_30_fixed")
    _, pft_k, _ = eval_flat_model(m_ft, klim_flat, device, "physics_30_fixed")
    register_calibrated("FixedTeacher30D", pft_m, pft_k, do_shift=True)

    fl_ckpt = STAGE1_CKPT_DIR / "fixed_d5_student_lupi_6d_seed42.pt"
    if fl_ckpt.exists():
        m_fl = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m_fl.load_state_dict(torch.load(fl_ckpt, map_location=device, weights_only=True))
        _, pfl_m, _ = eval_flat_model(m_fl, man_flat, device, "physics_6")
        _, pfl_k, _ = eval_flat_model(m_fl, klim_flat, device, "physics_6")
        register_calibrated("NoGraph_FixedLUPI", pfl_m, pfl_k, do_shift=True)

    nophys_ckpt = STAGE1_CKPT_DIR / "no_physics_seed42.pt"
    man_pyg, klim_pyg = load_stage1_mirbench_pyg_data()
    man_loader = PyGDataLoader(man_pyg, batch_size=256, shuffle=False)
    klim_loader = PyGDataLoader(klim_pyg, batch_size=256, shuffle=False)
    m_np = NoPhysicsModel(dropout=0.25).to(device)
    m_np.load_state_dict(torch.load(nophys_ckpt, map_location=device, weights_only=True))
    _, pnp_m, _ = eval_pyg_model(m_np, man_loader, device)
    _, pnp_k, _ = eval_pyg_model(m_np, klim_loader, device)
    register_calibrated("NoPhysics", pnp_m, pnp_k, do_shift=True)

    # 5. Offline Domain & Literature Baselines
    print("[Stage 1 Eval] Running offline baselines...", flush=True)
    df_v26_seq = pd.read_csv(V26_DATASET_PATH, usecols=["gene", "noncodingRNA", "label"])
    tr_row_ids = tr_flat["row_id"].numpy()
    tr_genes_seq = df_v26_seq["gene"].iloc[tr_row_ids].to_numpy()
    tr_mirs_seq = df_v26_seq["noncodingRNA"].iloc[tr_row_ids].to_numpy()

    eval_tgts = np.concatenate([df_man["gene"].astype(str).to_numpy(), df_klim["gene"].astype(str).to_numpy()])
    eval_mirs = np.concatenate([df_man["noncodingRNA"].astype(str).to_numpy(), df_klim["noncodingRNA"].astype(str).to_numpy()])

    can_raw, can_cal = predict_canonical_seed_baseline(
        tr_genes_seq, tr_mirs_seq, y_train_arr, eval_tgts, eval_mirs, log_shift=bayes_log_shift
    )
    raw_preds["CanonicalSeed"] = can_raw
    cal_preds["CanonicalSeed"] = can_cal

    tr_duplex_e = tr_flat["physics_6"].numpy()[:, 1]
    rna_raw, rna_cal, _ = predict_viennarna_rnaduplex_baseline(
        tr_duplex_e, y_train_arr, eval_tgts, eval_mirs, log_shift=bayes_log_shift
    )
    raw_preds["ViennaRNA_RNAduplex"] = rna_raw
    cal_preds["ViennaRNA_RNAduplex"] = rna_cal

    x_tr_6d = tr_flat["physics_6"].numpy()
    x_va_6d = val_flat["physics_6"].numpy()
    y_va_arr = val_flat["y"].numpy().astype(int)
    x_eval_6d = np.concatenate([man_flat["physics_6"].numpy(), klim_flat["physics_6"].numpy()], axis=0)
    p6_raw, p6_cal = predict_physics6d_xgb_baseline(
        x_tr_6d, y_train_arr, x_va_6d, y_va_arr, x_eval_6d, log_shift=bayes_log_shift, seed=42
    )
    raw_preds["Physics6D"] = p6_raw
    cal_preds["Physics6D"] = p6_cal

    mirbind2_probs = predict_mirbind2_offline(eval_tgts, eval_mirs, device=device)
    cal_preds["miRBind2"] = mirbind2_probs

    mirbenchcnn_probs = predict_mirbench_cnn_offline(eval_tgts, eval_mirs)
    cal_preds["miRBenchCNN"] = mirbenchcnn_probs

    deepexomir_probs, deepexomir_meta = predict_deepexomir_v19_offline(eval_tgts, eval_mirs, device=device)
    cal_preds["DeepExoMir_v19"] = deepexomir_probs

    # 6. Assemble stage1_predictions.parquet
    pred_df = pd.concat([man_meta, klim_meta], ignore_index=True)
    model_order = list(cal_preds.keys())
    for m_name in model_order:
        pred_df[f"prob_{m_name}"] = cal_preds[m_name]
        if m_name in raw_preds:
            pred_df[f"raw_prob_{m_name}"] = raw_preds[m_name]

    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = STAGE1_DIR / "stage1_predictions.parquet"
    pred_df.to_parquet(parquet_path, index=False)
    print(f"[Stage 1 Eval] Saved {parquet_path} (shape={pred_df.shape})", flush=True)

    # 7. Compute stage1_metrics.json
    cohort_masks = {
        "Manakov2022_leftout": (pred_df["dataset"] == "Manakov2022_leftout").to_numpy(),
        "Manakov2022_leftout_target_disjoint": (
            (pred_df["dataset"] == "Manakov2022_leftout") & pred_df["is_target_disjoint_from_train"].astype(bool)
        ).to_numpy(),
        "Klimentova2022_test": (pred_df["dataset"] == "Klimentova2022_test").to_numpy(),
        "Klimentova2022_test_target_disjoint": (
            (pred_df["dataset"] == "Klimentova2022_test") & pred_df["is_target_disjoint_from_train"].astype(bool)
        ).to_numpy(),
    }

    cohorts_dict: dict[str, dict] = {}
    for c_name, mask in cohort_masks.items():
        y_c = pred_df.loc[mask, "label"].to_numpy(dtype=int)
        c_models: dict[str, dict] = {}
        for m_name in model_order:
            p_c = pred_df.loc[mask, f"prob_{m_name}"].to_numpy(dtype=float)
            rp_col = f"raw_prob_{m_name}"
            rp_c = pred_df.loc[mask, rp_col].to_numpy(dtype=float) if rp_col in pred_df.columns else None
            c_models[m_name] = evaluate_stage1_metrics(y_c, p_c, raw_prob=rp_c)
        cohorts_dict[c_name] = c_models

    # Multi-seed summary metadata (outside "cohorts")
    seed_man_aps = [cohorts_dict["Manakov2022_leftout"][f"NoGraph_Seed{s}"]["aps"] for s in avail_seeds]
    seed_klim_aps = [cohorts_dict["Klimentova2022_test"][f"NoGraph_Seed{s}"]["aps"] for s in avail_seeds]

    metrics_payload = {
        "cohorts": cohorts_dict,
        "pi_train": float(pi_train),
        "bayes_log_shift": float(bayes_log_shift),
        "nograph_seeds": avail_seeds,
        "nograph_multiseed_summary": {
            "n_seeds": len(avail_seeds),
            "manakov_aps_mean": float(np.mean(seed_man_aps)),
            "manakov_aps_sd": float(np.std(seed_man_aps, ddof=1)) if len(seed_man_aps) > 1 else 0.0,
            "klimentova_aps_mean": float(np.mean(seed_klim_aps)),
            "klimentova_aps_sd": float(np.std(seed_klim_aps, ddof=1)) if len(seed_klim_aps) > 1 else 0.0,
        },
        "deepexomir_v19_metadata": deepexomir_meta,
        "d11_klimentova_reconciliation": d11_recon,
    }
    metrics_path = STAGE1_DIR / "stage1_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[Stage 1 Eval] Saved {metrics_path}", flush=True)

    # 8. Paired clustered bootstraps (B = 2000), TOST, and Holm-Bonferroni
    print(f"[Stage 1 Eval] Running B={BOOTSTRAP_RESAMPLES} miRNA- and target-clustered bootstraps...", flush=True)
    man_sub = pred_df[pred_df["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    y_man = man_sub["label"].to_numpy(dtype=int)

    comparisons = [
        ("NoGraph_vs_miRBind2", "NoGraph", "miRBind2"),
        ("NoGraph_Ensemble_vs_miRBind2", "NoGraph_Ensemble", "miRBind2"),
        ("NoGraph_vs_DuplexOnly", "NoGraph", "DuplexOnly"),
        ("NoGraph_vs_NoPhysics", "NoGraph", "NoPhysics"),
        ("NoGraph_vs_FixedTeacher30D", "NoGraph", "FixedTeacher30D"),
        ("NoGraph_vs_NoGraph_Native", "NoGraph", "NoGraph_Native"),
        ("NoGraph_vs_miRBenchCNN", "NoGraph", "miRBenchCNN"),
        ("NoGraph_vs_Physics6D", "NoGraph", "Physics6D"),
    ]

    mir_boot: dict[str, dict] = {}
    tgt_boot: dict[str, dict] = {}
    raw_p_mir: dict[str, float] = {}
    raw_p_tgt: dict[str, float] = {}

    for comp_key, m_a, m_b in comparisons:
        pa = man_sub[f"prob_{m_a}"].to_numpy(dtype=float)
        pb = man_sub[f"prob_{m_b}"].to_numpy(dtype=float)
        res_mir = clustered_bootstrap_comparison(
            y_man, pa, pb, man_sub["miRNA"], n_bootstrap=BOOTSTRAP_RESAMPLES, seed=42, tost_margin=TOST_MARGIN
        )
        res_tgt = clustered_bootstrap_comparison(
            y_man, pa, pb, man_sub["target"], n_bootstrap=BOOTSTRAP_RESAMPLES, seed=42, tost_margin=TOST_MARGIN
        )
        mir_boot[comp_key] = res_mir
        tgt_boot[comp_key] = res_tgt
        raw_p_mir[comp_key] = res_mir["p_raw_aps"]
        raw_p_tgt[comp_key] = res_tgt["p_raw_aps"]

    holm_mir = holm_bonferroni(raw_p_mir)
    holm_tgt = holm_bonferroni(raw_p_tgt)
    for comp_key in mir_boot:
        mir_boot[comp_key]["p_holm_aps"] = holm_mir[comp_key]
        tgt_boot[comp_key]["p_holm_aps"] = holm_tgt[comp_key]

    bootstrap_payload = {
        "n_bootstrap": int(BOOTSTRAP_RESAMPLES),
        "tost_margin": float(TOST_MARGIN),
        "bootstrap": {
            "Manakov2022_leftout_mirna_clustered": mir_boot,
            "Manakov2022_leftout_target_clustered": tgt_boot,
        },
        "tost": {
            "margin_aps": float(TOST_MARGIN),
            "NoGraph_vs_miRBind2_mirna_p_tost": mir_boot["NoGraph_vs_miRBind2"]["p_tost_equiv_aps"],
            "NoGraph_Ensemble_vs_miRBind2_mirna_p_tost": mir_boot["NoGraph_Ensemble_vs_miRBind2"]["p_tost_equiv_aps"],
            "NoGraph_vs_miRBind2_target_p_tost": tgt_boot["NoGraph_vs_miRBind2"]["p_tost_equiv_aps"],
            "NoGraph_Ensemble_vs_miRBind2_target_p_tost": tgt_boot["NoGraph_Ensemble_vs_miRBind2"]["p_tost_equiv_aps"],
        },
        "holm": {
            "mirna_clustered_aps_adjusted": holm_mir,
            "target_clustered_aps_adjusted": holm_tgt,
        },
    }
    boot_path = STAGE1_DIR / "stage1_bootstrap.json"
    boot_path.write_text(json.dumps(bootstrap_payload, indent=2), encoding="utf-8")
    print(f"[Stage 1 Eval] Saved {boot_path}", flush=True)

    # 9. Error analysis: seed strata + Klimentova seen-miRNA breakdown + D11 reconciliation
    err_payload = compute_stage1_error_analysis(pred_df, model_order, train_mirnas)
    err_payload["d11_klimentova_reconciliation"] = d11_recon
    err_path = STAGE1_DIR / "stage1_error_analysis.json"
    err_path.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
    print(f"[Stage 1 Eval] Saved {err_path}", flush=True)


if __name__ == "__main__":
    main()
