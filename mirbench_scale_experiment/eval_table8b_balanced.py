#!/usr/bin/env python3
"""Table 8B Round-3 Forensic Rebuild — ZERO inner-join bias:
Part A: Complete 1:1 balanced miRBench v5 evaluation (Zenodo 14501607):
  - Klimentova2022_test (N = 954, pi = 0.500)
  - Hejret2023_test     (N = 965, pi ~ 0.500)
  - Manakov2022_test    (N = 327,129, pi ~ 0.500)
  Audits exact (miRNA, target), target-sequence, and gene_cluster_ID overlap against our
  2.17M miRBench v7 train split, then evaluates MB-NoGraph (4-seed & Seed42), MB-DuplexOnly,
  v26-NoGraph, official v5 miRBind2, v7-retrained miRBind2 (if present), and miRBenchCNN
  directly on complete balanced v5 alongside DeepExoMir v19, DeepExoMir-Lite, DeepExoMir_noRNALM,
  InteractionAwareModel, TargetNet, TargetScanCNN, and miRNA_CNN_Hejret2023.
Part B: Native Zenodo 20612339 checkpoints (TargetScanCnn_McGeary2019,
  InteractionAwareModel_Yang2024, TargetNet_Min2021) scored directly on all 4 complete
  balanced miRBench v7 test sets (Manakov_leftout 20,054, Klimentova 954, Hejret 1,018,
  Manakov_test 324,171 + cluster-disjoint subset).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import RNA
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _extra_sp in (
    ROOT / "ExternalBenchmarks" / "apptainer_python_packages_prob" / "lib" / "python3.10" / "site-packages",
    ROOT / "GeoTarget-RNA-Probabilistic-Optimized" / "apptainer_packages",
):
    if str(_extra_sp) not in sys.path:
        sys.path.append(str(_extra_sp))

from unified_cleanroom.config import MIRBIND2_CKPT_PATH, MIRBIND2_CODE_DIR, STAGE1_CKPT_DIR, STAGE1_DATA_DIR, STAGE1_DIR
from unified_cleanroom.data.features import extract_canonical_physics_6d, normalize_rna
from unified_cleanroom.data.stage2_dataset import tokenize_rna_fixed
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.baselines import predict_mirbench_cnn_offline
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import eval_flat_model
from mirbench_scale_experiment.train_mirbind2_v7 import encode_pairwise_indices_vectorized
from mirbench_scale_experiment.train_mirbind2_v7_ddp import FastPairwiseOneHotWrapper
from sklearn.metrics import average_precision_score, roc_auc_score

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_DIR = EXP_DIR / "cache"
CKPT_DIR = EXP_DIR / "outputs" / "checkpoints"
OUT_DIR = EXP_DIR / "outputs"
DX_SCORES_DIR = ROOT / "Experimentation_Distillation" / "models" / "DeepExoMir" / "manuscript" / "BiB_submission" / "baseline_scores"

MANAKOV_TRAIN_TSV = EXP_DIR / "data" / "Manakov2022_train.tsv"
V7_MANAKOV_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_eCLIP_Manakov2022/test/dataset.tsv")
V7_HEJRET_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_CLASH_Hejret2023/test/dataset.tsv")

ZENODO_20612339_DIR = Path.home() / ".miRBench" / "models" / "20612339"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _worker_fold_v5_chunk(pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Stage-1 stem_mask [N, 50] and canonical 6D physics [N, 6] for (target_u, mirna_u)."""
    n = len(pairs)
    stems = np.zeros((n, 50), dtype=np.float32)
    phys6 = np.zeros((n, 6), dtype=np.float32)
    for i, (t_u, m_u) in enumerate(pairs):
        t50 = (t_u[:50] + "N" * max(0, 50 - len(t_u)))
        seq_cat = t50 + m_u
        st, _ = RNA.fold_compound(seq_cat).mfe()
        stack: list[int] = []
        for idx_c, ch in enumerate(st):
            if ch == "(":
                stack.append(idx_c)
            elif ch == ")" and stack:
                j = stack.pop()
                if idx_c < 50 and j < 50 and abs(idx_c - j) > 1:
                    stems[i, idx_c] = 1.0
                    stems[i, j] = 1.0
        g_clean = t_u.rstrip("N")
        if len(g_clean) < 8:
            g_clean = t50.replace("N", "A")
        phys6[i] = extract_canonical_physics_6d(g_clean, m_u)
    return stems, phys6


def _build_v5_flat_dict(
    df_v5: pd.DataFrame,
    v7_lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    workers: int = 32,
    tag: str = "",
) -> dict:
    t0 = time.monotonic()
    n = len(df_v5)
    t_rna = df_v5["gene"].astype(str).map(normalize_rna).tolist()
    m_rna = df_v5["noncodingRNA"].astype(str).map(normalize_rna).tolist()
    y = df_v5["label"].to_numpy(dtype=np.float32)

    t_tok = np.stack([tokenize_rna_fixed(s, 50) for s in t_rna], axis=0)
    m_tok = np.stack([tokenize_rna_fixed(s, 26) for s in m_rna], axis=0)
    stem_mask = np.zeros((n, 50), dtype=np.float32)
    physics_6 = np.zeros((n, 6), dtype=np.float32)

    missing_keys: list[tuple[str, str]] = []
    missing_key_to_id: dict[tuple[str, str], int] = {}
    missing_row_ids: list[int] = []
    missing_kid_per_row: list[int] = []

    n_reused = 0
    for i, (tu, mu) in enumerate(zip(t_rna, m_rna)):
        hit = v7_lookup.get((tu, mu))
        if hit is not None:
            stem_mask[i] = hit[0]
            physics_6[i] = hit[1]
            n_reused += 1
        else:
            k = (tu, mu)
            kid = missing_key_to_id.get(k)
            if kid is None:
                kid = len(missing_keys)
                missing_key_to_id[k] = kid
                missing_keys.append(k)
            missing_row_ids.append(i)
            missing_kid_per_row.append(kid)

    print(
        f"[v5Flat {tag}] N={n:,} | Reused from v7 caches: {n_reused:,} | "
        f"New unique pairs to fold: {len(missing_keys):,} ({workers} CPUs)",
        flush=True,
    )
    if missing_keys:
        chunk_sz = max(256, (len(missing_keys) + workers * 8 - 1) // (workers * 8))
        chunks = [missing_keys[j:j + chunk_sz] for j in range(0, len(missing_keys), chunk_sz)]
        if workers > 1 and len(chunks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                parts = list(ex.map(_worker_fold_v5_chunk, chunks))
        else:
            parts = [_worker_fold_v5_chunk(c) for c in chunks]
        u_stems = np.concatenate([p[0] for p in parts], axis=0)
        u_phys6 = np.concatenate([p[1] for p in parts], axis=0)
        for row_i, kid in zip(missing_row_ids, missing_kid_per_row):
            stem_mask[row_i] = u_stems[kid]
            physics_6[row_i] = u_phys6[kid]

    print(f"[v5Flat {tag}] Built in {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "t_tok": torch.from_numpy(t_tok).to(torch.uint8),
        "m_tok": torch.from_numpy(m_tok).to(torch.uint8),
        "stem_mask": torch.from_numpy(stem_mask).to(torch.float16),
        "physics_6": torch.from_numpy(physics_6).to(torch.float32),
        "y": torch.from_numpy(y).to(torch.float32),
    }


def _prep_flat_eval(d: dict) -> dict:
    return {
        "t_tok": d["t_tok"].to(torch.long),
        "m_tok": d["m_tok"].to(torch.long),
        "stem_mask": d["stem_mask"].to(torch.float32),
        "physics_6": d["physics_6"].to(torch.float32),
        "y": d["y"].to(torch.float32),
    }


def _safe_eval_stage1(y: np.ndarray, pr: np.ndarray) -> dict:
    pr_arr = np.asarray(pr, dtype=np.float64)
    if float(np.nanmin(pr_arr)) < 0.0 or float(np.nanmax(pr_arr)) > 1.0:
        pr_prob = 1.0 / (1.0 + np.exp(-np.clip(pr_arr, -30.0, 30.0)))
    else:
        pr_prob = np.clip(pr_arr, 0.0, 1.0)
    res = evaluate_stage1_metrics(y, pr_prob, pr_prob)
    res["auroc"] = float(roc_auc_score(y, pr_arr))
    res["aps"] = float(average_precision_score(y, pr_arr))
    return res


def _predict_mirbind2_ckpt(ckpt_path: Path, targets: list[str], mirnas: list[str], device: torch.device, batch_size: int = 2048) -> np.ndarray:
    models_mod = _load_mod("mirbind2_models_t8b", MIRBIND2_CODE_DIR / "shared" / "models.py")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = models_mod.get_model("pairwise_onehot", **ckpt["model_params"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    wrapper = FastPairwiseOneHotWrapper(model).to(device).eval()
    x_np = encode_pairwise_indices_vectorized(targets, mirnas, 50, 28, 17)
    preds = []
    with torch.no_grad():
        for s0 in range(0, len(targets), batch_size):
            s1 = min(len(targets), s0 + batch_size)
            bx = torch.from_numpy(x_np[s0:s1]).to(device=device, dtype=torch.long)
            preds.append(wrapper(bx).cpu().numpy())
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Fast Verified Batched Runners for Zenodo 20612339 Checkpoints on v7
# ---------------------------------------------------------------------------

def predict_interaction_aware_batched(targets: list[str], mirnas: list[str], device: torch.device, batch_size: int = 1024) -> np.ndarray:
    from miRBench.predictor import InteractionAwareModel
    pred_obj = InteractionAwareModel()
    model = pred_obj.model.to(device).eval()

    # Exact encoding matching InteractionAwareModelEncoder: gene[:40] + mirna[:30].ljust(30, 'L')
    lut = np.zeros((256, 4), dtype=np.float32)
    lut[ord("A")] = [1, 0, 0, 0]
    lut[ord("a")] = [1, 0, 0, 0]
    lut[ord("T")] = [0, 1, 0, 0]
    lut[ord("t")] = [0, 1, 0, 0]
    lut[ord("U")] = [0, 1, 0, 0]
    lut[ord("u")] = [0, 1, 0, 0]
    lut[ord("C")] = [0, 0, 1, 0]
    lut[ord("c")] = [0, 0, 1, 0]
    lut[ord("G")] = [0, 0, 0, 1]
    lut[ord("g")] = [0, 0, 0, 1]

    n = len(targets)
    codes = np.full((n, 70), ord("L"), dtype=np.uint8)
    for i, (g, m) in enumerate(zip(targets, mirnas)):
        gb = str(g).strip().encode("ascii", errors="replace")[:40]
        mb = str(m).strip().encode("ascii", errors="replace")[:30]
        if gb:
            codes[i, :len(gb)] = np.frombuffer(gb, dtype=np.uint8)
        if mb:
            codes[i, 40:40 + len(mb)] = np.frombuffer(mb, dtype=np.uint8)

    preds = []
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            bx = torch.from_numpy(lut[codes[s0:s1]]).to(device)
            out = model(bx)
            prob = F.softmax(out, dim=-1)[:, 1].cpu().numpy()
            preds.append(prob)
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0)


def _worker_targetnet_encode(pairs: list[tuple[str, str]]) -> np.ndarray:
    from Bio import pairwise2
    score_matrix = {}
    for c1 in "ACGU":
        for c2 in "ACGU":
            if (c1, c2) in (("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("U", "G"), ("G", "U")):
                score_matrix[(c1, c2)] = 1
            else:
                score_matrix[(c1, c2)] = 0
    chars = {"A": 0, "C": 1, "G": 2, "U": 3, "-": 4}
    out = np.zeros((len(pairs), 10, 50), dtype=np.float32)
    for idx, (g_raw, m_raw) in enumerate(pairs):
        m_seq = str(m_raw).strip().upper().replace("T", "U")
        g_rev = str(g_raw).strip().upper().replace("T", "U")[:40][::-1]
        # Replace non-ACGU safely with A if rare N exists
        m_clean = "".join(c if c in "ACGU" else "A" for c in m_seq)
        g_clean = "".join(c if c in "ACGU" else "A" for c in g_rev)
        aln = pairwise2.align.globaldx(m_clean[:10], g_clean[5:15], score_matrix, one_alignment_only=True)[0]
        m_esa, g_esa = aln[0], aln[1]
        x = out[idx]
        for i, ch in enumerate(m_esa):
            if 5 + i < 50:
                x[chars[ch], 5 + i] = 1.0
        for i in range(10, len(m_clean)):
            pos = 5 + i - 10 + len(m_esa)
            if pos < 50:
                x[chars[m_clean[i]], pos] = 1.0
        for i in range(min(5, len(g_clean))):
            x[chars[g_clean[i]] + 5, i] = 1.0
        for i, ch in enumerate(g_esa):
            if i + 5 < 50:
                x[chars[ch] + 5, i + 5] = 1.0
        for i in range(15, len(g_clean)):
            pos = i + 5 - 15 + len(g_esa)
            if pos < 50:
                x[chars[g_clean[i]] + 5, pos] = 1.0
    return out


def predict_targetnet_batched(targets: list[str], mirnas: list[str], device: torch.device, workers: int = 16, batch_size: int = 1024) -> np.ndarray:
    from miRBench.predictor import TargetNet
    pred_obj = TargetNet()
    model = pred_obj.model.to(device).eval()
    pairs = list(zip(targets, mirnas))
    n = len(pairs)
    chunk_sz = max(512, (n + workers * 4 - 1) // (workers * 4))
    chunks = [pairs[j:j + chunk_sz] for j in range(0, n, chunk_sz)]
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            x_parts = list(ex.map(_worker_targetnet_encode, chunks))
    else:
        x_parts = [_worker_targetnet_encode(c) for c in chunks]
    X_all = np.concatenate(x_parts, axis=0)
    preds = []
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            bx = torch.from_numpy(X_all[s0:s1]).to(device)
            p = torch.sigmoid(model(bx)).cpu().numpy()[:, 0]
            preds.append(p)
    return np.clip(np.concatenate(preds).astype(np.float64), 0.0, 1.0)


def predict_targetscancnn_batched(targets: list[str], mirnas: list[str], pair_batch: int = 256) -> np.ndarray:
    """Exact batched TF1 TargetScanCnn_McGeary2019 (max pred_ka across all 12-nt windows of gene)."""
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()

    model_dir = ZENODO_20612339_DIR / "TargetScanCnn_McGeary2019"
    lut = np.ones((256, 4), dtype=np.float32) * 0.25
    lut[ord("A")] = [1, 0, 0, 0]
    lut[ord("a")] = [1, 0, 0, 0]
    lut[ord("T")] = [0, 1, 0, 0]
    lut[ord("t")] = [0, 1, 0, 0]
    lut[ord("U")] = [0, 1, 0, 0]
    lut[ord("u")] = [0, 1, 0, 0]
    lut[ord("C")] = [0, 0, 1, 0]
    lut[ord("c")] = [0, 0, 1, 0]
    lut[ord("G")] = [0, 0, 0, 1]
    lut[ord("g")] = [0, 0, 0, 1]

    n = len(targets)
    out = np.empty(n, dtype=np.float64)
    tf.reset_default_graph()
    cfg = tf.ConfigProto(intra_op_parallelism_threads=16, inter_op_parallelism_threads=4)
    with tf.Session(config=cfg) as sess:
        saver = tf.train.import_meta_graph(str(model_dir / "model-100.meta"))
        saver.restore(sess, str(model_dir / "model-100"))
        t_drop = sess.graph.get_tensor_by_name("dropout_rate:0")
        t_train = sess.graph.get_tensor_by_name("phase_train:0")
        t_x = sess.graph.get_tensor_by_name("combined_x:0")
        t_pred = sess.graph.get_tensor_by_name("final_layer/pred_ka:0")

        for s0 in range(0, n, pair_batch):
            s1 = min(n, s0 + pair_batch)
            blocks = []
            counts = []
            for g, m in zip(targets[s0:s1], mirnas[s0:s1]):
                g_s = str(g).strip().upper().replace("U", "T")
                m_s = str(m).strip().upper().replace("U", "T")[:10]
                if len(m_s) < 10:
                    m_s = m_s + "X" * (10 - len(m_s))
                if len(g_s) < 12:
                    g_s = g_s + "X" * (12 - len(g_s))
                m_oh = lut[np.frombuffer(m_s.encode("ascii", errors="replace"), dtype=np.uint8)].reshape(40)
                g_arr = lut[np.frombuffer(g_s.encode("ascii", errors="replace"), dtype=np.uint8)]  # [L, 4]
                nw = len(g_s) - 11
                # Build [nw, 48] via strided window indexing
                idx_w = np.arange(nw)[:, None] + np.arange(12)[None, :]
                sub_oh = g_arr[idx_w].reshape(nw, 48)
                outer = m_oh[None, :, None] * sub_oh[:, None, :]  # [nw, 40, 48]
                blocks.append(outer)
                counts.append(nw)
            x_cat = np.concatenate(blocks, axis=0)
            ka = sess.run(t_pred, feed_dict={t_drop: 0.0, t_train: False, t_x: x_cat}).reshape(-1)
            cur = 0
            for idx_local, nw in enumerate(counts):
                out[s0 + idx_local] = float(np.max(ka[cur:cur + nw]))
                cur += nw
    return out


def _verify_20612339_parity(df_sample: pd.DataFrame, device: torch.device) -> None:
    from miRBench.encoder import get_encoder
    from miRBench.predictor import get_predictor

    df_sub = df_sample.iloc[:24].copy().reset_index(drop=True)
    df_sub["gene"] = df_sub["target"].astype(str).str.upper().str.replace("U", "T")
    df_sub["noncodingRNA"] = df_sub["miRNA"].astype(str).str.upper().str.replace("U", "T")

    # 1. InteractionAwareModel
    ref_ia = get_predictor("InteractionAwareModel_Yang2024")(
        get_encoder("InteractionAwareModel_Yang2024")(df_sub, device="cpu", batch_size=24), device="cpu"
    )
    fast_ia = predict_interaction_aware_batched(df_sub["gene"].tolist(), df_sub["noncodingRNA"].tolist(), device=device)
    err_ia = float(np.max(np.abs(np.asarray(ref_ia) - fast_ia)))
    assert err_ia < 1e-4, f"InteractionAware parity err {err_ia}"

    # 2. TargetNet
    ref_tn = get_predictor("TargetNet_Min2021")(
        get_encoder("TargetNet_Min2021")(df_sub, batch_size=24), device="cpu"
    )
    fast_tn = predict_targetnet_batched(df_sub["gene"].tolist(), df_sub["noncodingRNA"].tolist(), device=device, workers=2)
    err_tn = float(np.max(np.abs(np.asarray(ref_tn) - fast_tn)))
    assert err_tn < 1e-4, f"TargetNet parity err {err_tn}"

    # 3. TargetScanCNN
    ref_ts = get_predictor("TargetScanCnn_McGeary2019")(get_encoder("TargetScanCnn_McGeary2019")(df_sub))
    fast_ts = predict_targetscancnn_batched(df_sub["gene"].tolist(), df_sub["noncodingRNA"].tolist(), pair_batch=8)
    err_ts = float(np.max(np.abs(np.asarray(ref_ts) - fast_ts)))
    assert err_ts < 1e-4, f"TargetScanCNN parity err {err_ts}"

    print(f"[Parity20612339] PASS: max_abs_err IA={err_ia:.2e}, TN={err_tn:.2e}, TSCNN={err_ts:.2e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "a", "b", "merge"], default="all")
    args = ap.parse_args()
    t0 = time.monotonic()
    workers = max(1, min(32, os.cpu_count() or 16))
    torch.set_num_threads(workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Table8B] part={args.part} | Device={device} | workers={workers}", flush=True)

    part_a_path = OUT_DIR / "mirbench_table8b_part_a.json"
    part_b_path = OUT_DIR / "mirbench_table8b_part_b.json"
    out_path = OUT_DIR / "mirbench_table8b_balanced.json"
    if args.part == "merge":
        pa = json.loads(part_a_path.read_text())
        pb = json.loads(part_b_path.read_text())
        merged = {
            "part_a_balanced_mirbench_v5": pa["part_a_balanced_mirbench_v5"],
            "part_b_native_20612339_on_balanced_v7": pb["part_b_native_20612339_on_balanced_v7"],
            "total_seconds": round(pa.get("seconds", 0.0) + pb.get("seconds", 0.0), 1),
        }
        tmp_p = out_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        tmp_p.replace(out_path)
        print(f"[DONE] Merged Table 8B parts -> {out_path}", flush=True)
        return

    # Load 2.17M v7 train split keys for exact + target + cluster overlap audit
    needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
    tr_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy(dtype=np.int64)
    df_tr_raw = pd.read_csv(MANAKOV_TRAIN_TSV, sep="\t", usecols=["gene", "noncodingRNA", "gene_cluster_ID"]).iloc[tr_idx]
    tr_t_rna = df_tr_raw["gene"].astype(str).map(normalize_rna).tolist()
    tr_m_rna = df_tr_raw["noncodingRNA"].astype(str).map(normalize_rna).tolist()
    tr_pairs_set = set(zip(tr_t_rna, tr_m_rna))
    tr_targets_set = set(tr_t_rna)
    tr_mirnas_set = set(tr_m_rna)
    tr_clusts_set = set(df_tr_raw["gene_cluster_ID"].astype(str).str.strip().unique())
    del df_tr_raw, tr_t_rna, tr_m_rna
    print(
        f"[Table8B] Loaded v7 train overlap sets: pairs={len(tr_pairs_set):,}, "
        f"targets={len(tr_targets_set):,}, clusters={len(tr_clusts_set):,}, miRNAs={len(tr_mirnas_set):,}",
        flush=True,
    )

    # Build v7 feature lookup (target_rna, mirna_rna) -> (stem_mask[50], phys6[6]) to skip refolding matching v5 rows
    eval_c1 = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    eval_c2 = torch.load(CACHE_DIR / "mirbench_extra2_tests_flat_cache.pt", map_location="cpu", weights_only=False)
    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_man_lo = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim_v7 = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)
    df_mt_v7 = pd.read_csv(V7_MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"]).rename(
        columns={"gene": "target", "noncodingRNA": "miRNA"}
    )
    df_hj_v7 = pd.read_csv(V7_HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"]).rename(
        columns={"gene": "target", "noncodingRNA": "miRNA"}
    )

    v7_lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for df_ref, fdict in (
        (df_klim_v7, eval_c1["klim_flat"]),
        (df_man_lo, eval_c1["man_flat"]),
        (df_hj_v7, eval_c2["hejret_test_flat"]),
        (df_mt_v7, eval_c2["manakov_test_flat"]),
    ):
        sm_arr = fdict["stem_mask"].numpy().astype(np.float32)
        p6_arr = fdict["physics_6"].numpy().astype(np.float32)
        for i, (t_s, m_s) in enumerate(zip(df_ref["target"].astype(str), df_ref["miRNA"].astype(str))):
            k = (normalize_rna(t_s), normalize_rna(m_s))
            if k not in v7_lookup:
                v7_lookup[k] = (sm_arr[i], p6_arr[i])
    print(f"[Table8B] Built v7 feature reuse lookup: {len(v7_lookup):,} unique (target, miRNA) keys", flush=True)

    out: dict = {
        "part_a_balanced_mirbench_v5": {},
        "part_b_native_20612339_on_balanced_v7": {},
    }

    if args.part in ("all", "a"):
        # Load or build v5 balanced flat feature cache
        v5_specs = [
            ("Klimentova2022_test", "AGO2_eCLIP_Klimentova2022_test"),
            ("Hejret2023_test", "AGO2_CLASH_Hejret2023_test"),
            ("Manakov2022_test", "AGO2_eCLIP_Manakov2022_test"),
        ]
        v5_dfs: dict[str, pd.DataFrame] = {}
        for cname, prefix in v5_specs:
            v5_dfs[cname] = pd.read_csv(
                DX_SCORES_DIR / f"{prefix}_dataframe.tsv",
                sep="\t",
                usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"],
            )

        v5_cache_p = CACHE_DIR / "v5_balanced_flat_cache.pt"
        if v5_cache_p.exists():
            print(f"[Table8B] Loading cached v5 balanced flat features from {v5_cache_p}", flush=True)
            v5_flats_raw = torch.load(v5_cache_p, map_location="cpu", weights_only=False)
        else:
            v5_flats_raw = {}
            for cname, _ in v5_specs:
                v5_flats_raw[cname] = _build_v5_flat_dict(v5_dfs[cname], v7_lookup, workers=workers, tag=cname)
            tmp_p = v5_cache_p.with_suffix(".pt.tmp")
            torch.save(v5_flats_raw, tmp_p)
            tmp_p.replace(v5_cache_p)

        # Calibration shifts
        manifest_mb = json.loads((OUT_DIR / "mirbench_split_manifest.json").read_text())
        pi_mb = float(manifest_mb["pi_train"])
        shift_mb = float(np.log(pi_mb / (1.0 - pi_mb)))
        s1_metrics = json.loads((STAGE1_DIR / "stage1_metrics.json").read_text())
        shift_v26 = float(s1_metrics["bayes_log_shift"])

        avail_lupi_seeds = sorted(
            int(p.stem.split("seed")[-1])
            for p in CKPT_DIR.glob("mirbench_nograph_student_lupi_6d_seed*.pt")
            if p.stat().st_size > 1024 and p.with_suffix(".pt.done").exists()
        )
        mb2_v7_ckpt = CKPT_DIR / "mirbind2_v7_retrained_seed42.pt"

        v5_preds: dict[str, dict[str, np.ndarray]] = {cname: {} for cname, _ in v5_specs}
        v5_flats = {cname: _prep_flat_eval(v5_flats_raw[cname]) for cname, _ in v5_specs}

        for s in avail_lupi_seeds:
            m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
            m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True))
            for cname, _ in v5_specs:
                _, pr, _ = eval_flat_model(m, v5_flats[cname], device, "physics_6", batch_size=2048)
                v5_preds[cname][f"MB_NoGraph_LUPI_Seed{s}_raw"] = pr
                v5_preds[cname][f"MB_NoGraph_LUPI_Seed{s}"] = apply_bayes_shift(pr, shift_mb)
        for cname, _ in v5_specs:
            ens_r = np.mean([v5_preds[cname][f"MB_NoGraph_LUPI_Seed{s}_raw"] for s in avail_lupi_seeds], axis=0)
            v5_preds[cname]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_r, shift_mb)

        m_dup = DuplexOnlyModel(dropout=0.25).to(device)
        m_dup.load_state_dict(torch.load(CKPT_DIR / "duplex_only_seed42.pt", map_location=device, weights_only=True))
        for cname, _ in v5_specs:
            _, pr, _ = eval_flat_model(m_dup, v5_flats[cname], device, None, batch_size=2048)
            v5_preds[cname]["MB_DuplexOnly_Seed42"] = apply_bayes_shift(pr, shift_mb)

        for s in (42, 43, 44, 45, 46):
            m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
            m.load_state_dict(torch.load(STAGE1_CKPT_DIR / f"nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True))
            for cname, _ in v5_specs:
                _, pr, _ = eval_flat_model(m, v5_flats[cname], device, "physics_6", batch_size=2048)
                v5_preds[cname][f"v26_NoGraph_Seed{s}_raw"] = pr
        for cname, _ in v5_specs:
            ens_v26 = np.mean([v5_preds[cname][f"v26_NoGraph_Seed{s}_raw"] for s in (42, 43, 44, 45, 46)], axis=0)
            v5_preds[cname]["v26_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_v26, shift_v26)

        for cname, _ in v5_specs:
            t_list = v5_dfs[cname]["gene"].astype(str).tolist()
            m_list = v5_dfs[cname]["noncodingRNA"].astype(str).tolist()
            v5_preds[cname]["miRBind2_Official_v5"] = _predict_mirbind2_ckpt(MIRBIND2_CKPT_PATH, t_list, m_list, device=device)
            if mb2_v7_ckpt.exists():
                v5_preds[cname]["miRBind2_v7_Retrained"] = _predict_mirbind2_ckpt(mb2_v7_ckpt, t_list, m_list, device=device)
            v5_preds[cname]["miRBenchCNN"] = predict_mirbench_cnn_offline(t_list, m_list, batch_size=2048)

        dx_score_map = {
            "DeepExoMir_v19_Full": "{prefix}_DeepExoMir_v19.npy",
            "DeepExoMir_Lite_noStructure": "{prefix}_v19_noStructure.npy",
            "DeepExoMir_noRNALM": "{prefix}_v19_noRNALM.npy",
            "InteractionAwareModel_Yang2024": "{prefix}_InteractionAwareModel_Yang2024.npy",
            "TargetNet_Min2021": "{prefix}_TargetNet_Min2021.npy",
            "TargetScanCnn_McGeary2019": "{prefix}_TargetScanCnn_McGeary2019.npy",
            "miRNA_CNN_Hejret2023": "{prefix}_miRNA_CNN_Hejret2023.npy",
        }

        report_models_v5 = [
            "MB_NoGraph_LUPI_Ensemble",
            "MB_NoGraph_LUPI_Seed42",
            "MB_DuplexOnly_Seed42",
            "v26_NoGraph_LUPI_Ensemble",
            "miRBind2_Official_v5",
            "miRBind2_v7_Retrained",
            "miRBenchCNN",
            "DeepExoMir_v19_Full",
            "DeepExoMir_Lite_noStructure",
            "DeepExoMir_noRNALM",
            "InteractionAwareModel_Yang2024",
            "TargetNet_Min2021",
            "TargetScanCnn_McGeary2019",
            "miRNA_CNN_Hejret2023",
        ]

        for cname, prefix in v5_specs:
            df_v5 = v5_dfs[cname]
            y_v5 = df_v5["label"].to_numpy(dtype=int)
            y_npy = np.load(DX_SCORES_DIR / f"{prefix}_labels.npy").astype(int).reshape(-1)
            assert np.array_equal(y_v5, y_npy), f"Label mismatch on v5 {cname}!"

            for mname, tmpl in dx_score_map.items():
                p = DX_SCORES_DIR / tmpl.format(prefix=prefix)
                if p.exists():
                    arr = np.load(p).astype(np.float64).reshape(-1)
                    assert len(arr) == len(y_v5), f"Length mismatch {mname} on {cname}"
                    v5_preds[cname][mname] = arr

            t_rna = df_v5["gene"].astype(str).map(normalize_rna).tolist()
            m_rna = df_v5["noncodingRNA"].astype(str).map(normalize_rna).tolist()
            cl_ids = df_v5["gene_cluster_ID"].astype(str).str.strip().tolist()

            ov_exact = np.array([(t, m) in tr_pairs_set for t, m in zip(t_rna, m_rna)], dtype=bool)
            ov_target = np.array([t in tr_targets_set for t in t_rna], dtype=bool)
            ov_cluster = np.array([c in tr_clusts_set for c in cl_ids], dtype=bool)
            ov_mirna = np.array([m in tr_mirnas_set for m in m_rna], dtype=bool)

            overlap_audit = {
                "n_total": int(len(y_v5)),
                "n_pos": int(y_v5.sum()),
                "n_neg": int((1 - y_v5).sum()),
                "pi_test": float(y_v5.mean()),
                "exact_pair_overlap_n": int(ov_exact.sum()),
                "exact_pair_overlap_pct": round(100.0 * float(ov_exact.mean()), 4),
                "target_seq_overlap_n": int(ov_target.sum()),
                "target_seq_overlap_pct": round(100.0 * float(ov_target.mean()), 4),
                "gene_cluster_overlap_n": int(ov_cluster.sum()),
                "gene_cluster_overlap_pct": round(100.0 * float(ov_cluster.mean()), 4),
                "mirna_seq_overlap_n": int(ov_mirna.sum()),
                "mirna_seq_overlap_pct": round(100.0 * float(ov_mirna.mean()), 4),
            }

            models_full = {}
            models_exact_disj = {}
            models_cluster_disj = {}
            m_ex_keep = ~ov_exact
            m_cl_keep = ~ov_cluster

            for mname in report_models_v5:
                if mname not in v5_preds[cname]:
                    continue
                pr = v5_preds[cname][mname]
                models_full[mname] = _safe_eval_stage1(y_v5, pr)
                if m_ex_keep.sum() > 10 and 0 < y_v5[m_ex_keep].sum() < m_ex_keep.sum():
                    models_exact_disj[mname] = _safe_eval_stage1(y_v5[m_ex_keep], pr[m_ex_keep])
                if m_cl_keep.sum() > 10 and 0 < y_v5[m_cl_keep].sum() < m_cl_keep.sum():
                    models_cluster_disj[mname] = _safe_eval_stage1(y_v5[m_cl_keep], pr[m_cl_keep])

            boot_v5 = {}
            if len(y_v5) <= 5000:
                raw_p = {}
                for comp, ma, mb in (
                    ("MB_NoGraph_Ensemble_vs_DeepExoMir_v19", "MB_NoGraph_LUPI_Ensemble", "DeepExoMir_v19_Full"),
                    ("MB_NoGraph_Ensemble_vs_DeepExoMir_Lite", "MB_NoGraph_LUPI_Ensemble", "DeepExoMir_Lite_noStructure"),
                    ("MB_NoGraph_Seed42_vs_DeepExoMir_v19", "MB_NoGraph_LUPI_Seed42", "DeepExoMir_v19_Full"),
                    ("MB_NoGraph_Seed42_vs_DeepExoMir_Lite", "MB_NoGraph_LUPI_Seed42", "DeepExoMir_Lite_noStructure"),
                ):
                    r10 = clustered_bootstrap_comparison(y_v5, v5_preds[cname][ma], v5_preds[cname][mb], df_v5["noncodingRNA"], n_bootstrap=2000, seed=42, tost_margin=0.01)
                    boot_v5[comp] = r10
                    raw_p[comp] = r10["p_raw_aps"]
                for comp, hp in holm_bonferroni(raw_p).items():
                    boot_v5[comp]["p_holm_aps"] = hp

            out["part_a_balanced_mirbench_v5"][cname] = {
                "overlap_audit_vs_v7_train": overlap_audit,
                "full_balanced_v5": models_full,
                "exact_pair_disjoint_v5": {
                    "n_samples": int(m_ex_keep.sum()),
                    "pi_test": float(y_v5[m_ex_keep].mean()) if m_ex_keep.sum() > 0 else 0.0,
                    "models": models_exact_disj,
                },
                "cluster_disjoint_v5": {
                    "n_samples": int(m_cl_keep.sum()),
                    "pi_test": float(y_v5[m_cl_keep].mean()) if m_cl_keep.sum() > 0 else 0.0,
                    "models": models_cluster_disj,
                },
                "paired_bootstrap": boot_v5,
            }
            print(
                f"\n[Balanced v5: {cname}] N={overlap_audit['n_total']:,} (pi={overlap_audit['pi_test']:.4f}) | "
                f"Overlap vs v7 train: exact={overlap_audit['exact_pair_overlap_n']} ({overlap_audit['exact_pair_overlap_pct']:.2f}%), "
                f"target={overlap_audit['target_seq_overlap_n']} ({overlap_audit['target_seq_overlap_pct']:.2f}%), "
                f"cluster={overlap_audit['gene_cluster_overlap_n']} ({overlap_audit['gene_cluster_overlap_pct']:.2f}%)",
                flush=True,
            )
            for mname in ("MB_NoGraph_LUPI_Ensemble", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42", "miRBind2_Official_v5", "miRBind2_v7_Retrained", "DeepExoMir_v19_Full", "DeepExoMir_Lite_noStructure", "DeepExoMir_noRNALM", "InteractionAwareModel_Yang2024", "TargetNet_Min2021", "TargetScanCnn_McGeary2019"):
                if mname in models_full:
                    mm = models_full[mname]
                    print(f"  {mname:32s} | APS={mm['aps']:.4f}  AUROC={mm['auroc']:.4f}", flush=True)

        if args.part == "a":
            tmp_a = part_a_path.with_suffix(".json.tmp")
            tmp_a.write_text(json.dumps({"part_a_balanced_mirbench_v5": out["part_a_balanced_mirbench_v5"], "seconds": round(time.monotonic() - t0, 1)}, indent=2), encoding="utf-8")
            tmp_a.replace(part_a_path)
            print(f"[DONE] Saved Table 8B Part A -> {part_a_path} ({time.monotonic()-t0:.1f}s)", flush=True)
            return

    # -----------------------------------------------------------------------
    # Part B: Native Zenodo 20612339 checkpoints on complete balanced miRBench v7
    # -----------------------------------------------------------------------
    print("\n[Table8B Part B] Verifying & scoring Zenodo 20612339 checkpoints on complete balanced miRBench v7...", flush=True)
    _verify_20612339_parity(df_klim_v7, device=device)

    v7_cohorts = {
        "Manakov2022_leftout": df_man_lo,
        "Klimentova2022_test": df_klim_v7,
        "Hejret2023_test": df_hj_v7,
        "Manakov2022_test": df_mt_v7,
    }
    v7_pred_cache = CACHE_DIR / "v7_zenodo20612339_preds.npz"
    if v7_pred_cache.exists():
        z_v7 = dict(np.load(v7_pred_cache))
    else:
        z_v7 = {}
        for cname, df_c in v7_cohorts.items():
            t_c = time.monotonic()
            t_list = df_c["target"].astype(str).tolist()
            m_list = df_c["miRNA"].astype(str).tolist()
            print(f"  [v7 20612339] Scoring {cname} (N={len(df_c):,})...", flush=True)
            z_v7[f"{cname}__InteractionAwareModel_Yang2024"] = predict_interaction_aware_batched(t_list, m_list, device=device)
            z_v7[f"{cname}__TargetNet_Min2021"] = predict_targetnet_batched(t_list, m_list, device=device, workers=workers)
            z_v7[f"{cname}__TargetScanCnn_McGeary2019"] = predict_targetscancnn_batched(t_list, m_list, pair_batch=256)
            print(f"  [v7 20612339] Finished {cname} in {time.monotonic()-t_c:.1f}s", flush=True)
        np.savez_compressed(v7_pred_cache, **z_v7)

    for cname, df_c in v7_cohorts.items():
        y_c = df_c["label"].to_numpy(dtype=int)
        block = {"n_samples": int(len(y_c)), "pi_test": float(y_c.mean()), "models": {}}
        for mname in ("InteractionAwareModel_Yang2024", "TargetNet_Min2021", "TargetScanCnn_McGeary2019"):
            pr = z_v7[f"{cname}__{mname}"].astype(np.float64)
            block["models"][mname] = _safe_eval_stage1(y_c, pr)
        out["part_b_native_20612339_on_balanced_v7"][cname] = block
        print(f"\n[Balanced v7: {cname}] (N={len(y_c):,}, pi={y_c.mean():.4f})", flush=True)
        for mname, mm in block["models"].items():
            print(f"  {mname:32s} | APS={mm['aps']:.4f}  AUROC={mm['auroc']:.4f}", flush=True)

    # Also cluster-disjoint subset of Manakov2022_test v7
    mt_cdisj = ~df_mt_v7["gene_cluster_ID"].astype(str).str.strip().isin(tr_clusts_set).to_numpy()
    ym_c = df_mt_v7["label"].to_numpy(dtype=int)[mt_cdisj]
    cdisj_block = {"n_samples": int(mt_cdisj.sum()), "pi_test": float(ym_c.mean()), "models": {}}
    for mname in ("InteractionAwareModel_Yang2024", "TargetNet_Min2021", "TargetScanCnn_McGeary2019"):
        pr = z_v7[f"Manakov2022_test__{mname}"].astype(np.float64)[mt_cdisj]
        cdisj_block["models"][mname] = _safe_eval_stage1(ym_c, pr)
    out["part_b_native_20612339_on_balanced_v7"]["Manakov2022_test_cluster_disjoint"] = cdisj_block

    if args.part == "b":
        tmp_b = part_b_path.with_suffix(".json.tmp")
        tmp_b.write_text(json.dumps({"part_b_native_20612339_on_balanced_v7": out["part_b_native_20612339_on_balanced_v7"], "seconds": round(time.monotonic() - t0, 1)}, indent=2), encoding="utf-8")
        tmp_b.replace(part_b_path)
        print(f"[DONE] Saved Table 8B Part B -> {part_b_path} ({time.monotonic()-t0:.1f}s)", flush=True)
        return

    out["total_seconds"] = round(time.monotonic() - t0, 1)
    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp_p.replace(out_path)
    print(f"\n[DONE] Balanced Table 8B audit + eval complete in {out['total_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
