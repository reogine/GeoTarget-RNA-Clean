"""Stage 2 3' UTR sliding-window CSR feature store, ViennaRNA stem/6D physics, and dynamic Bayes calibration."""
from __future__ import annotations

import math
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
import pandas as pd
import RNA
import torch
from torch.utils.data import Dataset

from unified_cleanroom.config import (
    STAGE1_DATA_DIR,
    V26_DATASET_PATH,
    compute_bayes_params,
)
from unified_cleanroom.data.features import (
    _NUC_LUT,
    extract_canonical_physics_6d,
    normalize_rna,
    rev_comp,
)
from unified_cleanroom.models.geotarget_stage2 import Stage2WindowEncoder

MAX_GENE_LEN = 2000
WINDOW_SIZE = 50
STRIDE = 25
MAX_WINDOWS = (MAX_GENE_LEN - WINDOW_SIZE) // STRIDE + 1  # 79


def load_dynamic_bayes_shift() -> tuple[float, float]:
    """Compute empirical PI_TRAIN and BAYES_LOG_SHIFT dynamically from Stage 1 training labels (D9)."""
    flat_cache = STAGE1_DATA_DIR / "stage1_flat_cache.pt"
    if flat_cache.exists():
        data = torch.load(flat_cache, map_location="cpu", weights_only=False)
        y_train = data["tr_flat"]["y"].cpu().numpy()
        return compute_bayes_params(y_train, pi_test=0.5)

    tr_idx = np.load(STAGE1_DATA_DIR / "stage1_train_indices.npy")
    df_v26 = pd.read_csv(V26_DATASET_PATH, usecols=["label"])
    y_train = df_v26["label"].to_numpy(dtype=np.float64)[tr_idx]
    return compute_bayes_params(y_train, pi_test=0.5)


def tokenize_rna_fixed(seq: str, length: int) -> np.ndarray:
    """Tokenize RNA/DNA string into uint8 tokens [0..4] padded/truncated to fixed length."""
    s = normalize_rna(seq)
    if len(s) >= length:
        s = s[:length]
    else:
        s = s + "N" * (length - len(s))
    arr = np.frombuffer(s.encode("ascii", errors="replace"), dtype=np.uint8)
    return _NUC_LUT[arr]


def extract_utr_windows(
    utr_seq: str,
    max_len: int = MAX_GENE_LEN,
    win_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> tuple[list[str], list[int], list[int], int]:
    """Slice a 3' UTR into up to 79 50-nt sliding windows (stride 25 nt)."""
    s = normalize_rna(utr_seq)
    utr_len = min(len(s), max_len)
    s = s[:utr_len]
    if utr_len <= win_size:
        win = s + "N" * (win_size - utr_len)
        return [win], [min(utr_len, win_size)], [0], max(utr_len, 1)

    starts = list(range(0, utr_len - win_size + 1, stride))
    if starts[-1] + win_size < utr_len and len(starts) < MAX_WINDOWS:
        starts.append(starts[-1] + stride)
    starts = starts[:MAX_WINDOWS]

    windows: list[str] = []
    valid_lens: list[int] = []
    for st in starts:
        sub = s[st:st + win_size]
        vlen = len(sub)
        if vlen < win_size:
            sub = sub + "N" * (win_size - vlen)
        windows.append(sub)
        valid_lens.append(vlen)
    return windows, valid_lens, starts, utr_len


def build_mirna_seed_motifs(mir_raw: str) -> tuple[str, str, str, str, str]:
    """Return (mir_u, m_8mer, m_7m8, m_7a1, m_6mer) using a single rev_comp call."""
    mir_u = normalize_rna(mir_raw)
    if len(mir_u) < 8:
        return mir_u, "NNNNNNNNA", "NNNNNNN", "NNNNNNA", "NNNNNN"
    rc_2_8 = rev_comp(mir_u[1:8])
    rc_2_7 = rc_2_8[1:7]
    return mir_u, rc_2_8 + "A", rc_2_8, rc_2_7 + "A", rc_2_7


def count_canonical_seeds_utr(utr_raw: str, mir_raw: str) -> tuple[int, int, int, int]:
    """Greedy non-overlapping canonical site count (8mer > 7mer-m8 > 7mer-A1 > 6mer) in utr[:2000]."""
    u = normalize_rna(utr_raw)[:MAX_GENE_LEN]
    mir_u = normalize_rna(mir_raw)
    if len(mir_u) < 8:
        return 0, 0, 0, 0
    rc_2_8 = rev_comp(mir_u[1:8])
    rc_2_7 = rc_2_8[1:7]
    motifs = ((rc_2_8 + "A", 0), (rc_2_8, 1), (rc_2_7 + "A", 2), (rc_2_7, 3))

    used = np.zeros(len(u), dtype=bool)
    counts = [0, 0, 0, 0]
    for motif, code in motifs:
        mlen = len(motif)
        start = 0
        while True:
            idx = u.find(motif, start)
            if idx == -1:
                break
            if not used[idx:idx + mlen].any():
                used[idx:idx + mlen] = True
                counts[code] += 1
            start = idx + 1
    return counts[0], counts[1], counts[2], counts[3]


def _worker_fold_stem_chunk(seq_chunk: list[str]) -> np.ndarray:
    """Compute 50-bit packed uint64 intramolecular stem masks for concatenated (win_50 + mirna)."""
    out = np.zeros(len(seq_chunk), dtype=np.uint64)
    for idx, seq in enumerate(seq_chunk):
        st, _ = RNA.fold_compound(seq).mfe()
        stack: list[int] = []
        bits = 0
        for i, ch in enumerate(st):
            if ch == "(":
                stack.append(i)
            elif ch == ")" and stack:
                j = stack.pop()
                if i < 50 and j < 50 and abs(i - j) > 1:
                    bits |= (1 << i) | (1 << j)
        out[idx] = np.uint64(bits)
    return out


def unpack_stem_bits(bits_arr: np.ndarray) -> np.ndarray:
    """Unpack uint64 bitmasks [N] -> float32 [N, 50]."""
    shifts = np.arange(50, dtype=np.uint64)[None, :]
    return ((bits_arr[:, None] >> shifts) & np.uint64(1)).astype(np.float32)


def _worker_physics6d_chunk(pair_chunk: list[tuple[str, str]]) -> np.ndarray:
    """Compute canonical 6D ViennaRNA physics for unique (win_50, mirna_u) pairs."""
    out = np.zeros((len(pair_chunk), 6), dtype=np.float32)
    for idx, (gene_u, mirna_u) in enumerate(pair_chunk):
        g_clean = gene_u.rstrip("N")
        if len(g_clean) < 8:
            g_clean = gene_u.replace("N", "A")
        out[idx] = extract_canonical_physics_6d(g_clean, mirna_u)
    return out


def build_or_load_vienna_precomp(
    split_name: str,
    utr_seqs: list[str],
    mirna_seqs: list[str],
    labels: np.ndarray,
    vienna_cache_path: Path,
    num_workers: int = 16,
    compute_all_physics6d: bool = False,
    force_recompute: bool = False,
) -> dict:
    """Precompute or load CPU-only window slicing, ViennaRNA stem bits, and optional 6D physics."""
    if vienna_cache_path.exists() and not force_recompute:
        print(f"[{split_name}] Loading precomputed ViennaRNA features from {vienna_cache_path}", flush=True)
        return torch.load(vienna_cache_path, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    n_pairs = len(utr_seqs)
    print(f"[{split_name}] Slicing {n_pairs:,} pairs into 50-nt windows (stride={STRIDE}, max_len={MAX_GENE_LEN})...", flush=True)

    unique_utrs = list(dict.fromkeys(utr_seqs))
    utr_to_slice: dict[str, tuple] = {}
    for u in unique_utrs:
        wins, vlens, starts, utr_len = extract_utr_windows(u)
        t_toks = np.stack([tokenize_rna_fixed(w, 50) for w in wins], axis=0)
        utr_to_slice[u] = (wins, np.array(vlens, dtype=np.int16), np.array(starts, dtype=np.int16), utr_len, t_toks)

    unique_mirs = list(dict.fromkeys(mirna_seqs))
    mir_info: dict[str, tuple] = {}
    for m in unique_mirs:
        mir_u, m_8mer, m_7m8, m_7a1, m_6mer = build_mirna_seed_motifs(m)
        m_tok = tokenize_rna_fixed(mir_u, 26)
        mir_info[m] = (mir_u, m_tok, m_8mer, m_7m8, m_7a1, m_6mer)

    offsets = np.zeros(n_pairs + 1, dtype=np.int64)
    global_feats = np.zeros((n_pairs, 4), dtype=np.float32)
    canonical_seed_scores = np.zeros(n_pairs, dtype=np.float64)

    for i in range(n_pairs):
        wins, _, _, utr_len, _ = utr_to_slice[utr_seqs[i]]
        offsets[i + 1] = offsets[i] + len(wins)
        mir_u = mir_info[mirna_seqs[i]][0]
        c8, c7m8, c7a1, c6 = count_canonical_seeds_utr(utr_seqs[i], mir_u)
        seed_sum = 3.0 * c8 + 2.0 * c7m8 + 1.5 * c7a1 + 0.75 * c6
        canonical_seed_scores[i] = -seed_sum
        global_feats[i, 0] = math.log1p(utr_len) / math.log1p(MAX_GENE_LEN)
        global_feats[i, 1] = len(wins) / float(MAX_WINDOWS)
        global_feats[i, 3] = float(seed_sum)

    total_win = int(offsets[-1])
    print(f"[{split_name}] Active windows: {total_win:,} (mean {total_win / max(1, n_pairs):.1f}/pair)", flush=True)

    all_t_tok = np.empty((total_win, 50), dtype=np.uint8)
    all_m_tok = np.empty((total_win, 26), dtype=np.uint8)
    win_local_meta = np.empty((total_win, 6), dtype=np.float32)

    concat_to_id: dict[str, int] = {}
    unique_concats: list[str] = []
    win_concat_id = np.empty(total_win, dtype=np.int32)
    pair_list: list[tuple[str, str]] = []

    cursor = 0
    for i in range(n_pairs):
        wins, vlens, starts, utr_len, t_toks = utr_to_slice[utr_seqs[i]]
        mir_u, m_tok, m_8mer, m_7m8, m_7a1, m_6mer = mir_info[mirna_seqs[i]]
        n_w = len(wins)
        all_t_tok[cursor:cursor + n_w] = t_toks
        all_m_tok[cursor:cursor + n_w] = m_tok[None, :]

        for w_idx in range(n_w):
            w_seq = wins[w_idx]
            vlen = int(vlens[w_idx])
            st = int(starts[w_idx])
            w_valid = w_seq[:vlen]

            is8 = 1.0 if (m_8mer in w_valid) else 0.0
            is7m8 = 1.0 if (not is8 and (m_7m8 in w_valid)) else 0.0
            is7a1 = 1.0 if (not is8 and (m_7a1 in w_valid)) else 0.0
            is6 = 1.0 if (not is8 and not is7m8 and not is7a1 and (m_6mer in w_valid)) else 0.0
            center = min(float(utr_len), st + 0.5 * vlen)
            rel_pos = center / max(float(utr_len), 50.0)
            dist_end = min(center, max(0.0, float(utr_len) - center))
            end_prox = math.exp(-dist_end / 300.0)
            win_local_meta[cursor + w_idx] = (is8, is7m8, is7a1, is6, rel_pos, end_prox)

            c_str = w_seq + mir_u
            cid = concat_to_id.get(c_str)
            if cid is None:
                cid = len(unique_concats)
                concat_to_id[c_str] = cid
                unique_concats.append(c_str)
            win_concat_id[cursor + w_idx] = cid

            if compute_all_physics6d:
                pair_list.append((w_seq, mir_u))
        cursor += n_w

    del concat_to_id
    print(f"[{split_name}] Folding {len(unique_concats):,} unique (50nt+miRNA) contexts ({num_workers} CPUs)...", flush=True)
    t_fold = time.monotonic()
    chunk_sz = max(256, (len(unique_concats) + max(1, num_workers) * 8 - 1) // max(1, num_workers * 8))
    chunks = [unique_concats[j:j + chunk_sz] for j in range(0, len(unique_concats), chunk_sz)]
    if num_workers > 1 and len(chunks) > 1:
        with mp.Pool(processes=num_workers) as pool:
            packed_parts = pool.map(_worker_fold_stem_chunk, chunks)
        unique_stem_bits = np.concatenate(packed_parts, axis=0)
    else:
        unique_stem_bits = _worker_fold_stem_chunk(unique_concats)
    all_stem_bits = unique_stem_bits[win_concat_id]
    del unique_concats, unique_stem_bits, win_concat_id
    print(f"[{split_name}] Stem folding done in {time.monotonic() - t_fold:.1f}s.", flush=True)

    all_phys6d = None
    if compute_all_physics6d:
        t_p6 = time.monotonic()
        pair_to_pid: dict[tuple[str, str], int] = {}
        unique_pairs: list[tuple[str, str]] = []
        win_pid = np.empty(total_win, dtype=np.int32)
        for idx_p, pr in enumerate(pair_list):
            pid = pair_to_pid.get(pr)
            if pid is None:
                pid = len(unique_pairs)
                pair_to_pid[pr] = pid
                unique_pairs.append(pr)
            win_pid[idx_p] = pid
        del pair_list, pair_to_pid
        print(f"[{split_name}] Computing 6D ViennaRNA physics on {len(unique_pairs):,} unique windows ({num_workers} CPUs)...", flush=True)
        p_chunk_sz = max(128, (len(unique_pairs) + max(1, num_workers) * 8 - 1) // max(1, num_workers * 8))
        p_chunks = [unique_pairs[j:j + p_chunk_sz] for j in range(0, len(unique_pairs), p_chunk_sz)]
        if num_workers > 1 and len(p_chunks) > 1:
            with mp.Pool(processes=num_workers) as pool:
                p6_parts = pool.map(_worker_physics6d_chunk, p_chunks)
            unique_p6 = np.concatenate(p6_parts, axis=0)
        else:
            unique_p6 = _worker_physics6d_chunk(unique_pairs)
        all_phys6d = unique_p6[win_pid]
        del unique_pairs, unique_p6, win_pid
        print(f"[{split_name}] 6D physics done in {time.monotonic() - t_p6:.1f}s.", flush=True)

    precomp = {
        "offsets": offsets,
        "t_tok": all_t_tok,
        "m_tok": all_m_tok,
        "win_local_meta": win_local_meta,
        "stem_bits": all_stem_bits,
        "phys6d": all_phys6d,
        "global_feats": global_feats,
        "labels": labels.astype(np.float32),
        "canonical_seed_scores": canonical_seed_scores,
        "compute_all_physics6d": bool(compute_all_physics6d),
    }
    vienna_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = vienna_cache_path.with_suffix(".pt.tmp")
    torch.save(precomp, tmp_path)
    tmp_path.replace(vienna_cache_path)
    print(f"[{split_name}] ViennaRNA precompute saved ({time.monotonic() - t0:.1f}s) -> {vienna_cache_path}", flush=True)
    return precomp


def build_or_load_csr_cache(
    split_name: str,
    utr_seqs: list[str],
    mirna_seqs: list[str],
    labels: np.ndarray,
    window_encoder: Stage2WindowEncoder,
    bayes_log_shift: float,
    cache_path: Path,
    num_workers: int = 16,
    compute_all_physics6d: bool = False,
    force_recompute: bool = False,
    vienna_cache_path: Path | None = None,
) -> dict:
    """Precompute or load ragged CSR 266D window features and global UTR summary features."""
    if cache_path.exists() and not force_recompute:
        print(f"[{split_name}] Loading cached CSR features from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    v_path = vienna_cache_path or cache_path.with_name(f"{cache_path.stem}_vienna.pt")
    pre = build_or_load_vienna_precomp(
        split_name=split_name,
        utr_seqs=utr_seqs,
        mirna_seqs=mirna_seqs,
        labels=labels,
        vienna_cache_path=v_path,
        num_workers=num_workers,
        compute_all_physics6d=compute_all_physics6d,
        force_recompute=force_recompute,
    )

    offsets = pre["offsets"]
    all_t_tok = pre["t_tok"]
    all_m_tok = pre["m_tok"]
    win_local_meta = pre["win_local_meta"]
    all_stem_bits = pre["stem_bits"]
    all_phys6d = pre["phys6d"]
    global_feats = pre["global_feats"].copy()
    canonical_seed_scores = pre["canonical_seed_scores"]
    n_pairs = len(offsets) - 1
    total_win = int(offsets[-1])

    device = window_encoder.device
    emb_f16 = np.empty((total_win, 256), dtype=np.float16)
    aux_f16 = np.empty((total_win, 10), dtype=np.float16)
    z_dup_all = np.empty(total_win, dtype=np.float32)

    enc_bs = 4096 if device.type == "cuda" else 512
    t_enc = time.monotonic()
    for s in range(0, total_win, enc_bs):
        e = min(total_win, s + enc_bs)
        stem_np = unpack_stem_bits(all_stem_bits[s:e])
        open_frac = 1.0 - stem_np.mean(axis=1)

        t_b = torch.from_numpy(all_t_tok[s:e]).to(device, non_blocking=True)
        m_b = torch.from_numpy(all_m_tok[s:e]).to(device, non_blocking=True)
        st_b = torch.from_numpy(stem_np).to(device, non_blocking=True)

        d_emb_np, z_np = window_encoder.encode_batch(t_b, m_b, st_b)
        z_dup_all[s:e] = z_np

        p_bayes = 1.0 / (1.0 + np.exp(-(z_np - bayes_log_shift)))
        p_bayes_clip = np.clip(p_bayes, 1e-6, 1.0 - 1e-6)
        neg_log_surv = -np.log(1.0 - p_bayes_clip)

        emb_f16[s:e] = d_emb_np.astype(np.float16)
        aux_block = np.column_stack(
            [
                z_np,
                p_bayes,
                neg_log_surv,
                win_local_meta[s:e, 0],
                win_local_meta[s:e, 1],
                win_local_meta[s:e, 2],
                win_local_meta[s:e, 3],
                open_frac,
                win_local_meta[s:e, 4],
                win_local_meta[s:e, 5],
            ]
        )
        aux_f16[s:e] = aux_block.astype(np.float16)

    neg_log_surv_all = aux_f16[:, 2].astype(np.float32)
    for i in range(n_pairs):
        s, e = int(offsets[i]), int(offsets[i + 1])
        global_feats[i, 2] = float(neg_log_surv_all[s:e].sum())

    print(
        f"[{split_name}] Window encoding done in {time.monotonic() - t_enc:.1f}s.",
        flush=True,
    )

    data_dict = {
        "offsets": offsets,
        "emb_f16": emb_f16,
        "aux_f16": aux_f16,
        "global_feats": global_feats,
        "labels": labels.astype(np.float32),
        "canonical_seed_scores": canonical_seed_scores,
        "z_dup_all": z_dup_all,
        "stem_bits": all_stem_bits if compute_all_physics6d else None,
        "t_tok": all_t_tok if compute_all_physics6d else None,
        "m_tok": all_m_tok if compute_all_physics6d else None,
        "phys6d": all_phys6d,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save(data_dict, tmp_path)
    tmp_path.replace(cache_path)
    return data_dict


class CSRUTRDataset(Dataset):
    """Dataset indexing ragged CSR window arrays per (UTR, miRNA) pair."""

    def __init__(self, cache_dict: dict):
        self.offsets = cache_dict["offsets"]
        self.emb_f16 = cache_dict["emb_f16"]
        self.aux_f16 = cache_dict["aux_f16"]
        self.global_feats = cache_dict["global_feats"]
        self.labels = cache_dict["labels"]

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> int:
        return idx


def make_csr_collate_fn(dataset: CSRUTRDataset):
    """Build padded [B, W_max, 266] batch collate function."""
    offsets = dataset.offsets
    emb_f16 = dataset.emb_f16
    aux_f16 = dataset.aux_f16
    global_feats = dataset.global_feats
    labels = dataset.labels

    def collate(indices: list[int]):
        bsz = len(indices)
        lengths = [int(offsets[i + 1] - offsets[i]) for i in indices]
        w_max = max(lengths)

        x_pad = np.zeros((bsz, w_max, 266), dtype=np.float32)
        mask = np.zeros((bsz, w_max), dtype=bool)
        g_batch = global_feats[indices]
        y_batch = labels[indices]

        for b, idx in enumerate(indices):
            s, e = int(offsets[idx]), int(offsets[idx + 1])
            w = e - s
            x_pad[b, :w, :256] = emb_f16[s:e]
            x_pad[b, :w, 256:] = aux_f16[s:e]
            mask[b, :w] = True

        return (
            torch.from_numpy(x_pad),
            torch.from_numpy(mask),
            torch.from_numpy(g_batch),
            torch.from_numpy(y_batch),
        )

    return collate
