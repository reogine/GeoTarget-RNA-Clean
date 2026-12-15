"""Clean-room sequence encoding, Bartel seed hierarchy, and biophysical feature extraction."""
from __future__ import annotations

import numpy as np
import torch
import RNA

_RC_MAP = {"A": "U", "U": "A", "C": "G", "G": "C", "N": "N"}

_NUC_LUT = np.full(256, 4, dtype=np.uint8)
_NUC_LUT[ord("A")] = 0
_NUC_LUT[ord("a")] = 0
_NUC_LUT[ord("C")] = 1
_NUC_LUT[ord("c")] = 1
_NUC_LUT[ord("G")] = 2
_NUC_LUT[ord("g")] = 2
_NUC_LUT[ord("U")] = 3
_NUC_LUT[ord("u")] = 3
_NUC_LUT[ord("T")] = 3
_NUC_LUT[ord("t")] = 3


def normalize_rna(seq: str) -> str:
    """Normalize nucleic acid string to uppercase RNA alphabet (T -> U)."""
    return str(seq).strip().upper().replace("T", "U")


def rev_comp(seq: str) -> str:
    """Compute RNA reverse complement of an already-normalized sequence."""
    return "".join(_RC_MAP.get(c, "N") for c in reversed(seq))


def classify_seed_type(target_raw: str, mirna_raw: str) -> str:
    """Classify canonical Bartel seed-match hierarchy between target and miRNA."""
    t_seq = normalize_rna(target_raw)
    m_seq = normalize_rna(mirna_raw)
    if len(m_seq) < 8:
        return "5_Non_Canonical"
    rc_2_8 = rev_comp(m_seq[1:8])
    rc_2_7 = rc_2_8[1:7]
    rc_3_8 = rc_2_8[0:6]
    if (rc_2_8 + "A") in t_seq:
        return "1_8mer"
    if rc_2_8 in t_seq:
        return "2_7mer_m8"
    if (rc_2_7 + "A") in t_seq:
        return "3_7mer_A1"
    if rc_2_7 in t_seq or rc_3_8 in t_seq:
        return "4_6mer"
    return "5_Non_Canonical"


def encode_sequences_and_fixed_extra_8d(
    genes: list[str] | np.ndarray,
    mirnas: list[str] | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode 50-nt target, 26-nt miRNA tokens, and corrected 8D antiparallel biophysics.

    Fixes legacy D5 bug by normalizing m_norm first and slicing m_norm[8:12] (central)
    and m_norm[12:17] (supplementary) prior to calling rev_comp.
    """
    n_rows = len(genes)
    t_tok = np.full((n_rows, 50), 4, dtype=np.uint8)
    m_tok = np.full((n_rows, 26), 4, dtype=np.uint8)
    extra_8d = np.zeros((n_rows, 8), dtype=np.float32)

    for i in range(n_rows):
        g_norm = str(genes[i]).strip().upper().replace("T", "U")
        m_norm = str(mirnas[i]).strip().upper().replace("T", "U")

        g_bytes = np.frombuffer(g_norm[:50].encode("ascii", "ignore"), dtype=np.uint8)
        m_bytes = np.frombuffer(m_norm[:26].encode("ascii", "ignore"), dtype=np.uint8)
        t_tok[i, :len(g_bytes)] = _NUC_LUT[g_bytes]
        m_tok[i, :len(m_bytes)] = _NUC_LUT[m_bytes]

        if len(m_norm) >= 8 and len(g_norm) >= 15:
            rc_2_8 = rev_comp(m_norm[1:8])
            rc_2_7 = rc_2_8[1:7]
            rc_3_8 = rc_2_8[0:6]

            is_8mer = 1.0 if (rc_2_8 + "A") in g_norm else 0.0
            is_7mer_m8 = 1.0 if rc_2_8 in g_norm else 0.0
            is_7mer_a1 = 1.0 if (rc_2_7 + "A") in g_norm else 0.0
            is_6mer = 1.0 if (rc_2_7 in g_norm or rc_3_8 in g_norm) else 0.0

            seed_rev = m_norm[1:8][::-1]
            best_mm, best_wob, best_pos = 99, 99, 0
            for pos in range(len(g_norm) - 7):
                sub = g_norm[pos:pos + 7]
                mm, wob = 0, 0
                for sc, tc in zip(seed_rev, sub):
                    if (
                        (sc == "A" and tc == "U")
                        or (sc == "U" and tc == "A")
                        or (sc == "C" and tc == "G")
                        or (sc == "G" and tc == "C")
                    ):
                        pass
                    elif (sc == "G" and tc == "U") or (sc == "U" and tc == "G"):
                        wob += 1
                    else:
                        mm += 1
                if (mm, wob) < (best_mm, best_wob):
                    best_mm, best_wob, best_pos = mm, wob, pos

            true_t1a = 1.0 if (best_pos + 7 < len(g_norm) and g_norm[best_pos + 7] == "A") else 0.0

            center_score = 0.0
            if best_pos >= 4 and len(m_norm) >= 12:
                cent_slice = m_norm[8:12]
                rc_cent = rev_comp(cent_slice)
                t_cent = g_norm[best_pos - 4:best_pos]
                for a_nt, b_nt in zip(rc_cent, t_cent):
                    if a_nt == b_nt:
                        center_score += 1.0
                    elif (a_nt == "C" and b_nt == "U") or (a_nt == "A" and b_nt == "G"):
                        center_score += 0.5

            supp_best = 0.0
            if best_pos >= 8 and len(m_norm) >= 17:
                supp_slice = m_norm[12:17]
                rc_supp = rev_comp(supp_slice)
                for shift in range(-2, 3):
                    st = best_pos - 9 + shift
                    if 0 <= st and st + 5 <= len(g_norm):
                        t_supp = g_norm[st:st + 5]
                        sc_val = sum(
                            1.0
                            if a_nt == b_nt
                            else (0.5 if (a_nt == "C" and b_nt == "U") or (a_nt == "A" and b_nt == "G") else 0.0)
                            for a_nt, b_nt in zip(rc_supp, t_supp)
                        )
                        if sc_val > supp_best:
                            supp_best = sc_val

            seed_gc = (m_norm[1:8].count("G") + m_norm[1:8].count("C")) / 7.0

            extra_8d[i, 0] = is_8mer
            extra_8d[i, 1] = is_7mer_m8
            extra_8d[i, 2] = is_7mer_a1
            extra_8d[i, 3] = is_6mer
            extra_8d[i, 4] = true_t1a
            extra_8d[i, 5] = center_score / 4.0
            extra_8d[i, 6] = supp_best / 5.0
            extra_8d[i, 7] = seed_gc

    return torch.from_numpy(t_tok), torch.from_numpy(m_tok), torch.from_numpy(extra_8d)


def sanitize_physics_22d(p22: torch.Tensor) -> torch.Tensor:
    """Zero-fill retired synthetic RBP channels and unused conservation slots."""
    out = p22.clone()
    out[:, 15:17] = 0.0
    out[:, 20:22] = 0.0
    return out


def find_best_seed_match(mrna: str, mirna: str) -> tuple[int, float, float]:
    """Find optimal 7-nt seed alignment (miRNA pos 2-8) returning (pos, mismatches, wobbles)."""
    if len(mirna) < 8:
        return 0, 0.0, 0.0
    seed = mirna[1:8]
    best_mismatches = 999
    best_pos = 0
    best_wobbles = 0
    for i in range(max(0, len(mrna) - 7)):
        target = mrna[i:i + 7]
        mismatches = 0
        wobbles = 0
        for m_char, t_char in zip(seed[::-1], target):
            if (
                (m_char == "A" and t_char == "U")
                or (m_char == "U" and t_char == "A")
                or (m_char == "C" and t_char == "G")
                or (m_char == "G" and t_char == "C")
            ):
                pass
            elif (m_char == "G" and t_char == "U") or (m_char == "U" and t_char == "G"):
                wobbles += 1
            else:
                mismatches += 1
        if mismatches < best_mismatches:
            best_mismatches = mismatches
            best_pos = i
            best_wobbles = wobbles
    return best_pos, float(best_mismatches), float(best_wobbles)


def extract_canonical_physics_6d(gene_raw: str, mirna_raw: str) -> np.ndarray:
    """Compute canonical 6D sequence-only biophysical vector via ViennaRNA 2.7.2."""
    gene_u = normalize_rna(gene_raw)
    mirna_u = normalize_rna(mirna_raw)

    best_pos, seed_mismatches, seed_wobbles = find_best_seed_match(gene_u, mirna_u)
    _, mfe_dimer = RNA.fold_compound(gene_u + "&" + mirna_u).mfe()
    duplex = RNA.duplexfold(gene_u, mirna_u)
    duplex_energy = float(duplex.energy) if duplex else 0.0

    flank_seq = gene_u[max(0, best_pos - 5):best_pos] + gene_u[best_pos + 7:best_pos + 12]
    flanking_au = sum(1 for c in flank_seq if c in ("A", "U")) / max(1, len(flank_seq))
    asymmetric_bulge = abs(len(gene_u) - len(mirna_u)) * 0.1

    return np.array(
        [
            seed_mismatches,
            duplex_energy,
            seed_wobbles,
            asymmetric_bulge,
            float(mfe_dimer),
            float(flanking_au),
        ],
        dtype=np.float32,
    )


def compute_rnaduplex_energy(gene_raw: str, mirna_raw: str) -> float:
    """Compute ViennaRNA RNA.duplexfold minimum free energy (kcal/mol)."""
    gene_u = normalize_rna(gene_raw)
    mirna_u = normalize_rna(mirna_raw)
    duplex = RNA.duplexfold(gene_u, mirna_u)
    return float(duplex.energy) if duplex else 0.0
