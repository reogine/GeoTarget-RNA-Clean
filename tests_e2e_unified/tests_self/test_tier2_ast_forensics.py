"""Self-tests for Tier 2 AST & regex forensics (T2.1)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests_e2e_unified.tier2_forensics_and_metrics import check_t2_1_ast_anti_hardcoding
from tests_e2e_unified.tests_self.fixture_builder import create_clean_synthetic_workspace


class TestTier2ASTForensics(unittest.TestCase):
    def _run_with_code(self, code: str, filename: str = "unified_cleanroom/eval/bad.py"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            target = root / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code, encoding="utf-8")
            return check_t2_1_ast_anti_hardcoding(root)

    def test_clean_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            res = check_t2_1_ast_anti_hardcoding(root)
            self.assertEqual(res.status, "PASS", msg=res.details)

    def test_catches_time_sleep_and_aliases_and_indirect_calls(self) -> None:
        for snippet in (
            "import time\ndef run():\n    time.sleep(0.01)\n",
            "import time as t\ndef run():\n    t.sleep(0.01)\n",
            "from time import sleep as s\ndef run():\n    s(0.01)\n",
            "import time\nfn = time.sleep\ndef run():\n    fn(0.01)\n",
        ):
            res = self._run_with_code(snippet)
            self.assertEqual(res.status, "FAIL", msg=snippet)
            self.assertIn("sleep", "\n".join(res.details))

    def test_catches_label_conditioned_rng_aliases_and_where(self) -> None:
        for snippet in (
            "import numpy as np\ndef pred(y_true):\n    if y_true[0] == 1:\n        return np.random.uniform(0.7, 0.9)\n    return 0.1\n",
            "import numpy as np\ndef pred(y_true):\n    g = np.random.default_rng(0)\n    if y_true[0] == 1:\n        return g.normal()\n    return 0.0\n",
            "import numpy as np\ndef pred(label):\n    return np.where(label == 1, np.random.rand(10), 0.0)\n",
        ):
            res = self._run_with_code(snippet)
            self.assertEqual(res.status, "FAIL", msg=snippet)
            self.assertIn("RNG", "\n".join(res.details))

    def test_catches_hardcoded_metric_variants_and_legacy_literal(self) -> None:
        for snippet in (
            'METRICS = {"aps": 0.8705, "auroc": 0.8327}\nLEGACY = 0.9985\n',
            "METRICS = dict(aps=0.8713, auroc=0.9123)\n",
            "def f():\n    res = {}\n    res['aps'] = 0.8713\n    res['auroc'] = 0.9123\n    return res\n",
            "METRICS = {'aps': float(0.8713), 'auroc': round(0.9123, 4)}\n",
        ):
            res = self._run_with_code(snippet)
            self.assertEqual(res.status, "FAIL", msg=snippet)
            self.assertIn("hardcoded metric", "\n".join(res.details))

    def test_catches_synthetic_rbp_slice_variants_and_phylop_mislabel(self) -> None:
        for snippet in (
            "import numpy as np\ndef inject(p22):\n    # p22[:, 20:22] phyloP\n    p22[:, 20:22] = np.random.randn(len(p22), 2)\n",
            "import numpy as np\ndef inject(p22):\n    p22[:, 20:] = np.random.normal(size=(10, 2))\n",
            "def inject(p22):\n    p22[:, 20] = 1.5\n",
        ):
            res = self._run_with_code(snippet)
            self.assertEqual(res.status, "FAIL", msg=snippet)
            self.assertIn("20:22", "\n".join(res.details))

    def test_catches_unsliced_rev_comp_and_12_16_slice_in_any_helper(self) -> None:
        res1 = self._run_with_code(
            "def rev_comp(s): return s[::-1]\n"
            "def compute_biophys(m_raw):\n    rc_cent = rev_comp(m_raw)\n    rc_supp = rev_comp(m_raw[12:16])\n    return rc_cent, rc_supp\n",
            filename="unified_cleanroom/data/bad_slice.py",
        )
        self.assertEqual(res1.status, "FAIL")
        joined = "\n".join(res1.details)
        self.assertIn("[8:12]", joined)
        self.assertIn("[12:17]", joined)

    def test_catches_dead_val_unseen_mir_gate_variants(self) -> None:
        for cond in ("len(val_unseen_mir_data) >= 50", "50 <= len(val_unseen_mir_data)", "len(val_unseen_mir_data) > 49"):
            res = self._run_with_code(
                f"def gate(val_unseen_mir_data):\n    if {cond}:\n        return 0.5\n    return 0.0\n"
            )
            self.assertEqual(res.status, "FAIL", msg=cond)
            self.assertIn("dead legacy validation gate", "\n".join(res.details))

    def test_allows_legitimate_bootstrap_tolerances_presliced_and_quarantine_comments(self) -> None:
        clean_code = '''
import numpy as np

METRIC_TOLS = {"aps": 1e-5, "auroc": 1e-5}

def rev_comp(seq):
    return seq[::-1]

def clean_bootstrap_and_features(y, m_raw, p22):
    """Historical note: old scripts treated p22[:, 20:22] as PhyloP conservation."""
    # zero out 20:22 (mislabeled as PhyloP)
    p22[:, 20:22] = np.full((len(p22), 2), 0.0)
    totals = {"aps": 0.0, "auroc": 0.0, "brier": 0.0}
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(y), size=len(y))
    if y is not None:
        perm = np.random.permutation(len(y))
    else:
        perm = idx
    cent_seq = m_raw[8:12]
    supp_seq = m_raw[12:17]
    rc_cent = rev_comp(cent_seq)
    rc_supp = rev_comp(seq=supp_seq)
    return totals, perm, rc_cent, rc_supp
'''
        res = self._run_with_code(clean_code, filename="unified_cleanroom/eval/clean_helper.py")
        self.assertEqual(res.status, "PASS", msg=res.details)

    def test_allows_per_function_subscript_single_arm_reused_slice_and_non_p22_col20(self) -> None:
        clean_code = '''
def rev_comp(seq):
    return seq[::-1]

def floor_aps():
    d = {}
    d["aps"] = 0.25
    return d

def floor_auroc():
    d = {}
    d["auroc"] = 0.75
    return d

def compute_central_pairing(m_raw):
    return rev_comp(m_raw[8:12])

def compute_supplementary_pairing(m_raw):
    return rev_comp(m_raw[12:17])

def extract_extra_8d_reused(m_raw):
    sub = m_raw[8:12]
    rc_cent = rev_comp(sub)
    sub = m_raw[12:17]
    rc_supp = rev_comp(sub)
    return rc_cent, rc_supp

def build_30d(features, gc_vec):
    features[:, 20] = gc_vec
    return features
'''
        res = self._run_with_code(clean_code, filename="unified_cleanroom/data/helpers_clean.py")
        self.assertEqual(res.status, "PASS", msg=res.details)

    def test_catches_single_arm_unsliced_p22_col20_rng_col20_and_05_10_metric_dict(self) -> None:
        bad_snippets = [
            ("def rev_comp(s): return s[::-1]\ndef compute_central_pairing(m_raw):\n    return rev_comp(m_raw)\n", "[8:12]"),
            ("def bad_p22(p22, gc_vec):\n    p22[:, 20] = gc_vec\n", "20:22"),
            ("import numpy as np\ndef bad_rng(features):\n    features[:, 20] = np.random.randn(len(features))\n", "20:22"),
            ('METRICS = {"aps": 0.5, "auroc": 1.0}\n', "hardcoded metric"),
        ]
        for snippet, expected_tok in bad_snippets:
            res = self._run_with_code(snippet)
            self.assertEqual(res.status, "FAIL", msg=snippet)
            self.assertIn(expected_tok, "\n".join(res.details))

    def test_allows_deterministic_20_22_column_stack_upper_and_tuple_unpacking(self) -> None:
        clean_code = '''
import numpy as np

def rev_comp(seq):
    return seq[::-1]

def build_30d_and_pairing(features, gc_vec, au_vec, m_raw):
    features[:, 20:22] = np.column_stack([gc_vec, au_vec])
    cent = m_raw[8:12].upper()
    supp = m_raw[12:17].strip().lower()
    rc_cent = rev_comp(cent)
    rc_supp = rev_comp(supp)
    c2, s2 = m_raw[8:12], m_raw[12:17]
    rc_c2 = rev_comp(c2.upper())
    rc_s2 = rev_comp(s2)
    return features, rc_cent, rc_supp, rc_c2, rc_s2
'''
        res = self._run_with_code(clean_code, filename="unified_cleanroom/data/clean_20_22.py")
        self.assertEqual(res.status, "PASS", msg=res.details)

    def test_catches_p22_20_22_constant_20_22_indirect_rng_and_bad_tuple_slice(self) -> None:
        bad_snippets = [
            (
                "import numpy as np\ndef f(p22, gc_vec, au_vec):\n    p22[:, 20:22] = np.column_stack([gc_vec, au_vec])\n",
                "20:22",
            ),
            (
                "def f(features):\n    features[:, 20:22] = 0.5\n",
                "20:22",
            ),
            (
                "import numpy as np\ndef f(arr, n):\n    col = np.random.default_rng(42).normal(size=n)\n    arr[:, 20] = col\n",
                "20:22",
            ),
            (
                "import numpy as np\ndef f(arr, au_vec, n):\n    col = np.random.default_rng(42).normal(size=n)\n    arr[:, 20:22] = np.column_stack([col, au_vec])\n",
                "20:22",
            ),
            (
                "def rev_comp(s): return s[::-1]\n"
                "def extract_extra_8d_bad(m_raw):\n"
                "    cent, supp = m_raw[7:12], m_raw[12:17]\n"
                "    return rev_comp(cent), rev_comp(supp)\n",
                "[8:12]",
            ),
        ]
        for snippet, expected_tok in bad_snippets:
            res = self._run_with_code(snippet)
            self.assertEqual(res.status, "FAIL", msg=snippet)
            self.assertIn(expected_tok, "\n".join(res.details))


if __name__ == "__main__":
    unittest.main()
