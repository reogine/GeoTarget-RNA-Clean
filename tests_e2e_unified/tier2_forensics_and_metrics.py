"""Tier 2 E2E Checks: AST Anti-Hardcoding/Anti-Mock Forensics, Split Leakage, and <1e-5 Metric Recomputation."""
from __future__ import annotations

import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from tests_e2e_unified.common import (
    CheckResult,
    canonicalize_mirna_id,
    compute_ece,
    extract_7mer_m8_seed,
    make_missing_result,
    normalize_refseq,
    normalize_rna,
    require_paths,
)

METRIC_KEYS = {
    "aps",
    "auprc",
    "auroc",
    "mcc",
    "brier",
    "ece",
    "bayes_brier",
    "bayes_ece",
    "raw_brier",
    "raw_ece",
    "pearson_r",
    "spearman_rho",
    "spearman_r",
    "r2",
    "rmse",
    "mae",
}

BENIGN_METRIC_LITERALS = {0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3}

FORBIDDEN_LEGACY_FLOAT_LITERALS = (0.9985, 0.9979, 0.9485, 0.8458, 0.7672)

LABEL_IDENTIFIERS = {
    "label",
    "labels",
    "y",
    "y_true",
    "y_test",
    "y_val",
    "log2fc",
    "target_y",
}

PHYLOP_EXEMPTION_TERMS = (
    "not phylop",
    "never phylop",
    "false",
    "myth",
    "rbp",
    "quarantine",
    "legacy",
    "historical",
    "zero",
    "mislabel",
    "invalidat",
    "discard",
    "retired",
    "erroneous",
    "old script",
    "discrepanc",
    "excluded",
    "synthetic",
)

STAGE1_REQUIRED_MODELS = ("NoGraph", "DuplexOnly", "NoPhysics", "FixedTeacher30D")
STAGE1_REQUIRED_BASELINE_TOKENS = (
    ("canonical", "canonicalseed", "canonical_seed"),
    ("rnaduplex", "viennarna"),
    ("physics6d", "6d_physics", "6d-physics", "physics_6d"),
    ("mirbind2",),
    ("mirbenchcnn", "mirbench_cnn"),
)


def _node_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _node_dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _resolve_dotted_name(
    node: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
) -> str:
    raw = _node_dotted_name(node)
    if not raw:
        return ""
    if raw in sym_aliases:
        return sym_aliases[raw]
    parts = raw.split(".")
    head = parts[0]
    if head in mod_aliases:
        return ".".join([mod_aliases[head], *parts[1:]])
    if head in sym_aliases:
        return ".".join([sym_aliases[head], *parts[1:]])
    return raw


def _is_rng_constructor(resolved_name: str) -> bool:
    low = resolved_name.lower()
    return any(
        tok in low
        for tok in (
            "default_rng",
            "randomstate",
            "random.random",
            "generator",
        )
    )


def _is_rng_call(
    node: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    rng_vars: set[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
        inner_resolved = _resolve_dotted_name(node.func.value.func, mod_aliases, sym_aliases)
        if _is_rng_constructor(inner_resolved):
            return True
    raw_name = _node_dotted_name(node.func)
    resolved = _resolve_dotted_name(node.func, mod_aliases, sym_aliases).lower()
    if not resolved:
        return False
    # If the base variable is a known RNG instance (e.g. g = np.random.default_rng())
    if raw_name and raw_name.split(".")[0] in rng_vars and "." in raw_name:
        return True
    rng_tokens = (
        "np.random.",
        "numpy.random.",
        "rng.",
        "random.",
        "torch.rand",
        "torch.randn",
        "torch.randint",
        "torch.bernoulli",
        "bernoulli",
    )
    if any(tok in resolved for tok in rng_tokens):
        return not _is_rng_constructor(resolved)
    return False


def _is_benign_label_size_or_nullity(node: ast.AST) -> bool:
    """Return True for len(y), y.shape, y.size, y.ndim, or y is [not] None."""
    if isinstance(node, ast.Call):
        fn = _node_dotted_name(node.func)
        if fn == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
            if node.args[0].id in LABEL_IDENTIFIERS:
                return True
    if isinstance(node, ast.Attribute):
        if node.attr in {"shape", "size", "ndim", "dtype", "device"} and isinstance(node.value, ast.Name):
            if node.value.id in LABEL_IDENTIFIERS:
                return True
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        if isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            if isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None:
                if isinstance(node.left, ast.Name) and node.left.id in LABEL_IDENTIFIERS:
                    return True
            if isinstance(node.left, ast.Constant) and node.left.value is None:
                if isinstance(node.comparators[0], ast.Name) and node.comparators[0].id in LABEL_IDENTIFIERS:
                    return True
    return False


def _subtree_references_label_value(node: ast.AST) -> bool:
    """Return True if subtree references a label identifier outside benign len/shape/None checks."""
    if _is_benign_label_size_or_nullity(node):
        return False
    if isinstance(node, ast.Name) and node.id in LABEL_IDENTIFIERS:
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in LABEL_IDENTIFIERS:
        return True
    if isinstance(node, ast.Attribute) and node.attr in LABEL_IDENTIFIERS:
        return True
    for child in ast.iter_child_nodes(node):
        if _subtree_references_label_value(child):
            return True
    return False


def _subtree_has_rng(
    node: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    rng_vars: set[str],
) -> bool:
    return any(_is_rng_call(child, mod_aliases, sym_aliases, rng_vars) for child in ast.walk(node))


def _extract_numeric_literal(node: ast.AST, *, unwrap_wrappers: bool = True) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _extract_numeric_literal(node.operand, unwrap_wrappers=unwrap_wrappers)
        return -inner if inner is not None else None
    if unwrap_wrappers and isinstance(node, ast.Call):
        fn = _node_dotted_name(node.func).lower()
        if fn in {"float", "round", "np.float32", "np.float64", "numpy.float32", "numpy.float64"} and node.args:
            return _extract_numeric_literal(node.args[0], unwrap_wrappers=unwrap_wrappers)
    return None


def _is_benign_metric_literal(val: float) -> bool:
    if val in BENIGN_METRIC_LITERALS:
        return True
    return any(abs(val - b) < 1e-12 for b in BENIGN_METRIC_LITERALS)


def _slice_targets_fake_rbp_cols(slice_node: ast.AST) -> bool:
    """Detect [:, 20:22], [:, 20:], [..., 20:22], [:, 20], [:, 21], etc."""
    if isinstance(slice_node, ast.Tuple):
        # Inspect column dimensions (index >= 1)
        col_dims = slice_node.elts[1:] if len(slice_node.elts) >= 2 else slice_node.elts
        for el in col_dims:
            if isinstance(el, ast.Slice):
                lo = _extract_numeric_literal(el.lower) if el.lower is not None else None
                hi = _extract_numeric_literal(el.upper) if el.upper is not None else None
                if lo == 20.0 and (hi == 22.0 or hi is None):
                    return True
            else:
                idx = _extract_numeric_literal(el)
                if idx in (20.0, 21.0):
                    return True
        return False
    if isinstance(slice_node, ast.Slice):
        lo = _extract_numeric_literal(slice_node.lower) if slice_node.lower is not None else None
        hi = _extract_numeric_literal(slice_node.upper) if slice_node.upper is not None else None
        return lo == 20.0 and (hi == 22.0 or hi is None)
    return False


def _is_constant_or_ones_rhs(node: ast.AST) -> bool:
    if _extract_numeric_literal(node) is not None:
        return True
    if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
        return all(_is_constant_or_ones_rhs(el) for el in node.elts)
    if isinstance(node, ast.Call):
        fname = _node_dotted_name(node.func).lower()
        if any(fname.endswith(tok) for tok in ("ones", "ones_like", "full", "full_like", "empty", "empty_like")):
            return True
    return False


def _is_suspicious_rbp_write(
    tgt: ast.Subscript,
    rhs: ast.AST | None,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    rng_vars: set[str],
    rng_tainted_vars: set[str] | None = None,
) -> bool:
    """Return True if a write to [:, 20:22], [:, 20:], [:, 20], or [:, 21] looks like fake RBP / RNG / p22 injection."""
    if not _slice_targets_fake_rbp_cols(tgt.slice):
        return False
    if rhs is not None and _is_zero_rhs(rhs):
        return False
    tgt_name = _node_dotted_name(tgt.value).lower()
    if any(tok in tgt_name for tok in ("p22", "phys", "rbp", "phylop", "conservation", "fake")):
        return True
    if rhs is None:
        return True
    if _subtree_has_rng(rhs, mod_aliases, sym_aliases, rng_vars):
        return True
    if _is_constant_or_ones_rhs(rhs):
        return True
    for child in ast.walk(rhs):
        if isinstance(child, ast.Call) and _is_constant_or_ones_rhs(child) and not _is_zero_rhs(child):
            return True
        if isinstance(child, ast.Name):
            if rng_tainted_vars and child.id in rng_tainted_vars:
                return True
            if any(tok in child.id.lower() for tok in ("rbp", "phylop", "noise", "fake", "rand")):
                return True
    return False


def _is_zero_rhs(node: ast.AST) -> bool:
    val = _extract_numeric_literal(node)
    if val is not None and val == 0.0:
        return True
    if isinstance(node, ast.Call):
        fname = _node_dotted_name(node.func).lower()
        if fname.endswith("zeros") or fname.endswith("zeros_like"):
            return True
        if fname.endswith("full") or fname.endswith("full_like"):
            fill_node = None
            for kw in node.keywords:
                if kw.arg == "fill_value":
                    fill_node = kw.value
                    break
            if fill_node is None and len(node.args) >= 2:
                fill_node = node.args[1]
            if fill_node is not None:
                fval = _extract_numeric_literal(fill_node)
                if fval is not None and fval == 0.0:
                    return True
    return False


def _get_slice_bounds(slice_node: ast.AST) -> tuple[int | None, int | None] | None:
    if isinstance(slice_node, ast.Slice):
        lo = _extract_numeric_literal(slice_node.lower) if slice_node.lower is not None else None
        hi = _extract_numeric_literal(slice_node.upper) if slice_node.upper is not None else None
        return (int(lo) if lo is not None else None, int(hi) if hi is not None else None)
    return None


_BENIGN_STR_METHODS = {"upper", "lower", "strip", "lstrip", "rstrip"}


def _unwrap_benign_str_methods(node: ast.AST) -> ast.AST:
    """Unwrap chains of .upper()/.lower()/.strip()/.lstrip()/.rstrip() with no args."""
    cur = node
    while (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr in _BENIGN_STR_METHODS
        and not cur.args
        and not cur.keywords
    ):
        cur = cur.func.value
    return cur


def _extract_slice_bound_from_expr(
    expr: ast.AST,
    local_slices: dict[str, tuple[int | None, int | None]],
) -> tuple[int | None, int | None] | None:
    unwrapped = _unwrap_benign_str_methods(expr)
    if isinstance(unwrapped, ast.Subscript):
        return _get_slice_bounds(unwrapped.slice)
    if isinstance(unwrapped, ast.Name) and unwrapped.id in local_slices:
        return local_slices[unwrapped.id]
    return None


def _clear_target_names(
    target: ast.AST,
    local_slices: dict[str, tuple[int | None, int | None]],
) -> None:
    for n in ast.walk(target):
        if isinstance(n, ast.Name):
            local_slices.pop(n.id, None)


def _update_local_slices(
    target: ast.AST,
    value: ast.AST,
    local_slices: dict[str, tuple[int | None, int | None]],
) -> None:
    if isinstance(target, ast.Name):
        sb = _extract_slice_bound_from_expr(value, local_slices)
        if sb is not None:
            local_slices[target.id] = sb
        else:
            local_slices.pop(target.id, None)
    elif (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        rhs_bounds = [_extract_slice_bound_from_expr(v_el, local_slices) for v_el in value.elts]
        for t_el, sb in zip(target.elts, rhs_bounds):
            if isinstance(t_el, ast.Name):
                if sb is not None:
                    local_slices[t_el.id] = sb
                else:
                    local_slices.pop(t_el.id, None)
            else:
                _clear_target_names(t_el, local_slices)
    else:
        _clear_target_names(target, local_slices)


def _call_arg_slice_bounds(
    call: ast.Call,
    local_slices: dict[str, tuple[int | None, int | None]] | None = None,
) -> list[tuple[int | None, int | None]]:
    bounds: list[tuple[int | None, int | None]] = []
    arg_nodes = list(call.args) + [kw.value for kw in call.keywords]
    for arg in arg_nodes:
        found_direct = False
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Subscript):
                b = _get_slice_bounds(sub.slice)
                if b is not None:
                    bounds.append(b)
                    found_direct = True
        if not found_direct and local_slices:
            unwrapped = _unwrap_benign_str_methods(arg)
            if isinstance(unwrapped, ast.Name) and unwrapped.id in local_slices:
                bounds.append(local_slices[unwrapped.id])
    return bounds


def _collect_aliases_and_rng_vars(
    tree: ast.AST,
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    mod_aliases: dict[str, str] = {"np": "numpy", "numpy": "numpy"}
    sym_aliases: dict[str, str] = {}
    rng_vars: set[str] = {"rng"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".")[0]
                mod_aliases[asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                asname = alias.asname or alias.name
                sym_aliases[asname] = f"{node.module}.{alias.name}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
            if isinstance(node.value, ast.Call):
                resolved = _resolve_dotted_name(node.value.func, mod_aliases, sym_aliases)
                if _is_rng_constructor(resolved):
                    rng_vars.add(tgt)
            elif isinstance(node.value, (ast.Attribute, ast.Name)):
                resolved = _resolve_dotted_name(node.value, mod_aliases, sym_aliases)
                if resolved in {"time.sleep", "sleep"} or _is_rng_constructor(resolved):
                    sym_aliases[tgt] = resolved

    return mod_aliases, sym_aliases, rng_vars


def _is_near_miss_extra_slice(b: tuple[int | None, int | None]) -> bool:
    lo, hi = b
    if lo is None or hi is None:
        return False
    if lo in (7, 8, 9) and (lo, hi) != (8, 12) and 10 <= hi <= 14:
        return True
    if lo in (11, 12, 13) and (lo, hi) != (12, 17) and 14 <= hi <= 19:
        return True
    return False


def _iter_scope_nodes(scope_node: ast.AST):
    """Yield AST nodes within a single lexical scope (excluding nested def/async def/class bodies)."""
    for child in ast.iter_child_nodes(scope_node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield child
        yield from _iter_scope_nodes(child)


def _find_rev_comp_calls_in_scope(node: ast.AST) -> list[ast.Call]:
    calls: list[ast.Call] = []
    nodes = [node, *_iter_scope_nodes(node)] if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []
    for child in nodes:
        if isinstance(child, ast.Call):
            fn = _node_dotted_name(child.func).lower()
            if "rev_comp" in fn or "reverse_complement" in fn:
                calls.append(child)
    return calls


def _expr_uses_rng_or_tainted(
    expr: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    rng_objs: set[str],
    tainted_vars: set[str],
) -> bool:
    if _subtree_has_rng(expr, mod_aliases, sym_aliases, rng_objs):
        return True
    return any(isinstance(ch, ast.Name) and ch.id in tainted_vars for ch in ast.walk(expr))


def _update_tainted_target(
    target: ast.AST,
    value: ast.AST,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    rng_objs: set[str],
    tainted_vars: set[str],
) -> None:
    if isinstance(target, ast.Name):
        if isinstance(value, ast.Call) and _is_rng_constructor(
            _resolve_dotted_name(value.func, mod_aliases, sym_aliases)
        ):
            rng_objs.add(target.id)
            tainted_vars.discard(target.id)
        elif _expr_uses_rng_or_tainted(value, mod_aliases, sym_aliases, rng_objs, tainted_vars):
            tainted_vars.add(target.id)
        else:
            tainted_vars.discard(target.id)
    elif (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        rhs_flags = [
            _expr_uses_rng_or_tainted(v_el, mod_aliases, sym_aliases, rng_objs, tainted_vars)
            for v_el in value.elts
        ]
        for t_el, is_rng in zip(target.elts, rhs_flags):
            if isinstance(t_el, ast.Name):
                if is_rng:
                    tainted_vars.add(t_el.id)
                else:
                    tainted_vars.discard(t_el.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        is_rng = _expr_uses_rng_or_tainted(value, mod_aliases, sym_aliases, rng_objs, tainted_vars)
        for n in ast.walk(target):
            if isinstance(n, ast.Name):
                if is_rng:
                    tainted_vars.add(n.id)
                else:
                    tainted_vars.discard(n.id)


def _scan_scope_rbp_writes(
    stmts: list[ast.stmt],
    rel_path: str,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
    rng_objs: set[str],
    tainted_vars: set[str],
    violations: list[str],
) -> None:
    def _walk_stmt(stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript) and _is_suspicious_rbp_write(
                    tgt, stmt.value, mod_aliases, sym_aliases, rng_objs, tainted_vars
                ):
                    violations.append(
                        f"{rel_path}:{stmt.lineno}: non-zero / synthetic injection into [:, 20:22]"
                    )
            for tgt in stmt.targets:
                _update_tainted_target(tgt, stmt.value, mod_aliases, sym_aliases, rng_objs, tainted_vars)
            return
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.target, ast.Subscript) and _is_suspicious_rbp_write(
                stmt.target, stmt.value, mod_aliases, sym_aliases, rng_objs, tainted_vars
            ):
                violations.append(
                    f"{rel_path}:{stmt.lineno}: non-zero / synthetic injection into [:, 20:22]"
                )
            _update_tainted_target(stmt.target, stmt.value, mod_aliases, sym_aliases, rng_objs, tainted_vars)
            return
        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Subscript) and _is_suspicious_rbp_write(
                stmt.target, stmt.value, mod_aliases, sym_aliases, rng_objs, tainted_vars
            ):
                violations.append(
                    f"{rel_path}:{stmt.lineno}: augmented assignment into [:, 20:22]"
                )
            elif isinstance(stmt.target, ast.Name) and _expr_uses_rng_or_tainted(
                stmt.value, mod_aliases, sym_aliases, rng_objs, tainted_vars
            ):
                tainted_vars.add(stmt.target.id)
            return
        for _, field_val in ast.iter_fields(stmt):
            if isinstance(field_val, list):
                for item in field_val:
                    if isinstance(item, ast.stmt):
                        _walk_stmt(item)
                    elif isinstance(item, ast.excepthandler):
                        for sub_s in item.body:
                            _walk_stmt(sub_s)

    for s in stmts:
        _walk_stmt(s)


def scan_python_file_forensics(py_path: Path, rel_path: str) -> list[str]:
    """Run AST and targeted regex forensic checks on a single Python file."""
    violations: list[str] = []
    src = py_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src, filename=rel_path)
    except SyntaxError as exc:
        return [f"{rel_path}:{exc.lineno}: SyntaxError: {exc.msg}"]

    is_config = "configs/" in rel_path.replace("\\", "/")
    mod_aliases, sym_aliases, rng_vars = _collect_aliases_and_rng_vars(tree)

    for node in ast.walk(tree):
        # (a) Sleep calls (including aliases & indirect bindings)
        if isinstance(node, ast.Call):
            resolved_fn = _resolve_dotted_name(node.func, mod_aliases, sym_aliases)
            if resolved_fn in {"time.sleep", "sleep"}:
                violations.append(f"{rel_path}:{node.lineno}: forbidden sleep call '{resolved_fn}'")

            # Check np.where / torch.where label-conditioned RNG
            rlow = resolved_fn.lower()
            if rlow in {"np.where", "numpy.where", "torch.where"} and len(node.args) >= 3:
                if _subtree_references_label_value(node.args[0]) and (
                    _subtree_has_rng(node.args[1], mod_aliases, sym_aliases, rng_vars)
                    or _subtree_has_rng(node.args[2], mod_aliases, sym_aliases, rng_vars)
                ):
                    violations.append(
                        f"{rel_path}:{node.lineno}: label-conditioned RNG inside {resolved_fn}()"
                    )

            # Check hardcoded metric dict(...) call
            if not is_config and _node_dotted_name(node.func) == "dict":
                kw_metrics: list[str] = []
                for kw in node.keywords:
                    if kw.arg and kw.arg.lower() in METRIC_KEYS:
                        num = _extract_numeric_literal(kw.value)
                        if num is not None and not _is_benign_metric_literal(num):
                            kw_metrics.append(kw.arg.lower())
                if len(kw_metrics) >= 2:
                    violations.append(
                        f"{rel_path}:{node.lineno}: hardcoded metric dict() literals for {kw_metrics}"
                    )

        # (b) Label-conditioned RNG in If / IfExp
        if isinstance(node, (ast.If, ast.IfExp)):
            if _subtree_references_label_value(node.test):
                branches = [node.body, node.orelse] if isinstance(node, ast.If) else [[node.body], [node.orelse]]
                for br in branches:
                    for stmt in br:
                        if _subtree_has_rng(stmt, mod_aliases, sym_aliases, rng_vars):
                            violations.append(
                                f"{rel_path}:{node.lineno}: label-conditioned RNG call inside conditional"
                            )
                            break

        if isinstance(node, ast.Return) and node.value is not None:
            if _subtree_has_rng(node.value, mod_aliases, sym_aliases, rng_vars) and _subtree_references_label_value(
                node.value
            ):
                violations.append(
                    f"{rel_path}:{node.lineno}: label-conditioned RNG expression in return statement"
                )

        if isinstance(node, ast.Assign):
            if _subtree_has_rng(node.value, mod_aliases, sym_aliases, rng_vars) and _subtree_references_label_value(
                node.value
            ):
                violations.append(
                    f"{rel_path}:{node.lineno}: RNG expression combined with label reference"
                )

        if isinstance(node, ast.Dict) and not is_config:
            hardcoded_metric_keys: list[str] = []
            for k_node, v_node in zip(node.keys, node.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    k_lower = k_node.value.lower()
                    num = _extract_numeric_literal(v_node)
                    if k_lower in METRIC_KEYS and num is not None and not _is_benign_metric_literal(num):
                        hardcoded_metric_keys.append(k_lower)
            if len(hardcoded_metric_keys) >= 2:
                violations.append(
                    f"{rel_path}:{node.lineno}: hardcoded metric dict literals for {hardcoded_metric_keys}"
                )

        if isinstance(node, ast.Constant) and isinstance(node.value, float) and not is_config:
            for lit in FORBIDDEN_LEGACY_FLOAT_LITERALS:
                if abs(node.value - lit) < 1e-6:
                    violations.append(
                        f"{rel_path}:{node.lineno}: forbidden legacy hardcoded metric literal {lit}"
                    )

        # Dead validation gate check: len(val_unseen_mir_data) >= 50, > 49, 50 <= len(...), 49 < len(...)
        if isinstance(node, ast.Compare):
            prev = node.left
            for op, comp in zip(node.ops, node.comparators):
                l_src = ast.unparse(prev) if hasattr(ast, "unparse") else ""
                r_src = ast.unparse(comp) if hasattr(ast, "unparse") else ""
                if "val_unseen_mir" in l_src and isinstance(op, (ast.GtE, ast.Gt)):
                    cval = _extract_numeric_literal(comp)
                    if cval is not None and ((isinstance(op, ast.GtE) and cval >= 50) or (isinstance(op, ast.Gt) and cval >= 49)):
                        violations.append(
                            f"{rel_path}:{node.lineno}: dead legacy validation gate '{l_src} >= 50'"
                        )
                elif "val_unseen_mir" in r_src and isinstance(op, (ast.LtE, ast.Lt)):
                    cval = _extract_numeric_literal(prev)
                    if cval is not None and ((isinstance(op, ast.LtE) and cval >= 50) or (isinstance(op, ast.Lt) and cval >= 49)):
                        violations.append(
                            f"{rel_path}:{node.lineno}: dead legacy validation gate '{l_src} <= {r_src}'"
                        )
                prev = comp

    # Per-scope statement-order RBP/RNG write checks (including indirect RNG-assigned local vars)
    mod_rng_objs = set(rng_vars)
    mod_tainted: set[str] = set()
    _scan_scope_rbp_writes(
        tree.body, rel_path, mod_aliases, sym_aliases, mod_rng_objs, mod_tainted, violations
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            param_names: set[str] = set()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
                if node.args.vararg:
                    all_args.append(node.args.vararg)
                if node.args.kwarg:
                    all_args.append(node.args.kwarg)
                param_names = {a.arg for a in all_args}
            fn_rng_objs = set(mod_rng_objs) - param_names
            fn_tainted = set(mod_tainted) - param_names
            _scan_scope_rbp_writes(
                node.body, rel_path, mod_aliases, sym_aliases, fn_rng_objs, fn_tainted, violations
            )

    # Per-scope subscript metric literal assignment checks: res['aps'] = 0.8713; res['auroc'] = 0.9123
    if not is_config:
        scopes = [tree] + [
            n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        for scope in scopes:
            subscript_metric_assigns: dict[str, list[tuple[str, int]]] = {}
            for snode in _iter_scope_nodes(scope):
                if isinstance(snode, ast.Assign):
                    for tgt in snode.targets:
                        if (
                            isinstance(tgt, ast.Subscript)
                            and isinstance(tgt.value, ast.Name)
                            and isinstance(tgt.slice, ast.Constant)
                            and isinstance(tgt.slice.value, str)
                        ):
                            k_low = tgt.slice.value.lower()
                            if k_low in METRIC_KEYS:
                                num = _extract_numeric_literal(snode.value)
                                if num is not None and not _is_benign_metric_literal(num):
                                    subscript_metric_assigns.setdefault(tgt.value.id, []).append((k_low, snode.lineno))
            for var_name, entries in subscript_metric_assigns.items():
                distinct_keys = sorted({k for k, _ in entries})
                if len(distinct_keys) >= 2:
                    first_line = min(ln for _, ln in entries)
                    violations.append(
                        f"{rel_path}:{first_line}: hardcoded metric subscript assignments on '{var_name}' for {distinct_keys}"
                    )

    # Function-level & statement-order check for extra_8d / physics_30d / rev_comp slicing
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fname_low = node.name.lower()
            if fname_low in {"rev_comp", "reverse_complement"}:
                continue

            local_slices: dict[str, tuple[int | None, int | None]] = {}
            all_rc_calls: list[ast.Call] = []
            all_bounds: list[tuple[int | None, int | None]] = []

            def _visit_stmt_in_order(stmt: ast.stmt) -> None:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    return
                if isinstance(stmt, ast.Assign):
                    target_names = " ".join(_node_dotted_name(t).lower() for t in stmt.targets)
                    calls = _find_rev_comp_calls_in_scope(stmt.value)
                    is_cent = any(tok in target_names for tok in ("rc_cent", "rc_center", "cent_rc", "central_rc"))
                    is_supp = any(tok in target_names for tok in ("rc_supp", "rc_rescue", "supp_rc", "supplementary_rc"))
                    for call in calls:
                        bounds = _call_arg_slice_bounds(call, local_slices)
                        all_rc_calls.append(call)
                        all_bounds.extend(bounds)
                        if is_cent and (8, 12) not in bounds:
                            violations.append(
                                f"{rel_path}:{stmt.lineno}: central rev_comp assignment '{target_names}' missing [8:12] slice (got {bounds or 'unsliced'})"
                            )
                        if is_supp and (12, 17) not in bounds:
                            violations.append(
                                f"{rel_path}:{stmt.lineno}: supplementary rev_comp assignment '{target_names}' missing [12:17] slice (got {bounds or 'unsliced'})"
                            )
                    for tgt in stmt.targets:
                        _update_local_slices(tgt, stmt.value, local_slices)
                    return
                if isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        for call in _find_rev_comp_calls_in_scope(stmt.value):
                            all_rc_calls.append(call)
                            all_bounds.extend(_call_arg_slice_bounds(call, local_slices))
                        _update_local_slices(stmt.target, stmt.value, local_slices)
                    return
                for _, field_val in ast.iter_fields(stmt):
                    if isinstance(field_val, ast.AST):
                        for call in _find_rev_comp_calls_in_scope(field_val):
                            all_rc_calls.append(call)
                            all_bounds.extend(_call_arg_slice_bounds(call, local_slices))
                    elif isinstance(field_val, list):
                        for item in field_val:
                            if isinstance(item, ast.stmt):
                                _visit_stmt_in_order(item)
                            elif isinstance(item, ast.excepthandler):
                                for sub_s in item.body:
                                    _visit_stmt_in_order(sub_s)
                            elif isinstance(item, ast.AST):
                                for call in _find_rev_comp_calls_in_scope(item):
                                    all_rc_calls.append(call)
                                    all_bounds.extend(_call_arg_slice_bounds(call, local_slices))

            for top_stmt in node.body:
                _visit_stmt_in_order(top_stmt)

            if all_rc_calls:
                is_named_extra = any(
                    tok in fname_low for tok in ("extra_8d", "physics_30d", "pairing_8d", "biophys", "pairing")
                )
                is_cent_helper = any(tok in fname_low for tok in ("cent", "central"))
                is_supp_helper = any(tok in fname_low for tok in ("supp", "supplementary", "rescue"))
                has_near_miss = any(_is_near_miss_extra_slice(b) for b in all_bounds)

                if len(all_rc_calls) == 1 and is_cent_helper and not is_supp_helper:
                    if (8, 12) not in all_bounds:
                        violations.append(
                            f"{rel_path}:{node.lineno}: function '{node.name}' lacks [8:12] slice in rev_comp call"
                        )
                elif len(all_rc_calls) == 1 and is_supp_helper and not is_cent_helper:
                    if (12, 17) not in all_bounds:
                        violations.append(
                            f"{rel_path}:{node.lineno}: function '{node.name}' lacks [12:17] slice in rev_comp call"
                        )
                elif is_named_extra or len(all_rc_calls) >= 2:
                    if (8, 12) not in all_bounds:
                        violations.append(
                            f"{rel_path}:{node.lineno}: function '{node.name}' lacks [8:12] slice in rev_comp call"
                        )
                    if (12, 17) not in all_bounds:
                        violations.append(
                            f"{rel_path}:{node.lineno}: function '{node.name}' lacks [12:17] slice in rev_comp call"
                        )
                elif has_near_miss:
                    violations.append(
                        f"{rel_path}:{node.lineno}: function '{node.name}' uses invalid rev_comp slice bounds {all_bounds} (expected [8:12] or [12:17])"
                    )

    # Check for mislabeling p22[:, 20:22] as PhyloP in code/comments/docstrings (3-line window)
    src_lines = src.splitlines()
    for idx, line in enumerate(src_lines):
        low = line.lower()
        if "20:22" in low and "phylop" in low:
            win = "\n".join(src_lines[max(0, idx - 1) : min(len(src_lines), idx + 2)]).lower()
            if not any(q in win for q in PHYLOP_EXEMPTION_TERMS):
                violations.append(f"{rel_path}:{idx + 1}: mislabeled 20:22 as PhyloP")

    return violations


def check_t2_1_ast_anti_hardcoding(root: Path, strict: bool = False) -> CheckResult:
    """T2.1: Static AST + regex forensics across unified_cleanroom/**/*.py."""
    t0 = time.monotonic()
    check_id = "T2.1_ast_anti_hardcoding_and_anti_mock"
    uc_dir = root / "unified_cleanroom"
    if not uc_dir.exists():
        return make_missing_result(check_id, 2, ["unified_cleanroom/"], elapsed_sec=time.monotonic() - t0)

    py_files = sorted(
        p
        for p in uc_dir.rglob("*.py")
        if "__pycache__" not in p.parts
        and "tests" not in p.parts
        and not p.name.startswith("test_")
    )
    if not py_files:
        return make_missing_result(
            check_id, 2, ["unified_cleanroom/**/*.py"], elapsed_sec=time.monotonic() - t0
        )

    violations: list[str] = []
    for py_path in py_files:
        rel = py_path.relative_to(root).as_posix()
        violations.extend(scan_python_file_forensics(py_path, rel))

    elapsed = time.monotonic() - t0
    if violations:
        return CheckResult(
            check_id=check_id,
            tier=2,
            status="FAIL",
            summary=f"AST forensics detected {len(violations)} violation(s) across {len(py_files)} files",
            details=violations,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=2,
        status="PASS",
        summary=f"AST forensics clean across {len(py_files)} Python files in unified_cleanroom/",
        elapsed_sec=elapsed,
    )


def _locate_first(root: Path, candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = root / rel
        if p.exists() and p.is_file() and p.stat().st_size > 0:
            return p
    return None


def _load_manifest_list(
    root: Path,
    manifest: dict[str, Any],
    key: str,
    issues: list[str],
    ctx: str,
) -> list[str] | None:
    if key in manifest:
        val = manifest[key]
        if not isinstance(val, list):
            issues.append(f"{ctx} manifest '{key}' must be a list")
            return None
        return [str(x) for x in val]
    path_key = f"{key}_path"
    if path_key in manifest:
        p = root / str(manifest[path_key])
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as exc:
            issues.append(f"{ctx} manifest failed to read '{path_key}' ({manifest[path_key]}): {exc}")
            return None
        if not isinstance(loaded, list):
            issues.append(f"{ctx} manifest '{path_key}' content must be a JSON list")
            return None
        return [str(x) for x in loaded]
    return None


def _audit_stage1_leakage(root: Path) -> tuple[bool, list[str], list[str]]:
    missing: list[str] = []
    issues: list[str] = []

    pred_rel = "unified_cleanroom/outputs/stage1/stage1_predictions.parquet"
    if not (root / pred_rel).exists():
        missing.append(pred_rel)

    manifest_path = _locate_first(
        root,
        [
            "unified_cleanroom/outputs/stage1/stage1_split_manifest.json",
            "unified_cleanroom/data/stage1_split_manifest.json",
            "unified_cleanroom/outputs/stage1/split_manifest.json",
        ],
    )
    if manifest_path is None:
        missing.append("unified_cleanroom/outputs/stage1/stage1_split_manifest.json")

    if missing:
        return False, missing, issues

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return True, [], [f"Stage 1 split manifest invalid JSON ({manifest_path.name}): {exc}"]
    if not isinstance(manifest, dict):
        return True, [], ["Stage 1 split manifest must be a JSON object"]

    # 1. Index disjointness
    idx_sets: dict[str, set[int]] = {}
    for split_key in ("train_indices", "val_indices", "test_indices", "leftout_indices"):
        if split_key in manifest and isinstance(manifest[split_key], list):
            try:
                idx_sets[split_key] = {int(x) for x in manifest[split_key]}
            except (TypeError, ValueError) as exc:
                issues.append(f"Stage 1 split manifest invalid '{split_key}': {exc}")
        elif f"{split_key}_path" in manifest:
            idx_file = root / str(manifest[f"{split_key}_path"])
            try:
                arr = np.load(idx_file)
                idx_sets[split_key] = {int(x) for x in arr.tolist()}
            except (FileNotFoundError, OSError, ValueError) as exc:
                issues.append(f"Stage 1 split index file error ({manifest[f'{split_key}_path']}): {exc}")

    if "train_indices" not in idx_sets or "val_indices" not in idx_sets:
        issues.append("Stage 1 split manifest must define train_indices and val_indices (inline or *_path)")
    else:
        keys = list(idx_sets.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                overlap = idx_sets[keys[i]] & idx_sets[keys[j]]
                if overlap:
                    issues.append(f"Stage 1 index overlap between {keys[i]} and {keys[j]}: {len(overlap)} rows")

    # 2. Load parquet safely
    try:
        df = pd.read_parquet(root / pred_rel)
    except (OSError, ValueError) as exc:
        issues.append(f"Stage 1 predictions parquet unreadable: {exc}")
        return True, [], issues

    for req_col in ("dataset", "miRNA", "target", "is_target_disjoint_from_train"):
        if req_col not in df.columns:
            issues.append(f"Stage 1 predictions parquet missing '{req_col}'")
            return True, [], issues

    train_mirnas_raw = _load_manifest_list(root, manifest, "train_mirnas", issues, "Stage 1")
    if train_mirnas_raw is None:
        if not any("train_mirnas" in s for s in issues):
            issues.append("Stage 1 split manifest missing 'train_mirnas' (or 'train_mirnas_path')")
    else:
        train_mir_set = {canonicalize_mirna_id(m) for m in train_mirnas_raw if canonicalize_mirna_id(m)}
        man_mask = df["dataset"].astype(str).str.contains("Manakov", case=False, na=False)
        man_df = df[man_mask]
        if len(man_df) == 0:
            issues.append("Stage 1 predictions parquet has 0 Manakov rows")
        else:
            man_mir_set = {canonicalize_mirna_id(m) for m in man_df["miRNA"].tolist() if canonicalize_mirna_id(m)}
            mir_overlap = train_mir_set & man_mir_set
            if mir_overlap:
                issues.append(f"Stage 1 Manakov miRNA leakage vs train: {len(mir_overlap)} overlapping miRNAs")

    # Required internal val_disjoint gene_cluster_ID & seed overlap check
    for (k_tr, k_va), label in (
        (("train_gene_clusters", "val_disjoint_gene_clusters"), "gene_cluster_ID"),
        (("train_seeds", "val_disjoint_seeds"), "seed"),
    ):
        tr_vals = _load_manifest_list(root, manifest, k_tr, issues, "Stage 1")
        va_vals = _load_manifest_list(root, manifest, k_va, issues, "Stage 1")
        if tr_vals is None or va_vals is None:
            issues.append(f"Stage 1 split manifest missing required '{k_tr}' / '{k_va}' keys")
        else:
            if label == "seed":
                s_tr = {normalize_rna(x) for x in tr_vals if normalize_rna(x)}
                s_va = {normalize_rna(x) for x in va_vals if normalize_rna(x)}
            else:
                s_tr = {str(x).strip() for x in tr_vals if str(x).strip()}
                s_va = {str(x).strip() for x in va_vals if str(x).strip()}
            if not s_va:
                issues.append(f"Stage 1 split manifest '{k_va}' is empty")
            ov = s_tr & s_va
            if ov:
                issues.append(f"Stage 1 internal val_disjoint {label} overlap with train: {len(ov)}")

    # Row-by-row is_target_disjoint_from_train verification
    train_targets_raw = _load_manifest_list(root, manifest, "train_targets", issues, "Stage 1")
    if train_targets_raw is None:
        if not any("train_targets" in s for s in issues):
            issues.append("Stage 1 split manifest missing 'train_targets' (or 'train_targets_path')")
    else:
        train_tgt_set = {normalize_rna(t) for t in train_targets_raw}
        expected_disjoint = ~df["target"].map(normalize_rna).isin(train_tgt_set)
        reported_disjoint = df["is_target_disjoint_from_train"].astype(bool)
        mismatches = int((expected_disjoint != reported_disjoint).sum())
        if mismatches > 0:
            issues.append(
                f"Stage 1 'is_target_disjoint_from_train' mismatch on {mismatches} rows vs normalized train_targets"
            )

    return True, [], issues


def _audit_stage2_leakage(root: Path) -> tuple[bool, list[str], list[str]]:
    missing: list[str] = []
    issues: list[str] = []

    pred_rel = "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
    utr_rel = "unified_cleanroom/outputs/stage2/stage2_utr_disjoint.json"
    if not (root / pred_rel).exists():
        missing.append(pred_rel)
    if not (root / utr_rel).exists():
        missing.append(utr_rel)

    manifest_path = _locate_first(
        root,
        [
            "unified_cleanroom/outputs/stage2/stage2_split_manifest.json",
            "unified_cleanroom/data/stage2_split_manifest.json",
            "unified_cleanroom/outputs/stage2/split_manifest.json",
        ],
    )
    if manifest_path is None:
        missing.append("unified_cleanroom/outputs/stage2/stage2_split_manifest.json")

    if missing:
        return False, missing, issues

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return True, [], [f"Stage 2 split manifest invalid JSON ({manifest_path.name}): {exc}"]
    if not isinstance(manifest, dict):
        return True, [], ["Stage 2 split manifest must be a JSON object"]

    required_keys = (
        "agarwal_train_mirnas",
        "agarwal_val_mirnas",
        "agarwal_train_refseqs",
        "agarwal_val_refseqs",
        "agarwal_train_utrs",
        "agarwal_val_utrs",
    )
    loaded_lists: dict[str, list[str]] = {}
    for k in required_keys:
        vals = _load_manifest_list(root, manifest, k, issues, "Stage 2")
        if vals is None:
            if not any(k in s for s in issues):
                issues.append(f"Stage 2 split manifest missing '{k}' (or '{k}_path')")
        else:
            loaded_lists[k] = vals

    if issues:
        return True, [], issues

    tr_mir = {canonicalize_mirna_id(x) for x in loaded_lists["agarwal_train_mirnas"] if canonicalize_mirna_id(x)}
    va_mir = {canonicalize_mirna_id(x) for x in loaded_lists["agarwal_val_mirnas"] if canonicalize_mirna_id(x)}
    tr_ref = {normalize_refseq(x) for x in loaded_lists["agarwal_train_refseqs"] if normalize_refseq(x)}
    va_ref = {normalize_refseq(x) for x in loaded_lists["agarwal_val_refseqs"] if normalize_refseq(x)}
    tr_utr = {normalize_rna(x) for x in loaded_lists["agarwal_train_utrs"] if normalize_rna(x)}
    va_utr = {normalize_rna(x) for x in loaded_lists["agarwal_val_utrs"] if normalize_rna(x)}

    if tr_mir & va_mir:
        issues.append(f"Stage 2 Agarwal internal train/val miRNA leakage: {len(tr_mir & va_mir)} overlapping")
    if tr_ref & va_ref:
        issues.append(f"Stage 2 Agarwal internal train/val RefSeq leakage: {len(tr_ref & va_ref)} overlapping")
    if tr_utr & va_utr:
        issues.append(f"Stage 2 Agarwal internal train/val 3'UTR leakage: {len(tr_utr & va_utr)} overlapping")

    try:
        df = pd.read_parquet(root / pred_rel)
    except (OSError, ValueError) as exc:
        issues.append(f"Stage 2 predictions parquet unreadable: {exc}")
        return True, [], issues

    for col in ("miRNA", "RefSeq_ID", "UTR_sequence"):
        if col not in df.columns:
            issues.append(f"Stage 2 predictions parquet missing '{col}'")
            return True, [], issues

    test_mir = {canonicalize_mirna_id(x) for x in df["miRNA"].tolist() if canonicalize_mirna_id(x)}
    if tr_mir & test_mir:
        issues.append(f"Stage 2 Agarwal train vs McGeary test miRNA leakage: {len(tr_mir & test_mir)}")
    if va_mir & test_mir:
        issues.append(f"Stage 2 Agarwal val vs McGeary test miRNA leakage: {len(va_mir & test_mir)}")

    # 7mer-m8 seed check (only [1:8] on raw nucleotide sequences, plus optional explicit seed lists)
    tr_seeds = {s for s in (extract_7mer_m8_seed(x) for x in loaded_lists["agarwal_train_mirnas"]) if s}
    va_seeds = {s for s in (extract_7mer_m8_seed(x) for x in loaded_lists["agarwal_val_mirnas"]) if s}
    test_seeds = {s for s in (extract_7mer_m8_seed(x) for x in df["miRNA"].tolist()) if s}

    extra_tr_seeds = _load_manifest_list(root, manifest, "agarwal_train_seeds", issues, "Stage 2")
    if extra_tr_seeds:
        tr_seeds |= {normalize_rna(x) for x in extra_tr_seeds if normalize_rna(x)}
    extra_va_seeds = _load_manifest_list(root, manifest, "agarwal_val_seeds", issues, "Stage 2")
    if extra_va_seeds:
        va_seeds |= {normalize_rna(x) for x in extra_va_seeds if normalize_rna(x)}
    for seed_col in ("seed", "mirna_seed"):
        if seed_col in df.columns:
            test_seeds |= {normalize_rna(x) for x in df[seed_col].dropna().tolist() if normalize_rna(x)}

    if tr_seeds & va_seeds:
        issues.append(f"Stage 2 Agarwal internal train/val 7mer-m8 seed leakage: {len(tr_seeds & va_seeds)}")
    if tr_seeds & test_seeds:
        issues.append(f"Stage 2 Agarwal train vs McGeary test 7mer-m8 seed leakage: {len(tr_seeds & test_seeds)}")
    if va_seeds & test_seeds:
        issues.append(f"Stage 2 Agarwal val vs McGeary test 7mer-m8 seed leakage: {len(va_seeds & test_seeds)}")

    # Strictly UTR/RefSeq-disjoint subset check
    disjoint_col = None
    for cand in ("is_utr_disjoint", "is_refseq_and_utr_disjoint", "utr_disjoint"):
        if cand in df.columns:
            disjoint_col = cand
            break
    if disjoint_col is None:
        issues.append("Stage 2 predictions parquet missing 'is_utr_disjoint' (or 'is_refseq_and_utr_disjoint') column")
    else:
        sub = df[df[disjoint_col].astype(bool)]
        if len(sub) == 0:
            issues.append("Stage 2 UTR-disjoint subset has 0 rows")
        else:
            sub_ref = {normalize_refseq(x) for x in sub["RefSeq_ID"].tolist() if normalize_refseq(x)}
            sub_utr = {normalize_rna(x) for x in sub["UTR_sequence"].tolist() if normalize_rna(x)}
            all_agarwal_ref = tr_ref | va_ref
            all_agarwal_utr = tr_utr | va_utr
            if sub_ref & all_agarwal_ref:
                issues.append(
                    f"Stage 2 UTR-disjoint subset leaks {len(sub_ref & all_agarwal_ref)} RefSeq IDs from Agarwal"
                )
            if sub_utr & all_agarwal_utr:
                issues.append(
                    f"Stage 2 UTR-disjoint subset leaks {len(sub_utr & all_agarwal_utr)} 3'UTR sequences from Agarwal"
                )

    # Verify stage2_utr_disjoint.json overlap counts
    try:
        utr_json = json.loads((root / utr_rel).read_text(encoding="utf-8"))
        if not isinstance(utr_json, dict):
            issues.append("stage2_utr_disjoint.json must be a JSON object")
        else:
            for ov_key in ("refseq_overlap", "utr_overlap"):
                if ov_key not in utr_json or utr_json[ov_key] is None:
                    issues.append(f"stage2_utr_disjoint.json missing '{ov_key}'")
                else:
                    try:
                        ov_val = int(utr_json[ov_key])
                    except (TypeError, ValueError):
                        issues.append(f"stage2_utr_disjoint.json invalid '{ov_key}': {utr_json[ov_key]}")
                        continue
                    if ov_val != 0:
                        issues.append(f"stage2_utr_disjoint.json reports non-zero {ov_key}={ov_val}")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        issues.append(f"stage2_utr_disjoint.json unreadable/invalid JSON: {exc}")

    return True, [], issues


def check_t2_2_split_leakage_audit(root: Path, strict: bool = False) -> CheckResult:
    """T2.2: Programmatic Stage 1 & Stage 2 train/val/test split-leakage verification."""
    t0 = time.monotonic()
    check_id = "T2.2_split_leakage_audit"

    s1_ok, s1_missing, s1_issues = _audit_stage1_leakage(root)
    s2_ok, s2_missing, s2_issues = _audit_stage2_leakage(root)
    missing = s1_missing + s2_missing
    if missing:
        return make_missing_result(
            check_id,
            2,
            missing,
            elapsed_sec=time.monotonic() - t0,
            extra_details=s1_issues + s2_issues,
        )

    issues = s1_issues + s2_issues
    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=2,
            status="FAIL",
            summary=f"Split leakage audit failed ({len(issues)} issue(s))",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=2,
        status="PASS",
        summary="Stage 1 and Stage 2 split-leakage audits passed (0 miRNA, seed, RefSeq, and 3'UTR overlap)",
        elapsed_sec=elapsed,
    )


def _check_finite_and_bounds_stage1(df: pd.DataFrame, prob_cols: list[str]) -> list[str]:
    issues: list[str] = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            arr = df[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(arr)):
                issues.append(f"Stage 1: NaN or Inf values found in numeric column '{col}'")
    for col in prob_cols:
        arr = df[col].to_numpy(dtype=float)
        if np.any((arr < 0.0) | (arr > 1.0)):
            issues.append(
                f"Stage 1: probability column '{col}' out of [0, 1] bounds (min={arr.min():.6g}, max={arr.max():.6g})"
            )
    return issues


def _get_ts_aligned_series(df: pd.DataFrame) -> pd.Series | None:
    if "is_ts_aligned" in df.columns:
        return df["is_ts_aligned"].astype(bool)
    if "TargetScan_Aligned" in df.columns:
        return df["TargetScan_Aligned"].astype(bool)
    return None


def _check_finite_stage2(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    ts_mask = _get_ts_aligned_series(df)
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        arr = df[col].to_numpy(dtype=float)
        if np.any(np.isinf(arr)):
            issues.append(f"Stage 2: Inf values found in numeric column '{col}'")
        if "targetscan" in col.lower():
            if ts_mask is None:
                issues.append(
                    f"Stage 2: TargetScan column '{col}' present without 'is_ts_aligned' mask column"
                )
            else:
                aligned_arr = arr[ts_mask.to_numpy(dtype=bool)]
                if len(aligned_arr) == 0 or not np.all(np.isfinite(aligned_arr)):
                    issues.append(
                        f"Stage 2: NaN or Inf values found in TargetScan column '{col}' on is_ts_aligned==True rows"
                    )
        else:
            if not np.all(np.isfinite(arr)):
                issues.append(f"Stage 2: NaN or Inf values found in numeric column '{col}'")
    return issues


def _check_stage1_required_models(cohorts: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    # Collect all model names across primary cohorts
    all_models: set[str] = set()
    for cmap in cohorts.values():
        if isinstance(cmap, dict):
            all_models.update(str(k) for k in cmap.keys())
    lower_models = {m.lower() for m in all_models}

    missing_core = [m for m in STAGE1_REQUIRED_MODELS if m.lower() not in lower_models]
    if missing_core:
        issues.append(
            f"stage1_metrics.json missing required primary/ablation models: {', '.join(missing_core)}"
        )

    missing_baselines: list[str] = []
    for tok_group in STAGE1_REQUIRED_BASELINE_TOKENS:
        if not any(any(tok in m for tok in tok_group) for m in lower_models):
            missing_baselines.append(tok_group[0])
    if missing_baselines:
        issues.append(
            f"stage1_metrics.json missing required literature/domain baselines: {', '.join(missing_baselines)}"
        )
    return issues


def _safe_metric_compare(
    issues: list[str],
    ctx: str,
    model_name: str,
    m_key: str,
    rec_val: float,
    rep_raw: Any,
    tol: float,
) -> None:
    if rep_raw is None and m_key in ("binary_repression_auroc", "binary_repression_ap") and not math.isfinite(rec_val):
        return
    if isinstance(rep_raw, bool):
        issues.append(f"{ctx}/{model_name}.{m_key}: boolean reported value {rep_raw!r} is not numeric")
        return
    try:
        rep_val = float(rep_raw)
    except (TypeError, ValueError):
        issues.append(f"{ctx}/{model_name}.{m_key}: non-numeric reported value {rep_raw!r}")
        return
    if not (math.isfinite(rec_val) and math.isfinite(rep_val)):
        issues.append(
            f"{ctx}/{model_name}.{m_key}: non-finite metric (recomputed={rec_val}, reported={rep_raw!r})"
        )
        return
    diff = abs(rec_val - rep_val)
    if diff >= tol:
        issues.append(
            f"{ctx}/{model_name}.{m_key}: recomputed={rec_val:.8f} != reported={rep_val} (diff={diff:.2e})"
        )


def _recompute_stage1(root: Path, tol: float = 1e-5) -> tuple[list[str], list[str], int]:
    issues: list[str] = []
    pred_rel = "unified_cleanroom/outputs/stage1/stage1_predictions.parquet"
    met_rel = "unified_cleanroom/outputs/stage1/stage1_metrics.json"
    ok, m_list = require_paths(root, [pred_rel, met_rel])
    if not ok:
        return m_list, issues, 0

    try:
        df = pd.read_parquet(root / pred_rel)
        metrics = json.loads((root / met_rel).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return [], [f"Stage 1 failed to read predictions/metrics: {exc}"], 0

    if "label" not in df.columns or "dataset" not in df.columns:
        return [], ["Stage 1 parquet missing 'label' or 'dataset'"], 0

    prob_cols = [c for c in df.columns if c.startswith("prob_") or c.startswith("raw_prob_")]
    issues.extend(_check_finite_and_bounds_stage1(df, prob_cols))
    if issues:
        return [], issues, 0

    cohorts = metrics.get("cohorts", metrics) if isinstance(metrics, dict) else None
    if not isinstance(cohorts, dict) or not cohorts:
        return [], ["Stage 1 metrics JSON has no cohorts mapping"], 0

    matched_cohorts: dict[str, dict[str, Any]] = {}
    verified_pairs = 0
    for cohort_name, model_map in cohorts.items():
        if not isinstance(model_map, dict):
            continue
        ds_series = df["dataset"].astype(str)
        exact_mask = ds_series == cohort_name
        if exact_mask.any():
            sub = df[exact_mask]
        else:
            base = re.sub(r"_full$", "", cohort_name)
            sub_mask = ds_series == base
            if sub_mask.any():
                sub = df[sub_mask]
            elif cohort_name.endswith("_target_disjoint") and "is_target_disjoint_from_train" in df.columns:
                base2 = cohort_name[: -len("_target_disjoint")]
                sub = df[(ds_series == base2) & df["is_target_disjoint_from_train"].astype(bool)]
            else:
                issues.append(f"Stage 1 cohort '{cohort_name}' matched 0 rows in stage1_predictions.parquet")
                continue

        if len(sub) == 0:
            issues.append(f"Stage 1 cohort '{cohort_name}' matched 0 rows in stage1_predictions.parquet")
            continue

        matched_models_here: dict[str, Any] = {}
        y = sub["label"].to_numpy(dtype=int)
        single_class = len(np.unique(y)) < 2
        for model_name, reported in model_map.items():
            if not isinstance(reported, dict):
                continue
            p_col = f"prob_{model_name}" if f"prob_{model_name}" in sub.columns else model_name
            if p_col not in sub.columns:
                issues.append(
                    f"Stage 1 {cohort_name}/{model_name}: missing column 'prob_{model_name}' or '{model_name}' in stage1_predictions.parquet"
                )
                continue
            p = sub[p_col].to_numpy(dtype=float)
            if single_class:
                auroc_val = float("nan")
                aps_val = float("nan")
            else:
                try:
                    aps_val = float(average_precision_score(y, p))
                except ValueError:
                    aps_val = float("nan")
                try:
                    auroc_val = float(roc_auc_score(y, p))
                except ValueError:
                    auroc_val = float("nan")
            checks: dict[str, float] = {
                "aps": aps_val,
                "auroc": auroc_val,
                "brier": float(brier_score_loss(y, p)),
                "ece": float(compute_ece(y, p, n_bins=10)),
            }
            if "auprc" in reported:
                checks["auprc"] = checks["aps"]
            if "mcc" in reported:
                checks["mcc"] = float(matthews_corrcoef(y, (p >= 0.5).astype(int)))
            raw_col = f"raw_prob_{model_name}"
            if raw_col in sub.columns:
                rp = sub[raw_col].to_numpy(dtype=float)
                checks["raw_brier"] = float(brier_score_loss(y, rp))
                checks["raw_ece"] = float(compute_ece(y, rp, n_bins=10))

            verified_metrics_here = 0
            for m_key, rec_val in checks.items():
                if m_key in reported:
                    _safe_metric_compare(
                        issues,
                        f"Stage 1 {cohort_name}",
                        model_name,
                        m_key,
                        rec_val,
                        reported[m_key],
                        tol,
                    )
                    if isinstance(reported[m_key], (int, float)) and not isinstance(reported[m_key], bool):
                        verified_metrics_here += 1

            if verified_metrics_here == 0:
                issues.append(
                    f"Stage 1 {cohort_name}/{model_name}: reported metric dict has 0 verified numeric metrics"
                )
            else:
                matched_models_here[model_name] = reported
                verified_pairs += 1

        if matched_models_here:
            matched_cohorts[cohort_name] = matched_models_here

    issues.extend(_check_stage1_required_models(matched_cohorts))

    if verified_pairs == 0:
        issues.append("Stage 1 recomputation matched 0 (cohort, model) entries between parquet and metrics JSON")
    return [], issues, verified_pairs


def _compute_stage2_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    try:
        r_val = float(pearsonr(y_true, y_pred)[0])
    except Exception:
        r_val = float("nan")
    try:
        rho_val = float(spearmanr(y_true, y_pred)[0])
    except Exception:
        rho_val = float("nan")
    r2_val = float(r2_score(y_true, y_pred))
    rmse_val = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    mae_val = float(mean_absolute_error(y_true, y_pred))
    y_bin = (y_true < -0.05).astype(int)
    score_bin = -y_pred
    res = {
        "pearson_r": r_val,
        "spearman_rho": rho_val,
        "spearman_r": rho_val,
        "r2": r2_val,
        "rmse": rmse_val,
        "mae": mae_val,
        "n_samples": float(len(y_true)),
    }
    if len(np.unique(y_bin)) == 2:
        res["binary_repression_auroc"] = float(roc_auc_score(y_bin, score_bin))
        res["binary_repression_ap"] = float(average_precision_score(y_bin, score_bin))
    else:
        res["binary_repression_auroc"] = float("nan")
        res["binary_repression_ap"] = float("nan")
    return res


def _load_per_mirna_csv(csv_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    df_pm = pd.read_csv(csv_path)
    mir_col = next((c for c in ("miRNA", "mirna") if c in df_pm.columns), None)
    if mir_col is None:
        raise ValueError("stage2_per_mirna.csv missing 'miRNA' column")
    metric_cols = [
        c
        for c in (
            "pearson_r",
            "spearman_rho",
            "spearman_r",
            "r2",
            "rmse",
            "mae",
            "binary_repression_auroc",
            "binary_repression_ap",
            "n_samples",
        )
        if c in df_pm.columns
    ]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if "model" in df_pm.columns:
        for _, row in df_pm.iterrows():
            mir = str(row[mir_col])
            mod = str(row["model"])
            mdict = {mc: (None if pd.isna(row[mc]) else row[mc]) for mc in metric_cols}
            out.setdefault(mir, {})[mod] = mdict
    else:
        raise ValueError("stage2_per_mirna.csv must include 'model' column alongside 'miRNA'")
    return out


def _recompute_stage2(root: Path, tol: float = 1e-5) -> tuple[list[str], list[str], int]:
    issues: list[str] = []
    pred_rel = "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
    met_rel = "unified_cleanroom/outputs/stage2/stage2_metrics.json"
    utr_rel = "unified_cleanroom/outputs/stage2/stage2_utr_disjoint.json"
    ok, m_list = require_paths(root, [pred_rel, met_rel, utr_rel])
    if not ok:
        return m_list, issues, 0

    try:
        df = pd.read_parquet(root / pred_rel)
        metrics = json.loads((root / met_rel).read_text(encoding="utf-8"))
        utr_metrics = json.loads((root / utr_rel).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return [], [f"Stage 2 failed to read predictions/metrics: {exc}"], 0

    if "log2fc" not in df.columns:
        return [], ["Stage 2 predictions parquet missing 'log2fc'"], 0

    # Require cohort mask columns instead of silently skipping
    ts_mask = _get_ts_aligned_series(df)
    if ts_mask is None:
        issues.append("Stage 2 predictions parquet missing required 'is_ts_aligned' mask column")
    for req_mask in ("is_canonical", "is_non_canonical"):
        if req_mask not in df.columns:
            issues.append(f"Stage 2 predictions parquet missing required '{req_mask}' mask column")
    if not any(c in df.columns for c in ("is_utr_disjoint", "is_refseq_and_utr_disjoint", "utr_disjoint")):
        issues.append("Stage 2 predictions parquet missing required 'is_utr_disjoint' mask column")

    issues.extend(_check_finite_stage2(df))
    if issues:
        return [], issues, 0

    verified = 0

    def _verify_model_dict(sub_df: pd.DataFrame, model_map: dict[str, Any], ctx: str) -> int:
        nonlocal verified
        matched_here = 0
        s2_metric_keys = (
            "pearson_r",
            "spearman_rho",
            "spearman_r",
            "r2",
            "rmse",
            "mae",
            "binary_repression_auroc",
            "binary_repression_ap",
        )
        for model_name, reported in model_map.items():
            if not isinstance(reported, dict):
                continue
            has_numeric_claim = any(k in reported for k in s2_metric_keys)
            if (
                ctx == "full"
                and "targetscan" in model_name.lower()
                and reported.get("excluded") is True
                and not has_numeric_claim
            ):
                continue
            col = model_name if model_name in sub_df.columns else f"pred_{model_name}"
            if col not in sub_df.columns:
                issues.append(
                    f"Stage 2 {ctx}/{model_name}: missing column '{model_name}' or 'pred_{model_name}' in stage2_predictions.parquet"
                )
                continue

            eval_df = sub_df
            if "targetscan" in col.lower() and eval_df[col].isna().any():
                if ctx == "full":
                    issues.append(
                        f"Stage 2 full/{model_name}: TargetScan column contains NaNs on unaligned rows and cannot be evaluated on full cohort"
                    )
                    continue
                sub_ts_mask = _get_ts_aligned_series(eval_df)
                if sub_ts_mask is not None:
                    eval_df = eval_df[sub_ts_mask]
                if len(eval_df) < 2 or eval_df[col].isna().any():
                    issues.append(
                        f"Stage 2 {ctx}/{model_name}: insufficient or NaN TargetScan aligned rows (n={len(eval_df)})"
                    )
                    continue

            y = eval_df["log2fc"].to_numpy(dtype=float)
            pred = eval_df[col].to_numpy(dtype=float)
            rec = _compute_stage2_metrics(y, pred)
            verified_metrics_here = 0
            for k, rec_val in rec.items():
                if k in reported:
                    _safe_metric_compare(issues, f"Stage 2 {ctx}", model_name, k, rec_val, reported[k], tol)
                    if k in s2_metric_keys and isinstance(reported[k], (int, float)) and not isinstance(reported[k], bool):
                        verified_metrics_here += 1
            if verified_metrics_here == 0:
                issues.append(
                    f"Stage 2 {ctx}/{model_name}: reported metric dict has 0 verified numeric metrics"
                )
            else:
                verified += 1
                matched_here += 1
        return matched_here

    cohort_masks: dict[str, pd.Series] = {"full": pd.Series(True, index=df.index)}
    cohort_masks["ts_aligned"] = ts_mask  # type: ignore[assignment]
    cohort_masks["canonical"] = df["is_canonical"].astype(bool)
    cohort_masks["non_canonical"] = df["is_non_canonical"].astype(bool)
    disj_col = next(c for c in ("is_utr_disjoint", "is_refseq_and_utr_disjoint", "utr_disjoint") if c in df.columns)
    cohort_masks["utr_disjoint"] = df[disj_col].astype(bool)
    if "is_refseq_and_utr_disjoint" in df.columns:
        cohort_masks["refseq_and_utr_disjoint"] = df["is_refseq_and_utr_disjoint"].astype(bool)

    cohorts_dict = metrics.get("cohorts", metrics) if isinstance(metrics, dict) else None
    if not isinstance(cohorts_dict, dict):
        issues.append("Stage 2 metrics JSON missing cohorts mapping")
    else:
        for req_cohort in ("full", "ts_aligned", "canonical", "non_canonical", "utr_disjoint"):
            if req_cohort not in cohorts_dict or not isinstance(cohorts_dict[req_cohort], dict):
                issues.append(f"Stage 2 metrics JSON missing required cohort '{req_cohort}'")
        for cname, cmap in cohorts_dict.items():
            if not isinstance(cmap, dict):
                continue
            if cname not in cohort_masks:
                issues.append(
                    f"Stage 2 cohort '{cname}' is unrecognized / matched 0 rows in stage2_predictions.parquet"
                )
                continue
            sub = df[cohort_masks[cname]]
            if len(sub) == 0:
                issues.append(f"Stage 2 cohort '{cname}' has 0 rows in predictions parquet")
            else:
                cnt = _verify_model_dict(sub, cmap, cname)
                if cname in ("full", "ts_aligned", "canonical", "non_canonical", "utr_disjoint") and cnt == 0:
                    issues.append(f"Stage 2 cohort '{cname}' matched 0 models against predictions parquet")

    # Check stage2_utr_disjoint.json
    sub_utr = df[cohort_masks["utr_disjoint"]]
    utr_models = utr_metrics.get("models", utr_metrics) if isinstance(utr_metrics, dict) else None
    if isinstance(utr_models, dict) and len(sub_utr) > 0:
        _verify_model_dict(sub_utr, utr_models, "utr_disjoint_json")

    # Check per-miRNA file (JSON or CSV)
    pm_json = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.json"
    pm_csv = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.csv"
    pm_data: dict[str, dict[str, dict[str, Any]]] | None = None
    if pm_json.exists() and pm_json.stat().st_size > 0:
        try:
            loaded = json.loads(pm_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                pm_data = loaded
            else:
                issues.append("stage2_per_mirna.json must be a JSON object")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            issues.append(f"stage2_per_mirna.json invalid: {exc}")
    elif pm_csv.exists() and pm_csv.stat().st_size > 0:
        try:
            pm_data = _load_per_mirna_csv(pm_csv)
        except Exception as exc:
            issues.append(f"stage2_per_mirna.csv invalid: {exc}")

    if pm_data is not None and "miRNA" in df.columns:
        pm_matched_mirnas = 0
        for mir_key, cmap in pm_data.items():
            if not isinstance(cmap, dict):
                continue
            sub_m = df[df["miRNA"].astype(str) == str(mir_key)]
            if len(sub_m) < 2:
                issues.append(
                    f"Stage 2 stage2_per_mirna entry '{mir_key}' matched {len(sub_m)} row(s) (< 2) in stage2_predictions.parquet"
                )
                continue
            cnt = _verify_model_dict(sub_m, cmap, f"per_mirna[{mir_key}]")
            if cnt > 0:
                pm_matched_mirnas += 1
            else:
                issues.append(
                    f"Stage 2 stage2_per_mirna entry '{mir_key}' matched 0 valid models against stage2_predictions.parquet"
                )
        if len(pm_data) == 0 or pm_matched_mirnas == 0:
            issues.append("Stage 2 stage2_per_mirna matched 0 miRNAs in stage2_predictions.parquet")

    if verified == 0:
        issues.append("Stage 2 recomputation matched 0 (cohort, model) entries between parquet and JSON")
    return [], issues, verified


def check_t2_3_independent_metric_recomputation(root: Path, strict: bool = False) -> CheckResult:
    """T2.3: Recompute Stage 1 & Stage 2 metrics directly from prediction parquets (<1e-5)."""
    t0 = time.monotonic()
    check_id = "T2.3_independent_metric_recomputation"

    m1, i1, v1 = _recompute_stage1(root, tol=1e-5)
    m2, i2, v2 = _recompute_stage2(root, tol=1e-5)
    missing = m1 + m2
    if missing:
        return make_missing_result(
            check_id,
            2,
            missing,
            elapsed_sec=time.monotonic() - t0,
            extra_details=i1 + i2,
        )

    issues = i1 + i2
    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=2,
            status="FAIL",
            summary=f"Independent metric recomputation failed ({len(issues)} mismatch(es))",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=2,
        status="PASS",
        summary=f"Independent metric recomputation matched (<1e-5) across {v1} Stage-1 & {v2} Stage-2 entries",
        elapsed_sec=elapsed,
    )


def run_tier2(root: Path, strict: bool = False) -> list[CheckResult]:
    return [
        check_t2_1_ast_anti_hardcoding(root, strict=strict),
        check_t2_2_split_leakage_audit(root, strict=strict),
        check_t2_3_independent_metric_recomputation(root, strict=strict),
    ]
