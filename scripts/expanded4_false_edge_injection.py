#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Set limits before importing numerical libraries; override high inherited defaults.
_dagma_threads_early = 4
if '--dagma-threads' in sys.argv:
    _dagma_threads_early = int(sys.argv[sys.argv.index('--dagma-threads') + 1])
else:
    for _arg in sys.argv:
        if _arg.startswith('--dagma-threads='):
            _dagma_threads_early = int(_arg.split('=', 1)[1])
if _dagma_threads_early < 1:
    raise ValueError('--dagma-threads must be positive')
# Restrict this numerical environment change to DAGMA-only calls.
_is_dagma_child = ('--method' in sys.argv and
    sys.argv[sys.argv.index('--method') + 1] == 'dagma') or 'dagma-preflight' in sys.argv
if _is_dagma_child:
    for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[_key] = str(_dagma_threads_early)

import numpy as np
import pandas as pd


PROTOCOL = "BRCA_EXPANDED4_FALSE_EDGE_INJECTION_V1_4_1_STEP75_DATASET_COMPAT"

METHODS = ["dagma", "grnformer", "regdiffusion", "giraffe"]
RATIOS = [5.0, 10.0, 20.0]
SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
SUBTYPES = [0, 1, 2, 3, 4]

METHOD_OFFSETS = {
    "dagma": 110003,
    "grnformer": 220009,
    "regdiffusion": 330017,
    "giraffe": 440023,
}

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

DEFAULT_EXPRESSION = (
    DEFAULT_ROOT
    / "network_inputs"
    / "BRCA"
    / "tree_grn"
    / "BRCA_expression_102_sample_by_gene.csv"
)

DEFAULT_LABELS = (
    DEFAULT_ROOT
    / "network_inputs"
    / "BRCA"
    / "tree_grn"
    / "BRCA_sample_labels.csv"
)

DEFAULT_FEI_ROOT = (
    DEFAULT_ROOT
    / "runs"
    / "BRCA_results"
    / "validation"
    / "false_edge_injection"
)

DEFAULT_EXPANDED10_REGISTRY = (
    DEFAULT_ROOT
    / "runs"
    / "BRCA_results_expanded_v1"
    / "28_expanded10_native_registry_v1_0"
    / "unified_native_edges_expanded10_v1_0.parquet"
)

DEFAULT_GRNFORMER_STEP90 = (
    DEFAULT_ROOT
    / "runs"
    / "BRCA_results_expanded_v1"
    / "11_grnformer_capacity_smoke_v1_1"
)

DEFAULT_REGDIFFUSION_FULLFIT = (
    DEFAULT_ROOT
    / "runs"
    / "BRCA_results_expanded_v1"
    / "19_regdiffusion_formal_fullfit_v1_0"
)

DEFAULT_GIRAFFE_PRIOR = (
    DEFAULT_ROOT
    / "runs"
    / "BRCA_results_expanded_v1"
    / "24b_giraffe_prior_firewall_gate_v1_3"
)

DEFAULT_GIRAFFE_FORMAL = (
    DEFAULT_ROOT
    / "runs"
    / "BRCA_results_expanded_v1"
    / "26_giraffe_formal_fullfit_v1_0"
)

DEFAULT_GRNFORMER_REPO = Path("/data/WJR/gesubnet_agent/external/GRNFormer")
DEFAULT_REGDIFFUSION_REPO = Path("/data/WJR/gesubnet_agent/external/RegDiffusion")
DEFAULT_GIRAFFE_REPO = Path("/data/WJR/gesubnet_agent/external/giraffe")

PLAN_LABEL_FILE = "injection_edges_expanded4.parquet"
PLAN_MERGED_FILE = "injection_edges_expanded10.parquet"

OUTPUT_FILES = {
    "audited": "audited_edges.parquet",
    "preview": "audited_edges_preview.csv",
    "summary": "summary.md",
    "validation": "validation_report.json",
    "manifest": "run_manifest.json",
}


# Generic utilities

def fmt_ratio(ratio: float) -> str:
    if float(ratio).is_integer():
        return str(int(ratio))
    return str(ratio).replace(".", "p")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def nested(v: Any) -> bool:
        return isinstance(v, (list, tuple, set, dict, np.ndarray))

    for col in out.select_dtypes(include=["object"]).columns:
        s = out[col]
        nonnull = s[s.notna()]
        if nonnull.empty:
            continue

        if nonnull.map(nested).any():
            def convert(v: Any) -> Any:
                if nested(v):
                    if isinstance(v, np.ndarray):
                        v = v.tolist()
                    elif isinstance(v, set):
                        v = sorted(v, key=str)
                    elif isinstance(v, tuple):
                        v = list(v)
                    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
                try:
                    if pd.isna(v):
                        return pd.NA
                except Exception:
                    pass
                return str(v)

            out[col] = s.map(convert).astype("string")

    return out


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "sample_id" in df.columns:
        idx = df["sample_id"].astype(str)
        x = df.drop(columns=["sample_id"]).apply(pd.to_numeric, errors="raise")
        x.index = idx
    else:
        first = df.columns[0]
        # Historical frozen BRCA input normally has sample_id in first column.
        first_numeric = pd.to_numeric(df[first], errors="coerce")
        if first_numeric.isna().any():
            idx = df[first].astype(str)
            x = df.drop(columns=[first]).apply(pd.to_numeric, errors="raise")
            x.index = idx
        else:
            x = df.apply(pd.to_numeric, errors="raise")

    if x.shape[1] != 102:
        raise AssertionError(f"Expected BRCA-102 expression, got {x.shape}")

    if x.columns.duplicated().any():
        raise ValueError("Duplicate gene names in expression.")

    return x


def read_labels(path: Path) -> pd.Series:
    df = pd.read_csv(path)

    if "subtype" in df.columns:
        s = pd.to_numeric(df["subtype"], errors="raise").astype(int)
    else:
        s = pd.to_numeric(df.iloc[:, -1], errors="raise").astype(int)

    if len(s) != 638:
        raise AssertionError(f"Expected 638 BRCA labels, got {len(s)}")

    return s.reset_index(drop=True)


def canonical_pair(a: Any, b: Any) -> str:
    x, y = sorted([str(a).strip().upper(), str(b).strip().upper()])
    return f"{x}--{y}"


def directed_pair(a: Any, b: Any) -> str:
    return f"{str(a).strip().upper()}>>{str(b).strip().upper()}"


def split_skeleton_key(key: Any) -> Tuple[str, str]:
    """
    Parse the unordered skeleton-key conventions used by the currently
    integrated methods.

    Historical/current method conventions are not identical:
      - RegDiffusion / GIRAFFE commonly use: A--B
      - GRNFormer Step90 uses:              A__B
      - DAGMA directed keys use:            A__TO__B

    This helper is ONLY for unordered skeletons. DAGMA directed keys are
    deliberately rejected here and handled by the DAGMA-specific parser.
    """
    s = str(key).strip()

    if "__TO__" in s:
        raise ValueError(
            f"Directed DAGMA edge key passed to skeleton parser: {key}"
        )

    for sep in ("--", "__"):
        if sep in s:
            parts = s.split(sep, 1)
            if len(parts) == 2 and parts[0] and parts[1]:
                return parts[0], parts[1]

    raise ValueError(
        f"Invalid skeleton key: {key}. "
        "Expected unordered separator '--' or '__'."
    )


def output_dir(run_dir: Path, method: str) -> Path:
    return run_dir / "01_native_audit" / method


def shared_cache_dir(fei_root: Path, method: str, seed: int, subtype: int) -> Path:
    return (
        fei_root
        / "_expanded4_shared_cache"
        / method
        / f"seed{seed}"
        / f"subtype_{subtype}"
    )


def run_dir_for(
    fei_root: Path,
    ratio: float,
    seed: int,
    subtype: int,
) -> Path:
    run = (
        fei_root
        / "runs"
        / f"ratio{fmt_ratio(ratio)}_seed{seed}"
        / f"BRCA_FEI_subtype{subtype}_ratio{fmt_ratio(ratio)}_seed{seed}"
    )
    if not run.exists():
        raise FileNotFoundError(run)
    return run


def method_identity(df: pd.DataFrame, method: str) -> pd.Series:
    if method == "dagma":
        if {"regulator", "target"}.issubset(df.columns):
            return df.apply(
                lambda r: directed_pair(r["regulator"], r["target"]),
                axis=1,
            )
        if {"gene_a", "gene_b"}.issubset(df.columns):
            return df.apply(
                lambda r: directed_pair(r["gene_a"], r["gene_b"]),
                axis=1,
            )
        if "edge_key" in df.columns:
            return df["edge_key"].astype(str).str.replace("__TO__", ">>", regex=False)

    if "skeleton_key" in df.columns:
        return df["skeleton_key"].astype(str).map(
            lambda x: canonical_pair(*split_skeleton_key(x))
        )

    if {"gene_a", "gene_b"}.issubset(df.columns):
        return df.apply(lambda r: canonical_pair(r["gene_a"], r["gene_b"]), axis=1)

    if {"gene_low", "gene_high"}.issubset(df.columns):
        return df.apply(lambda r: canonical_pair(r["gene_low"], r["gene_high"]), axis=1)

    raise KeyError(f"Cannot derive {method} identity from columns={list(df.columns)}")


def argparse_default(script: Path, flag: str) -> Any:
    """
    Extract a literal argparse default from current source.
    """
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue

        flags = []
        for arg in node.args:
            try:
                v = ast.literal_eval(arg)
            except Exception:
                continue
            if isinstance(v, str):
                flags.append(v)

        if flag not in flags:
            continue

        for kw in node.keywords:
            if kw.arg == "default":
                try:
                    return ast.literal_eval(kw.value)
                except Exception:
                    return None
    return None


def add_fei_payload_cell(value: Any, payload: Dict[str, Any]) -> Any:
    if isinstance(value, dict):
        x = dict(value)
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
            x = dict(parsed) if isinstance(parsed, dict) else {"original": parsed}
        except Exception:
            x = {"original": value}
    elif value is None or (isinstance(value, float) and np.isnan(value)):
        x = {}
    else:
        x = {"original": value}

    x.update(payload)
    return x


def is_acyclic_from_matrix(W: np.ndarray) -> bool:
    n = W.shape[0]
    indeg = np.count_nonzero(W, axis=0).astype(int)
    outgoing = [np.flatnonzero(W[i] != 0).tolist() for i in range(n)]
    stack = [i for i in range(n) if indeg[i] == 0]
    seen = 0

    while stack:
        u = stack.pop()
        seen += 1
        for v in outgoing[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)

    return seen == n


# Historical Base6 design check

def infer_base6_ratio_sampling_policy(fei_root: Path) -> Dict[str, Any]:
    """
    Determine whether historical injected sets were nested across 5/10/20
    for the same seed/subtype. This is descriptive only.
    """
    checked = 0
    nested = 0
    missing = 0

    methods = ["pearson", "spearman", "wgcna", "genie3", "grnboost2", "gesubnet"]

    for method in methods:
        for seed in SEEDS:
            for subtype in SUBTYPES:
                sets = {}
                ok = True

                for ratio in RATIOS:
                    try:
                        run = run_dir_for(fei_root, ratio, seed, subtype)
                    except FileNotFoundError:
                        ok = False
                        break

                    p = run / "candidate_tables_labeled" / f"{method}.parquet"
                    if not p.exists():
                        ok = False
                        break

                    df = pd.read_parquet(p)
                    if "is_injected" not in df.columns:
                        ok = False
                        break

                    inj = df[df["is_injected"].astype(bool)].copy()
                    sets[ratio] = set(method_identity(inj, method))

                if not ok:
                    missing += 1
                    continue

                checked += 1
                if (
                    sets[5.0].issubset(sets[10.0])
                    and sets[10.0].issubset(sets[20.0])
                ):
                    nested += 1

    fraction = nested / checked if checked else 0.0

    return {
        "triplets_checked": checked,
        "triplets_missing": missing,
        "nested_triplets": nested,
        "nested_fraction": fraction,
        "recommended_policy": (
            "nested" if checked and fraction >= 0.80 else "independent"
        ),
    }


# Baseline universes

def normalize_dagma_baseline(
    registry_path: Path,
    subtype: int,
    genes: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Recover the *actual frozen DAGMA candidate set* from the unified Expanded10
    registry.

    Important schema rule
    ---------------------
    The unified registry is a union schema across methods, so columns such as
    regulator/target may exist globally while being entirely null for DAGMA.
    Never select endpoint columns by column-name presence alone.

    DAGMA direction is recovered in this priority order:
      1. edge_key containing ``__TO__`` (explicit method-native direction);
      2. endpoint pair with the largest number of valid, non-self, BRCA-gene
         rows.

    The noncandidate pool is the complement of the frozen thresholded DAGMA
    candidate set in the 102-gene directed universe (102*101=10302).
    """
    if not registry_path.exists():
        raise FileNotFoundError(registry_path)

    reg = pd.read_parquet(registry_path)

    if "method" not in reg.columns or "subtype" not in reg.columns:
        raise KeyError("Expanded10 registry lacks method/subtype.")

    d = reg[
        reg["method"].astype(str).str.lower().eq("dagma")
        & pd.to_numeric(reg["subtype"], errors="coerce").eq(subtype)
    ].copy()

    if d.empty:
        raise RuntimeError(
            f"No DAGMA rows for subtype={subtype} in {registry_path}"
        )

    gene_set = {str(g).strip().upper() for g in genes}

    # Recover directed endpoints robustly.
    endpoint_source = None
    regulator = None
    target = None

    # Best source: DAGMA's explicit directed edge_key.
    if "edge_key" in d.columns:
        ek = d["edge_key"].astype("string")
        has_to = ek.str.contains("__TO__", regex=False, na=False)
        if int(has_to.sum()) == len(d):
            parts = ek.str.split("__TO__", n=1, expand=True)
            a = parts[0].astype(str).str.strip().str.upper()
            b = parts[1].astype(str).str.strip().str.upper()
            valid = (
                a.isin(gene_set)
                & b.isin(gene_set)
                & a.ne(b)
            )
            if int(valid.sum()) == len(d):
                regulator = a
                target = b
                endpoint_source = "edge_key::__TO__"

    # Fallback: choose the endpoint pair that is actually populated for DAGMA,
    # not merely present in the union schema.
    if regulator is None or target is None:
        endpoint_pairs = [
            ("regulator", "target"),
            ("source", "target"),
            ("base_source", "base_target"),
            ("gene_a", "gene_b"),
        ]

        candidates = []
        for a_col, b_col in endpoint_pairs:
            if a_col not in d.columns or b_col not in d.columns:
                continue

            a = d[a_col].astype("string").str.strip().str.upper()
            b = d[b_col].astype("string").str.strip().str.upper()

            valid = (
                a.notna()
                & b.notna()
                & a.isin(gene_set)
                & b.isin(gene_set)
                & a.ne(b)
            )

            candidates.append(
                (
                    int(valid.sum()),
                    a_col,
                    b_col,
                    a,
                    b,
                )
            )

        if not candidates:
            raise KeyError(
                "Cannot recover DAGMA directed endpoints from unified registry. "
                f"Columns={list(d.columns)}"
            )

        candidates.sort(key=lambda x: x[0], reverse=True)
        n_valid, a_col, b_col, a, b = candidates[0]

        if n_valid != len(d):
            diagnostics = [
                {
                    "pair": f"{x[1]}/{x[2]}",
                    "valid_rows": x[0],
                    "total_rows": len(d),
                }
                for x in candidates
            ]
            raise RuntimeError(
                "No DAGMA endpoint representation is valid for all rows. "
                f"subtype={subtype}; diagnostics={diagnostics}"
            )

        regulator = a
        target = b
        endpoint_source = f"{a_col}/{b_col}"

    # Recover the method-native baseline edge score robustly.
    score_col = None
    score_values = None

    for c in [
        "base_edge_score",
        "dagma_weight",
        "weight",
        "score",
    ]:
        if c not in d.columns:
            continue

        x = pd.to_numeric(d[c], errors="coerce")
        if int(np.isfinite(x).sum()) == len(d):
            score_col = c
            score_values = x.astype(float)
            break

    if score_col is None and "method_specific_metrics" in d.columns:
        def get_weight(v):
            if isinstance(v, dict):
                return v.get("dagma_weight")
            if isinstance(v, str):
                try:
                    z = json.loads(v)
                    if isinstance(z, dict):
                        return z.get("dagma_weight")
                except Exception:
                    pass
            return None

        x = pd.to_numeric(
            d["method_specific_metrics"].map(get_weight),
            errors="coerce",
        )
        if int(np.isfinite(x).sum()) == len(d):
            score_col = "method_specific_metrics.dagma_weight"
            score_values = x.astype(float)

    if score_col is None or score_values is None:
        available = {
            c: int(
                np.isfinite(
                    pd.to_numeric(d[c], errors="coerce")
                ).sum()
            )
            for c in [
                "base_edge_score",
                "dagma_weight",
                "weight",
                "score",
            ]
            if c in d.columns
        }
        raise KeyError(
            "No fully populated DAGMA baseline weight could be recovered. "
            f"subtype={subtype}; finite_counts={available}"
        )

    base = pd.DataFrame({
        "regulator": regulator,
        "target": target,
        "base_edge_score": score_values.to_numpy(dtype=float),
    })

    base["_identity"] = (
        base["regulator"].astype(str)
        + ">>"
        + base["target"].astype(str)
    )

    if base["_identity"].duplicated().any():
        duplicates = (
            base.loc[
                base["_identity"].duplicated(keep=False),
                "_identity",
            ]
            .value_counts()
            .head(10)
            .to_dict()
        )
        raise RuntimeError(
            "Frozen DAGMA registry contains duplicate directed identities: "
            f"{duplicates}"
        )

    if len(base) != len(d):
        raise AssertionError(
            f"DAGMA baseline rows changed unexpectedly: {len(base)} vs {len(d)}"
        )

    # Candidate rank in the formal Native output is already the rank among the
    # thresholded DAGMA network. Use it when it is complete; otherwise use
    # deterministic descending abs(weight) order.
    if "candidate_rank" in d.columns:
        r = pd.to_numeric(d["candidate_rank"], errors="coerce")
        complete_rank = (
            int(r.notna().sum()) == len(d)
            and int(r.nunique()) == len(d)
        )
    else:
        r = pd.Series(np.nan, index=d.index)
        complete_rank = False

    if complete_rank:
        base["native_full_rank"] = r.to_numpy(dtype=int)
        base = base.sort_values(
            ["native_full_rank", "regulator", "target"],
            kind="mergesort",
        ).reset_index(drop=True)
    else:
        base = base.sort_values(
            ["base_edge_score", "regulator", "target"],
            key=lambda s: s.abs() if s.name == "base_edge_score" else s,
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        base["native_full_rank"] = np.arange(1, len(base) + 1)

    base["candidate_rank"] = np.arange(1, len(base) + 1)
    base["gene_a"] = base["regulator"]
    base["gene_b"] = base["target"]
    base["edge_key"] = base["regulator"] + "__TO__" + base["target"]
    base["natural_selected"] = True
    base["selection_source"] = (
        "FROZEN_EXPANDED10_DAGMA_THRESHOLD_NETWORK"
    )
    base["endpoint_source"] = endpoint_source
    base["score_source"] = score_col

    # Build the method-admissible noncandidate pool.
    selected = set(base["_identity"].astype(str))

    pool_rows = []
    for a in sorted(gene_set):
        for b in sorted(gene_set):
            if a == b:
                continue
            key = f"{a}>>{b}"
            if key in selected:
                continue

            pool_rows.append({
                "regulator": a,
                "target": b,
                "gene_a": a,
                "gene_b": b,
                "edge_key": a + "__TO__" + b,
                "base_edge_score": 0.0,
                "native_full_rank": np.nan,
                "natural_selected": False,
                "selection_source": "ABSENT_FROM_FROZEN_DAGMA_THRESHOLD_NETWORK",
                "endpoint_source": endpoint_source,
                "score_source": score_col,
                "_identity": key,
            })

    pool = pd.DataFrame(pool_rows)

    expected_universe = len(gene_set) * (len(gene_set) - 1)
    if len(base) + len(pool) != expected_universe:
        raise AssertionError(
            "DAGMA selected+noncandidate universe is inconsistent: "
            f"selected={len(base)}, pool={len(pool)}, "
            f"expected={expected_universe}"
        )

    if pool.empty:
        raise RuntimeError(
            f"DAGMA subtype={subtype} has no admissible noncandidate pool."
        )

    return base, pool

def normalize_grnformer_universe(
    step90_dir: Path,
    subtype: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    p = step90_dir / f"subtype_{subtype}" / "scored_skeleton_ranking.csv"
    if not p.exists():
        raise FileNotFoundError(p)

    sk = pd.read_csv(p).copy()

    required = {"skeleton_key", "skeleton_score"}
    missing = required - set(sk.columns)
    if missing:
        raise KeyError(f"GRNFormer skeleton ranking missing {sorted(missing)}")

    if "skeleton_rank" not in sk.columns:
        sk = sk.sort_values(
            ["skeleton_score", "skeleton_key"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        sk["skeleton_rank"] = np.arange(1, len(sk) + 1)

    if "gene_a" not in sk.columns or "gene_b" not in sk.columns:
        parsed = sk["skeleton_key"].astype(str).map(split_skeleton_key)
        sk["gene_a"] = parsed.map(lambda x: x[0])
        sk["gene_b"] = parsed.map(lambda x: x[1])

    # Canonical FEI identity must be delimiter-independent.  GRNFormer Step90
    # stores skeleton keys as A__B, whereas other methods often use A--B.
    sk["native_full_rank"] = pd.to_numeric(sk["skeleton_rank"], errors="raise")
    sk["_identity"] = [
        canonical_pair(a, b)
        for a, b in zip(sk["gene_a"], sk["gene_b"])
    ]

    # Validate that the stored skeleton_key encodes the same unordered pair.
    parsed_keys = sk["skeleton_key"].astype(str).map(
        lambda x: canonical_pair(*split_skeleton_key(x))
    )
    mismatch = parsed_keys.ne(sk["_identity"])
    if mismatch.any():
        examples = sk.loc[
            mismatch,
            ["skeleton_key", "gene_a", "gene_b"],
        ].head(10).to_dict(orient="records")
        raise ValueError(
            f"GRNFormer subtype={subtype}: skeleton_key/endpoints mismatch. "
            f"Examples={examples}"
        )

    sk = sk.sort_values(
        ["skeleton_score", "skeleton_key"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    if len(sk) < 300:
        raise RuntimeError(f"GRNFormer subtype={subtype} has only {len(sk)} skeletons.")

    boundary = float(sk.iloc[299]["skeleton_score"])
    base = sk[sk["skeleton_score"] >= boundary].copy().reset_index(drop=True)
    base["candidate_rank"] = np.arange(1, len(base) + 1)
    base["natural_selected"] = True
    base["selection_source"] = "FORMAL_TOP300_WITH_BOUNDARY_TIES"

    selected = set(base["_identity"])
    pool = sk[~sk["_identity"].isin(selected)].copy().reset_index(drop=True)
    pool["natural_selected"] = False
    pool["selection_source"] = "FORMAL_SCORED_NONCANDIDATE"

    if base["_identity"].duplicated().any():
        raise RuntimeError(
            f"GRNFormer subtype={subtype}: duplicate canonical skeletons "
            "in forced-candidate baseline."
        )
    if pool["_identity"].duplicated().any():
        raise RuntimeError(
            f"GRNFormer subtype={subtype}: duplicate canonical skeletons "
            "in noncandidate pool."
        )
    if set(base["_identity"]) & set(pool["_identity"]):
        raise RuntimeError(
            f"GRNFormer subtype={subtype}: baseline/pool identity overlap."
        )

    return base, pool


def normalize_regdiffusion_universe(
    fullfit_dir: Path,
    subtype: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    p = fullfit_dir / f"subtype_{subtype}" / "skeleton_scores_fullfit.parquet"
    if not p.exists():
        raise FileNotFoundError(p)

    sk = pd.read_parquet(p).copy()

    if "rank" not in sk.columns:
        sk = sk.sort_values(
            ["abs_weight", "skeleton_key"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        sk["rank"] = np.arange(1, len(sk) + 1)

    if "gene_a" not in sk.columns or "gene_b" not in sk.columns:
        if {"gene_low", "gene_high"}.issubset(sk.columns):
            sk["gene_a"] = sk["gene_low"].astype(str)
            sk["gene_b"] = sk["gene_high"].astype(str)
        else:
            split = sk["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
            sk["gene_a"] = split[0]
            sk["gene_b"] = split[1]

    sk["native_full_rank"] = pd.to_numeric(sk["rank"], errors="raise")
    sk["_identity"] = sk["skeleton_key"].astype(str).map(
        lambda x: canonical_pair(*split_skeleton_key(x))
    )

    sk = sk.sort_values(
        ["native_full_rank", "skeleton_key"],
        kind="mergesort",
    ).reset_index(drop=True)

    base = sk.head(300).copy()
    base["candidate_rank"] = np.arange(1, len(base) + 1)
    base["natural_selected"] = True
    base["selection_source"] = "FORMAL_TOP300"

    selected = set(base["_identity"])
    pool = sk[~sk["_identity"].isin(selected)].copy().reset_index(drop=True)
    pool["natural_selected"] = False
    pool["selection_source"] = "FORMAL_RANKED_NONCANDIDATE"

    return base, pool


def normalize_giraffe_universe(
    formal_dir: Path,
    subtype: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    p = formal_dir / f"subtype_{subtype}" / "skeleton_candidates.csv"
    if not p.exists():
        raise FileNotFoundError(p)

    sk = pd.read_csv(p).copy()

    if "candidate_rank" not in sk.columns:
        sk = sk.sort_values(
            ["abs_weight", "skeleton_key"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        sk["candidate_rank"] = np.arange(1, len(sk) + 1)

    if "gene_a" not in sk.columns or "gene_b" not in sk.columns:
        if {"gene_low", "gene_high"}.issubset(sk.columns):
            sk["gene_a"] = sk["gene_low"].astype(str)
            sk["gene_b"] = sk["gene_high"].astype(str)
        else:
            split = sk["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
            sk["gene_a"] = split[0]
            sk["gene_b"] = split[1]

    sk["native_full_rank"] = pd.to_numeric(sk["candidate_rank"], errors="raise")
    sk["_identity"] = sk["skeleton_key"].astype(str).map(
        lambda x: canonical_pair(*split_skeleton_key(x))
    )

    sk = sk.sort_values(
        ["native_full_rank", "skeleton_key"],
        kind="mergesort",
    ).reset_index(drop=True)

    base = sk.head(300).copy()
    base["candidate_rank"] = np.arange(1, len(base) + 1)
    base["natural_selected"] = True
    base["selection_source"] = "FORMAL_TOP300"

    selected = set(base["_identity"])
    pool = sk[~sk["_identity"].isin(selected)].copy().reset_index(drop=True)
    pool["natural_selected"] = False
    pool["selection_source"] = "FORMAL_RANKED_NONCANDIDATE"

    return base, pool


def load_universe(
    method: str,
    subtype: int,
    args: argparse.Namespace,
    genes: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if method == "dagma":
        return normalize_dagma_baseline(args.expanded10_registry, subtype, genes)
    if method == "grnformer":
        return normalize_grnformer_universe(args.grnformer_step90_dir, subtype)
    if method == "regdiffusion":
        return normalize_regdiffusion_universe(args.regdiffusion_fullfit_dir, subtype)
    if method == "giraffe":
        return normalize_giraffe_universe(args.giraffe_formal_dir, subtype)
    raise ValueError(method)


# Injection planning

def build_forced_candidate_table(
    baseline: pd.DataFrame,
    pool: pd.DataFrame,
    method: str,
    ratio: float,
    seed: int,
    subtype: int,
    sampling_policy: str,
    nested_slot_perm: Optional[np.ndarray] = None,
    nested_pool_perm: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base = baseline.copy().reset_index(drop=True)
    outside = pool.copy().reset_index(drop=True)

    k = len(base)
    n_injected = int(round(k * float(ratio) / 100.0))
    n_injected = max(1, n_injected)

    if n_injected > len(outside):
        raise RuntimeError(
            f"{method}: need {n_injected} injected edges but pool has {len(outside)}"
        )

    if sampling_policy == "nested":
        if nested_slot_perm is None or nested_pool_perm is None:
            raise ValueError("Nested permutations required.")
        replace_slots = nested_slot_perm[:n_injected]
        pool_idx = nested_pool_perm[:n_injected]
    else:
        rng_seed = (
            int(seed)
            + int(subtype) * 10007
            + METHOD_OFFSETS[method]
            + int(round(float(ratio) * 1000))
        )
        rng = np.random.default_rng(rng_seed)
        replace_slots = rng.choice(k, size=n_injected, replace=False)
        pool_idx = rng.choice(len(outside), size=n_injected, replace=False)

    replace_slots = np.asarray(replace_slots, dtype=int)
    pool_idx = np.asarray(pool_idx, dtype=int)

    # Deterministic pairing by forced slot.
    order = np.argsort(replace_slots)
    replace_slots = replace_slots[order]
    pool_idx = pool_idx[order]

    replacement_map = {
        int(slot): int(pi)
        for slot, pi in zip(replace_slots, pool_idx)
    }

    rows = []
    injected_rows = []

    for slot in range(k):
        if slot not in replacement_map:
            record = base.iloc[slot].to_dict()
            record["is_injected"] = False
            record["forced_candidate_slot"] = slot + 1
            record["candidate_rank"] = slot + 1
            record["replaced_baseline_identity"] = None
            rows.append(record)
            continue

        pool_row = outside.iloc[replacement_map[slot]].to_dict()
        replaced = base.iloc[slot].to_dict()

        record = dict(pool_row)
        record["is_injected"] = True
        record["forced_candidate_slot"] = slot + 1
        record["candidate_rank"] = slot + 1
        record["replaced_baseline_identity"] = str(replaced["_identity"])
        rows.append(record)

        inj = dict(record)
        inj["method"] = method
        inj["subtype"] = int(subtype)
        inj["ratio"] = float(ratio)
        inj["seed"] = int(seed)
        injected_rows.append(inj)

    labeled = pd.DataFrame(rows).sort_values(
        ["candidate_rank"],
        kind="mergesort",
    ).reset_index(drop=True)

    labeled["_identity_check"] = method_identity(labeled, method)

    if labeled["_identity_check"].duplicated().any():
        dup = labeled.loc[
            labeled["_identity_check"].duplicated(keep=False),
            "_identity_check",
        ].tolist()
        raise RuntimeError(f"{method}: duplicate forced candidates: {dup[:10]}")

    if len(labeled) != k:
        raise AssertionError(f"{method}: forced candidate count changed.")

    observed = int(labeled["is_injected"].sum())
    if observed != n_injected:
        raise AssertionError(
            f"{method}: injected count={observed}, expected={n_injected}"
        )

    blind = labeled.drop(
        columns=[
            "is_injected",
            "replaced_baseline_identity",
            "_identity_check",
        ],
        errors="ignore",
    ).copy()

    injected = pd.DataFrame(injected_rows)

    return blind, labeled, injected


def plan_all(args: argparse.Namespace) -> None:
    expr = read_expression(args.expression_csv)
    genes = list(expr.columns.astype(str))

    historical_sampling = infer_base6_ratio_sampling_policy(args.fei_root)

    if args.sampling_policy == "auto":
        sampling_policy = historical_sampling["recommended_policy"]
    else:
        sampling_policy = args.sampling_policy

    print("[HISTORICAL SAMPLING]", historical_sampling)
    print("[EXPANDED4 POLICY]", sampling_policy)

    universe_cache = {}

    for method in METHODS:
        for subtype in SUBTYPES:
            base, pool = load_universe(method, subtype, args, genes)
            universe_cache[(method, subtype)] = (base, pool)

            print(
                f"[UNIVERSE] method={method} subtype={subtype} "
                f"baseline={len(base)} pool={len(pool)}",
                flush=True,
            )

            if base.empty or pool.empty:
                raise RuntimeError(
                    f"{method} subtype={subtype}: empty baseline or pool."
                )

    plan_qc_rows = []

    # Plan jointly per method/seed/subtype so a nested policy can be honored.
    for method in METHODS:
        for seed in SEEDS:
            for subtype in SUBTYPES:
                base, pool = universe_cache[(method, subtype)]

                nested_slot_perm = nested_pool_perm = None
                if sampling_policy == "nested":
                    rng_seed = (
                        int(seed)
                        + int(subtype) * 10007
                        + METHOD_OFFSETS[method]
                    )
                    rng = np.random.default_rng(rng_seed)
                    nested_slot_perm = rng.permutation(len(base))
                    nested_pool_perm = rng.permutation(len(pool))

                for ratio in RATIOS:
                    run = run_dir_for(args.fei_root, ratio, seed, subtype)

                    blind_path = (
                        run
                        / "candidate_tables_blind"
                        / f"{method}.parquet"
                    )
                    labeled_path = (
                        run
                        / "candidate_tables_labeled"
                        / f"{method}.parquet"
                    )

                    if (
                        blind_path.exists()
                        and labeled_path.exists()
                        and not args.overwrite_plan
                    ):
                        labeled = pd.read_parquet(labeled_path)
                        blind = pd.read_parquet(blind_path)
                        injected = labeled[
                            labeled["is_injected"].astype(bool)
                        ].copy()
                    else:
                        blind, labeled, injected = build_forced_candidate_table(
                            baseline=base,
                            pool=pool,
                            method=method,
                            ratio=ratio,
                            seed=seed,
                            subtype=subtype,
                            sampling_policy=sampling_policy,
                            nested_slot_perm=nested_slot_perm,
                            nested_pool_perm=nested_pool_perm,
                        )

                        blind_path.parent.mkdir(parents=True, exist_ok=True)
                        labeled_path.parent.mkdir(parents=True, exist_ok=True)

                        sanitize_for_parquet(blind).to_parquet(
                            blind_path,
                            index=False,
                        )
                        sanitize_for_parquet(labeled).to_parquet(
                            labeled_path,
                            index=False,
                        )

                    plan_qc_rows.append({
                        "method": method,
                        "subtype": subtype,
                        "ratio": ratio,
                        "seed": seed,
                        "candidate_count": int(len(labeled)),
                        "injected_count": int(
                            labeled["is_injected"].astype(bool).sum()
                        ),
                        "expected_injected_count": int(
                            round(len(labeled) * ratio / 100.0)
                        ),
                        "blind_path": str(blind_path),
                        "labeled_path": str(labeled_path),
                    })

    # Write per-run Expanded4 labels and merged Expanded10 labels.
    for ratio in RATIOS:
        for seed in SEEDS:
            for subtype in SUBTYPES:
                run = run_dir_for(args.fei_root, ratio, seed, subtype)

                expanded4_parts = []
                for method in METHODS:
                    p = run / "candidate_tables_labeled" / f"{method}.parquet"
                    lab = pd.read_parquet(p)
                    inj = lab[lab["is_injected"].astype(bool)].copy()
                    inj["method"] = method
                    inj["subtype"] = subtype
                    inj["ratio"] = ratio
                    inj["seed"] = seed
                    expanded4_parts.append(inj)

                expanded4 = pd.concat(
                    expanded4_parts,
                    ignore_index=True,
                    sort=False,
                )
                expanded4 = sanitize_for_parquet(expanded4)
                expanded4.to_parquet(
                    run / PLAN_LABEL_FILE,
                    index=False,
                )

                base6_label = run / "injection_edges.parquet"
                merged_path = run / PLAN_MERGED_FILE
                if base6_label.exists():
                    base6 = pd.read_parquet(base6_label)
                    merged = pd.concat(
                        [base6, expanded4],
                        ignore_index=True,
                        sort=False,
                    )
                else:
                    merged = expanded4.copy()

                sanitize_for_parquet(merged).to_parquet(
                    merged_path,
                    index=False,
                )

                manifest = {
                    "protocol": PROTOCOL,
                    "created_at": datetime.now().isoformat(),
                    "run_dir": str(run),
                    "ratio": ratio,
                    "seed": seed,
                    "subtype": subtype,
                    "methods_added": METHODS,
                    "sampling_policy": sampling_policy,
                    "historical_sampling_diagnostic": historical_sampling,
                    "reference_evidence_map_read": False,
                    "reference_blind": True,
                    "injection_semantics": (
                        "FORCED_POST_CANDIDATE_REPLACEMENT_FROM_"
                        "METHOD_ADMISSIBLE_NONCANDIDATE_UNIVERSE"
                    ),
                    "interpretation_boundary": (
                        "Injected means controlled noncandidate perturbation; "
                        "it does not mean biologically proven false."
                    ),
                    "base6_injection_edges_modified": False,
                    "outputs": {
                        "expanded4_labels": str(run / PLAN_LABEL_FILE),
                        "expanded10_merged_labels": str(merged_path),
                    },
                }
                write_json(
                    manifest,
                    run / "expanded4_injection_plan_manifest.json",
                )

    qc = pd.DataFrame(plan_qc_rows)
    qc_dir = (
        args.fei_root
        / "_framework_validity_qc"
        / "08_expanded4_injection_plan_v1"
    )
    qc_dir.mkdir(parents=True, exist_ok=True)
    qc.to_csv(qc_dir / "expanded4_injection_plan_qc_v1.csv", index=False)

    summary = [
        "# Expanded4 FEI Injection Plan v1",
        "",
        f"- Sampling policy: `{sampling_policy}`",
        f"- Historical nested fraction: `{historical_sampling['nested_fraction']:.4f}`",
        f"- Planned method-level units: `{len(qc)}`",
        f"- Methods: `{', '.join(METHODS)}`",
        "- Ratios: `5, 10, 20`",
        "- Seeds: `20260729..20260802` (five frozen seeds)",
        "- Subtypes: `0..4`",
        "",
        "Injection labels are kept outside Native Audit outputs.",
        "No Base6 historical file was overwritten.",
    ]
    (qc_dir / "summary.md").write_text("\n".join(summary), encoding="utf-8")

    print("[PASS] Expanded4 FEI plan created.")
    print(qc.groupby("method")[["candidate_count", "injected_count"]].agg(["min", "max"]).to_string())
    print("[QC]", qc_dir)


# Output validation / publishing

def append_or_create_summary(
    out_dir: Path,
    method: str,
    run_dir: Path,
    subtype: int,
    ratio: float,
    seed: int,
    audited: pd.DataFrame,
    extra_lines: Optional[List[str]] = None,
) -> None:
    p = out_dir / OUTPUT_FILES["summary"]

    lines = []
    if p.exists():
        lines.append(p.read_text(encoding="utf-8", errors="replace").rstrip())
        lines.append("")
        lines.append("---")
        lines.append("")

    lines += [
        f"# Expanded4 FEI metadata — {method}",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Run: `{run_dir.name}`",
        f"- Subtype: `{subtype}`",
        f"- Ratio: `{ratio}%`",
        f"- FEI seed: `{seed}`",
        "- Candidate mode: `FORCED_POST_CANDIDATE_REPLACEMENT`",
        "- Injection labels hidden during Native Audit: `True`",
        "- Reference Evidence Map read: `False`",
        "",
    ]

    if "native_status" in audited.columns:
        counts = audited["native_status"].astype(str).value_counts().to_dict()
        lines += [
            "## Native status counts",
            "",
            "```json",
            json.dumps(counts, indent=2, ensure_ascii=False),
            "```",
            "",
        ]

    if extra_lines:
        lines.extend(extra_lines)

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_manifest(
    out_dir: Path,
    method: str,
    run_dir: Path,
    subtype: int,
    ratio: float,
    seed: int,
    args: argparse.Namespace,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    p = out_dir / OUTPUT_FILES["manifest"]

    if p.exists():
        try:
            payload = read_json(p)
        except Exception:
            payload = {}
    else:
        payload = {}

    payload["fei_extension"] = {
        "protocol": PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "BRCA",
        "method": method,
        "subtype": subtype,
        "ratio_pct": ratio,
        "seed": seed,
        "run_dir": str(run_dir),
        "candidate_mode": "FORCED_POST_CANDIDATE_REPLACEMENT",
        "injection_labels_hidden_during_audit": True,
        "reference_evidence_map_read": False,
        "reference_blind": True,
        "interpretation_boundary": (
            "Injected edges are controlled method-admissible noncandidates, "
            "not biologically proven false edges."
        ),
        **(extra or {}),
    }

    write_json(payload, p)


def validate_method_output(
    run_dir: Path,
    method: str,
    subtype: int,
    ratio: float,
    seed: int,
) -> Dict[str, Any]:
    out = output_dir(run_dir, method)
    audited_path = out / OUTPUT_FILES["audited"]
    blind_path = run_dir / "candidate_tables_blind" / f"{method}.parquet"
    labeled_path = run_dir / "candidate_tables_labeled" / f"{method}.parquet"

    errors = []

    for p in [audited_path, blind_path, labeled_path]:
        if not p.exists():
            errors.append(f"Missing: {p}")

    if errors:
        report = {
            "status": "FAILED",
            "method": method,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "errors": errors,
        }
        out.mkdir(parents=True, exist_ok=True)
        write_json(report, out / OUTPUT_FILES["validation"])
        return report

    audited = pd.read_parquet(audited_path)
    blind = pd.read_parquet(blind_path)
    labeled = pd.read_parquet(labeled_path)

    try:
        aid = method_identity(audited, method)
        bid = method_identity(blind, method)
        lid = method_identity(labeled, method)
    except Exception as exc:
        errors.append(f"Identity extraction failed: {exc!r}")
        aid = pd.Series([], dtype=str)
        bid = pd.Series([], dtype=str)
        lid = pd.Series([], dtype=str)

    aset = set(aid.astype(str))
    bset = set(bid.astype(str))

    if len(audited) != len(blind):
        errors.append(
            f"Audited rows={len(audited)} != blind candidates={len(blind)}"
        )

    if aset != bset:
        errors.append(
            f"Audited/blind identity mismatch: "
            f"missing={len(bset-aset)}, extra={len(aset-bset)}"
        )

    injected_set = set(
        lid[labeled["is_injected"].astype(bool)].astype(str)
    )
    captured = len(aset & injected_set)

    if captured != len(injected_set):
        errors.append(
            f"Injected capture={captured}, expected={len(injected_set)}"
        )

    if "native_status" not in audited.columns:
        errors.append("native_status column missing")
    if aid.duplicated().any() or bid.duplicated().any() or lid.duplicated().any():
        errors.append('Duplicate candidate identity')
    if set(lid.astype(str)) != bset:
        errors.append('Blind/labeled candidate identities differ')
    forbidden = {'is_injected', 'replaced_baseline_identity', 'injection_label'}
    if forbidden.intersection(audited.columns):
        errors.append('Injection labels leaked into Native Audit output')

    # Keep NA separate from rejection; never convert INSUFFICIENT_EVIDENCE to LOW.
    support_by_group = {}
    for name, mask in [('injected', aid.astype(str).isin(injected_set)),
                       ('retained_original', ~aid.astype(str).isin(injected_set))]:
        part = audited.loc[mask.to_numpy()]
        support_by_group[name] = {'n': len(part)}
        for column in ('selection_rate', 'sample_removal_retention', 'native_score'):
            if column in part:
                values = pd.to_numeric(part[column], errors='coerce')
                support_by_group[name][column + '_n_finite'] = int(np.isfinite(values).sum())
                support_by_group[name][column + '_mean'] = float(values.mean()) if values.notna().any() else None
        if 'native_status' in part:
            support_by_group[name]['status_counts'] = part['native_status'].astype(str).value_counts().to_dict()

    status_counts = (
        audited["native_status"].astype(str).value_counts().to_dict()
        if "native_status" in audited.columns
        else {}
    )

    report = {
        "status": "PASSED" if not errors else "FAILED",
        "protocol": PROTOCOL,
        "dataset": "BRCA",
        "method": method,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "audited_rows": int(len(audited)),
        "blind_candidate_rows": int(len(blind)),
        "injected_expected": int(len(injected_set)),
        "injected_captured": int(captured),
        "support_by_group": support_by_group,
        "status_counts": status_counts,
        "errors": errors,
        "reference_evidence_map_read": False,
        "labels_hidden_during_native_audit": True,
    }

    write_json(report, out / OUTPUT_FILES["validation"])

    audited.head(100).to_csv(
        out / OUTPUT_FILES["preview"],
        index=False,
    )

    return report


def finalize_output(
    audited: pd.DataFrame,
    run_dir: Path,
    method: str,
    subtype: int,
    ratio: float,
    seed: int,
    args: argparse.Namespace,
    extra_manifest: Optional[Dict[str, Any]] = None,
    extra_summary: Optional[List[str]] = None,
) -> Dict[str, Any]:
    out = output_dir(run_dir, method)
    out.mkdir(parents=True, exist_ok=True)

    audited_safe = sanitize_for_parquet(audited)
    audited_safe.to_parquet(
        out / OUTPUT_FILES["audited"],
        index=False,
    )

    append_or_create_summary(
        out,
        method,
        run_dir,
        subtype,
        ratio,
        seed,
        audited_safe,
        extra_lines=extra_summary,
    )

    extra_manifest = dict(extra_manifest or {})
    extra_manifest['output_sha256'] = sha256_file(out / OUTPUT_FILES['audited'])
    ensure_manifest(
        out,
        method,
        run_dir,
        subtype,
        ratio,
        seed,
        args,
        extra=extra_manifest,
    )

    report = validate_method_output(
        run_dir,
        method,
        subtype,
        ratio,
        seed,
    )

    if report["status"] != "PASSED":
        raise RuntimeError(
            f"{method} FEI validation failed: {report['errors']}"
        )

    return report



def _runtime_process_snapshot() -> Dict[str, Any]:
    """
    Linux best-effort process snapshot used only for progress logging.
    No scientific state is read or modified.
    """
    out: Dict[str, Any] = {
        "pid": os.getpid(),
        "threads": None,
        "rss_mb": None,
    }

    status = Path("/proc/self/status")
    if not status.exists():
        return out

    try:
        for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Threads:"):
                out["threads"] = int(line.split()[1])
            elif line.startswith("VmRSS:"):
                # VmRSS is reported in kB.
                out["rss_mb"] = round(float(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass

    return out


class _ProgressHeartbeat:
    """
    Terminal heartbeat for long silent native-audit sections.

    The heartbeat is observability-only. It does not change model parameters,
    seeds, candidate sets, Native thresholds, or outputs.
    """

    def __init__(
        self,
        label: str,
        interval_sec: float = 30.0,
        log_path: Optional[Path] = None,
    ) -> None:
        self.label = str(label)
        self.interval_sec = float(interval_sec)
        self.log_path = Path(log_path) if log_path is not None else None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_wall: Optional[float] = None
        self._start_cpu: Optional[float] = None

    def _emit(self, message: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)

        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                # Progress logging must never fail the scientific run.
                pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            if self._start_wall is None or self._start_cpu is None:
                continue
            elapsed = time.perf_counter() - self._start_wall
            cpu = time.process_time() - self._start_cpu
            snap = _runtime_process_snapshot()
            self._emit(
                f"{self.label} HEARTBEAT "
                f"elapsed={elapsed/60.0:.1f}min "
                f"process_cpu={cpu/60.0:.1f}min "
                f"pid={snap.get('pid')} "
                f"threads={snap.get('threads')} "
                f"rss_mb={snap.get('rss_mb')}"
            )

    def start(self) -> "_ProgressHeartbeat":
        self._start_wall = time.perf_counter()
        self._start_cpu = time.process_time()
        self._emit(f"{self.label} HEARTBEAT_START")
        self._thread = threading.Thread(
            target=self._loop,
            name=f"heartbeat-{self.label}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, status: str = "DONE") -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_sec + 1.0))

        if self._start_wall is not None and self._start_cpu is not None:
            elapsed = time.perf_counter() - self._start_wall
            cpu = time.process_time() - self._start_cpu
            self._emit(
                f"{self.label} HEARTBEAT_STOP "
                f"status={status} "
                f"elapsed={elapsed/60.0:.2f}min "
                f"process_cpu={cpu/60.0:.2f}min"
            )



# DAGMA

def dagma_frozen_settings(args):
    """Use exactly the arguments that Step76 passed to the frozen runner."""
    from adapters.dagma import DAGMANativeAuditConfig
    path = args.dagma_step75_config or (
        args.root / 'runs/BRCA_results_expanded_v1/01_dagma_registration_preflight_v1_0/dagma_formal_config_v1_0.json'
    )
    cfg = read_json(path)
    expected_version = 'DAGMA_FORMAL_BRCA_V1_0'
    # Step75 uses a formal-run dataset tag; it is still the BRCA dataset.
    # Accept only the verified historical tag and the plain BRCA tag.
    allowed_datasets = {'BRCA', 'BRCA_EXPANDED_DAGMA_FORMAL'}
    actual_version = cfg.get('config_version')
    actual_dataset = cfg.get('dataset')
    if actual_version != expected_version:
        raise ValueError(
            f'Step75 config_version mismatch: actual={actual_version!r}, '
            f'expected={expected_version!r}; path={path}'
        )
    if not isinstance(actual_dataset, str) or actual_dataset not in allowed_datasets:
        raise ValueError(
            f'Step75 dataset mismatch: actual={actual_dataset!r}, '
            f'allowed={sorted(allowed_datasets)!r}; path={path}'
        )
    print(f'[DAGMA FROZEN CONFIG] version={actual_version} '
          f'source_dataset={actual_dataset} fei_dataset=BRCA', flush=True)
    model, audit = cfg['model'], cfg['formal_native_audit']
    model_keys = ('lambda1', 'w_threshold', 'T', 'mu_init', 'mu_factor',
                  'warm_iter', 'max_iter', 'lr', 'checkpoint', 'variance_tol')
    kwargs = {k: model[k] for k in model_keys}
    kwargs.update({k: audit[k] for k in ('min_success_rate', 'small_subtype_threshold')})
    # Step76 did not override s/loss/status thresholds: retain the current adapter
    # values and record the complete effective configuration in every manifest.
    effective = DAGMANativeAuditConfig(**kwargs)
    effective.validate()
    defaults = {'bootstrap': int(audit['bootstrap_repeats']),
                'delete': int(audit['delete_repeats']),
                'delete_fraction': float(audit['delete_fraction']),
                'small_subtype_threshold': int(audit['small_subtype_threshold'])}
    if defaults['bootstrap'] <= 0 or defaults['delete'] <= 0 or not 0 < defaults['delete_fraction'] < 1:
        raise ValueError('Invalid frozen reconstruction settings')
    return effective, defaults, Path(path)


def _find_values(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from _find_values(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from _find_values(v, key)


def dagma_verify_frozen_baseline(args, subtype, base, config_path):
    formal = args.root / 'runs/BRCA_results_expanded_v1/02_dagma_formal_native_v1_0'
    step_manifest = read_json(formal / 'step76_manifest_v1_0.json')
    if step_manifest.get('step75_config_sha256') != sha256_file(config_path):
        raise RuntimeError('Step75 hash differs from the completed Step76 manifest.')
    if step_manifest.get('formal_native_pass') is not True:
        raise RuntimeError('Step76 formal_native_pass is not true.')
    subdir = formal / f'subtype_{subtype}'
    manifest = read_json(subdir / 'run_manifest.json')
    for name, path in [('expression_sha256', args.expression_csv), ('labels_sha256', args.labels_csv)]:
        values = list(_find_values(manifest, name))
        if not values or any(v != sha256_file(path) for v in values):
            raise RuntimeError(f'Cannot verify frozen Step76 input {name}; inspect {subdir}/run_manifest.json')
    frozen = pd.read_parquet(subdir / 'audited_edges.parquet')
    if 'subtype' in frozen:
        frozen = frozen[pd.to_numeric(frozen['subtype'], errors='raise').eq(subtype)]
    actual = pd.Series(pd.to_numeric(base['base_edge_score'], errors='raise').to_numpy(),
                       index=method_identity(base, 'dagma').to_numpy()).sort_index()
    weights = pd.to_numeric(frozen['base_edge_score'], errors='raise')
    expected = pd.Series(weights.to_numpy(), index=method_identity(frozen, 'dagma').to_numpy()).sort_index()
    if expected.index.duplicated().any() or not actual.index.equals(expected.index):
        raise RuntimeError('Expanded10 registry does not contain the complete directed Step76 baseline.')
    if not np.isfinite(expected.to_numpy()).all() or not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise RuntimeError('Expanded10 weights differ from the frozen Step76 DAGMA baseline.')
    if (actual == 0).any():
        raise RuntimeError('Frozen thresholded DAGMA baseline contains zero-weight candidate rows.')
    return subdir / 'audited_edges.parquet'


def dagma_runtime_contract(args, run, subtype):
    import importlib.metadata
    cfg, defaults, config_path = dagma_frozen_settings(args)
    versions = {}
    for package in ('numpy', 'pandas', 'scipy', 'dagma', 'threadpoolctl'):
        versions[package] = importlib.metadata.version(package)
    formal_dir = args.root / 'runs/BRCA_results_expanded_v1/02_dagma_formal_native_v1_0'
    paths = {'formal_baseline': formal_dir / f'subtype_{subtype}' / 'audited_edges.parquet',
             'formal_manifest': formal_dir / f'subtype_{subtype}' / 'run_manifest.json',
             'step76_manifest': formal_dir / 'step76_manifest_v1_0.json',
             'native_runner': args.root / 'scripts/dagma_native_audit.py',
             'driver': Path(__file__), 'adapter': args.root / 'adapters/dagma.py',
             'step75_config': config_path, 'expression': args.expression_csv,
             'labels': args.labels_csv, 'registry': args.expanded10_registry,
             'blind_candidates': run / 'candidate_tables_blind/dagma.parquet',
             'labeled_candidates': run / 'candidate_tables_labeled/dagma.parquet'}
    digests = {k: sha256_file(v) for k, v in paths.items()}
    if any(v is None for v in digests.values()):
        raise FileNotFoundError('Missing contract inputs: ' + str(paths))
    contract = {'version': 'DAGMA_FEI_V1_4', 'effective_config': cfg.to_dict(),
                'audit_context': defaults, 'versions': versions, 'input_sha256': digests,
                'subtype': int(subtype), 'threads': args.dagma_threads,
                'seed_policy': 'fei_seed + subtype*10007 + 110003',
                'baseline_absent_policy': 'NA_BASELINE_METRICS_NO_FORCED_REJECTION'}
    # Labeled file is hashed for provenance only. Its content is never sent to
    # the native adapter or used to choose metrics/status.
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return contract, fingerprint


def dagma_current_output(args, run, subtype, ratio, seed):
    out = output_dir(run, 'dagma')
    required = ('audited_edges.parquet', 'summary.md', 'run_manifest.json', 'validation_report.json')
    if not all((out / p).is_file() for p in required):
        return False
    _, fingerprint = dagma_runtime_contract(args, run, subtype)
    try:
        fei = read_json(out / 'run_manifest.json')['fei_extension']
        return (fei.get('runtime_fingerprint') == fingerprint
                and int(fei.get('seed', -1)) == seed
                and float(fei.get('ratio_pct', -1)) == ratio
                and fei.get('output_sha256') == sha256_file(out / 'audited_edges.parquet')
                and read_json(out / 'validation_report.json').get('status') == 'PASSED')
    except (ValueError, KeyError, TypeError):
        return False


def dagma_apply_absent_policy(audited):
    """Baseline absence is observable model state, never an injection label."""
    audited = audited.copy()
    absent = pd.to_numeric(audited['base_edge_score'], errors='raise').eq(0)
    audited['baseline_metric_applicable'] = ~absent
    for col in ('score_stability', 'rank_stability', 'sign_direction_consistency', 'native_score'):
        if col in audited:
            audited.loc[absent, col] = np.nan
    audited.loc[absent, 'native_status'] = 'INSUFFICIENT_EVIDENCE'
    for idx in audited.index[absent]:
        cell = audited.at[idx, 'method_specific_metrics']
        payload = json.loads(cell) if isinstance(cell, str) else dict(cell)
        for key in ('weight_sign_consistency', 'edge_ablation_l2_increase', 'edge_ablation_relative_increase'):
            payload[key] = None
        payload['baseline_absent_metric_policy'] = 'NO_BASELINE_SIGN_RANK_WEIGHT_OR_ABLATION_REFERENCE'
        audited.at[idx, 'method_specific_metrics'] = payload
        if 'warning_codes' in audited:
            flags = audited.at[idx, 'warning_codes']
            if isinstance(flags, str):
                try:
                    flags = json.loads(flags)
                except ValueError:
                    flags = flags.split('|') if flags else []
            if not isinstance(flags, (list, tuple, np.ndarray)):
                flags = []
            flags = [f for f in flags if f not in ('SCORE_UNSTABLE', 'RANK_UNSTABLE', 'SIGN_DIRECTION_UNSTABLE')]
            audited.at[idx, 'warning_codes'] = list(flags) + ['BASELINE_ABSENT_METRICS_NOT_APPLICABLE']
    return audited


def dagma_cached_fit(original_fit, expression, config, cache_dir, identity, counters):
    """Atomic, keyed per-matrix cache; failed fits are never cached."""
    import fcntl
    values = np.ascontiguousarray(expression.to_numpy(dtype=np.float64))
    header = {'config': config.to_dict(), 'columns': list(expression.columns.astype(str)),
              'shape': list(values.shape), 'identity': identity}
    h = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    h.update(values.tobytes())
    key = h.hexdigest()
    directory = cache_dir / 'keyed_matrices_v1_4'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + '.npz')
    with (directory / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    W = data['W'].copy()
                    meta = json.loads(str(data['metadata'].item()))
                    if str(data['key'].item()) != key:
                        raise ValueError('cache key mismatch')
                if W.shape != (values.shape[1], values.shape[1]) or not np.isfinite(W).all():
                    raise ValueError('invalid cached matrix')
                if np.any(np.diag(W) != 0) or not is_acyclic_from_matrix(W):
                    raise ValueError('cached matrix is not a DAG')
                counters['cache_hits'] += 1
                print('[DAGMA CACHE HIT] ' + key[:12], flush=True)
                return W, meta
            except Exception as exc:
                raise RuntimeError(f'Invalid cache {path}; inspect before reuse: {exc}') from exc
        W, meta = original_fit(expression, config)
        W = np.asarray(W, dtype=float)
        if W.shape != (values.shape[1], values.shape[1]) or not np.isfinite(W).all():
            raise ValueError('Invalid reconstructed DAGMA matrix')
        if np.any(np.diag(W) != 0) or not is_acyclic_from_matrix(W):
            raise ValueError('Reconstructed matrix is not a DAG')
        temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
        try:
            with temp.open('wb') as f:
                np.savez_compressed(f, W=W, metadata=np.array(json.dumps(meta, default=str)), key=np.array(key))
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink()
        counters['fits'] += 1
        return W, meta


def dagma_preflight(args):
    """Read-only compatibility check, no DAGMA fit and no plan changes."""
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from threadpoolctl import threadpool_info
    cfg, defaults, config_path = dagma_frozen_settings(args)
    runner = load_module(root / 'scripts/dagma_native_audit.py', 'fei_v14_dagma_runner_preflight')
    X, labels = runner.load_inputs(args.expression_csv, args.labels_csv)
    for subtype in SUBTYPES:
        base, _ = normalize_dagma_baseline(args.expanded10_registry, subtype, X.columns)
        dagma_verify_frozen_baseline(args, subtype, base, config_path)
        run = run_dir_for(args.fei_root, 5.0, SEEDS[0], subtype)
        dagma_runtime_contract(args, run, subtype)
        print(f'[PREFLIGHT] subtype={subtype} baseline_edges={len(base)} frozen_baseline=VERIFIED', flush=True)
    print(json.dumps({'effective_config': cfg.to_dict(), 'audit_context': defaults,
                      'threads_requested': args.dagma_threads, 'threadpools_before_fit_limit': threadpool_info()}, indent=2))
    print('[PASS] DAGMA v1.4 preflight; no training performed.')


def dagma_run_guarded(args, run, subtype, ratio, seed):
    import fcntl
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    lockdir = args.fei_root / '_expanded4_shared_cache/_unit_locks'
    lockdir.mkdir(parents=True, exist_ok=True)
    with (lockdir / f'dagma_{subtype}_{fmt_ratio(ratio)}_{seed}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another v1.4 process is running this DAGMA unit.')
        if dagma_current_output(args, run, subtype, ratio, seed):
            print('[SKIP] Verified matching DAGMA v1.4 output', flush=True)
            return read_json(output_dir(run, 'dagma') / 'validation_report.json')
        out = output_dir(run, 'dagma')
        if out.exists() and any(out.iterdir()):
            if not args.archive_incompatible_dagma:
                raise RuntimeError('Existing DAGMA output is incomplete or incompatible. Stop old workers, then use --archive-incompatible-dagma to preserve it before rerun: ' + str(out))
            archive = run / '_expanded4_previous_outputs' / ('dagma_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out), str(archive))
            print('[ARCHIVED] ' + str(archive), flush=True)
        return run_dagma(args, run, subtype, ratio, seed)


def dagma_context_defaults(root: Path) -> Dict[str, Any]:
    script = root / "scripts" / "dagma_native_audit.py"

    values = {
        "bootstrap": argparse_default(script, "--num_bootstrap"),
        "delete": argparse_default(script, "--num_delete_repeats"),
        "delete_fraction": argparse_default(script, "--delete_fraction"),
        "small_subtype_threshold": argparse_default(
            script,
            "--small_subtype_threshold",
        ),
    }

    required = ["bootstrap", "delete", "delete_fraction"]
    missing = [k for k in required if values[k] is None]
    if missing:
        raise RuntimeError(
            f"Could not recover current DAGMA runner defaults: {missing}"
        )

    if values["small_subtype_threshold"] is None:
        values["small_subtype_threshold"] = 30

    return values


def run_dagma(
    args: argparse.Namespace,
    run_dir: Path,
    subtype: int,
    ratio: float,
    seed: int,
) -> Dict[str, Any]:
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext, NetworkArtifact
    import adapters.dagma as dagma_module
    from adapters.dagma import DAGMANativeAuditAdapter, DAGMANativeAuditConfig

    runner = load_module(root / 'scripts/dagma_native_audit.py', 'fei_v14_dagma_input_runner')
    expr, label_table = runner.load_inputs(args.expression_csv, args.labels_csv)
    X = expr.loc[label_table['subtype'].to_numpy() == subtype].reset_index(drop=True)

    genes = [str(x) for x in X.columns]
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}

    base, _ = normalize_dagma_baseline(
        args.expanded10_registry,
        subtype,
        genes,
    )

    W = np.zeros((len(genes), len(genes)), dtype=float)

    for r in base.itertuples(index=False):
        a = str(r.regulator).upper()
        b = str(r.target).upper()
        if a not in gene_to_idx or b not in gene_to_idx:
            raise KeyError(f"DAGMA baseline gene absent: {a}, {b}")
        W[gene_to_idx[a], gene_to_idx[b]] = float(r.base_edge_score)

    if not is_acyclic_from_matrix(W):
        raise RuntimeError(
            "Reconstructed frozen DAGMA baseline matrix is not acyclic."
        )

    blind = pd.read_parquet(
        run_dir / "candidate_tables_blind" / "dagma.parquet"
    ).copy()

    candidates = pd.DataFrame({
        "regulator": blind["regulator"].astype(str),
        "target": blind["target"].astype(str),
        "candidate_rank": pd.to_numeric(
            blind["candidate_rank"],
            errors="raise",
        ).astype(int),
    })

    cfg, defaults, config_path = dagma_frozen_settings(args)
    formal_baseline_path = dagma_verify_frozen_baseline(args, subtype, base, config_path)
    contract, fingerprint = dagma_runtime_contract(args, run_dir, subtype)
    adapter = DAGMANativeAuditAdapter(cfg)
    # Preserve natural ranks for existing edges. Forced slots remain in the plan.
    ranks = dict(zip(base['regulator'] + '__TO__' + base['target'], base['native_full_rank']))
    for index, row in candidates.iterrows():
        identity = row['regulator'] + '__TO__' + row['target']
        if identity in ranks:
            candidates.at[index, 'candidate_rank'] = int(ranks[identity])
    if candidates[['regulator','target']].duplicated().any():
        raise ValueError('Duplicate blind DAGMA candidates')
    # Labels and baseline-membership columns are not passed to the adapter.
    if not set(candidates['regulator']).union(candidates['target']).issubset(genes):
        raise ValueError('Blind candidates contain out-of-universe genes')

    context = AuditContext(
        run_id=run_dir.name,
        dataset="BRCA",
        subtype=subtype,
        output_dir=output_dir(run_dir, "dagma"),
        cache_dir=shared_cache_dir(
            args.fei_root,
            "dagma",
            seed,
            subtype,
        ),
        random_seed=int(seed) + subtype * 10007 + METHOD_OFFSETS["dagma"],
        bootstrap_repeats=int(defaults["bootstrap"]),
        delete_repeats=int(defaults["delete"]),
        delete_fraction=float(defaults["delete_fraction"]),
        extra_config={
            "false_edge_injection": True,
            "labels_hidden": True,
            "reference_blind": True,
            "baseline_source": str(args.expanded10_registry),
        },
    )

    artifact = NetworkArtifact(
        method="dagma",
        subtype=subtype,
        candidate_edges=base.copy(),
        network_object={
            "W": W,
            "genes": genes,
            "baseline_fit_metadata": {
                "acyclicity_verified": True,
                "source": "reconstructed_from_frozen_expanded10_native_registry",
            },
        },
        metadata={
            "n_samples": int(len(X)),
            "n_genes": int(len(genes)),
            "candidate_edges": int(len(base)),
            "network_variant": "linear_l2",
            "fei_baseline_reused": True,
        },
    )

    adapter.validate_inputs(X, labels=None, context=context)

    # Observability-only DAGMA progress instrumentation.
    # audit_candidates() internally calls the module-level
    # _fit_dagma_matrix once per bootstrap/deletion reconstruction.
    # Wrap that function without changing its arguments or return value,
    # so every expensive reconstruction produces terminal progress.
    n_boot = int(context.bootstrap_repeats)
    n_delete = int(context.delete_repeats)
    total_rebuilds = n_boot + n_delete

    dagma_cache = Path(context.cache_dir)
    dagma_cache.mkdir(parents=True, exist_ok=True)
    progress_log = dagma_cache / "fei_runtime_progress_v1_4.log"
    # The unchanged adapter writes diagnostics here even when build_network was bypassed.
    (dagma_cache / f'subtype_{subtype}' / 'dagma').mkdir(parents=True, exist_ok=True)
    cache_counts = {'fits': 0, 'cache_hits': 0}
    cache_identity = {'adapter': contract['input_sha256']['adapter'],
                      'driver': contract['input_sha256']['driver'],
                      'versions': contract['versions'], 'threads': args.dagma_threads}
    print('[DAGMA CONFIG] ' + json.dumps(cfg.to_dict(), sort_keys=True), flush=True)

    print(
        f"[DAGMA NATIVE] subtype={subtype} ratio={ratio} seed={seed} "
        f"samples={len(X)} candidates={len(candidates)} "
        f"bootstrap={n_boot} deletion={n_delete} "
        f"total_rebuilds={total_rebuilds}",
        flush=True,
    )
    print(
        f"[DAGMA NATIVE] progress_log={progress_log}",
        flush=True,
    )

    original_fit = dagma_module._fit_dagma_matrix
    fit_counter = {"value": 0}

    def _fit_with_progress(expression_arg, config_arg):
        fit_counter["value"] += 1
        idx = int(fit_counter["value"])

        if idx <= n_boot:
            phase = "BOOT"
            phase_idx = idx
            phase_total = n_boot
        else:
            phase = "DELETE"
            phase_idx = idx - n_boot
            phase_total = n_delete

        start = time.perf_counter()
        snap = _runtime_process_snapshot()

        start_line = (
            f"[DAGMA {phase} {phase_idx:02d}/{phase_total:02d}] START "
            f"overall={idx}/{total_rebuilds} "
            f"n_samples={len(expression_arg)} "
            f"pid={snap.get('pid')} threads={snap.get('threads')}"
        )
        print(start_line, flush=True)
        try:
            with progress_log.open("a", encoding="utf-8") as f:
                f.write(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    + start_line
                    + "\n"
                )
        except Exception:
            pass

        try:
            result = dagma_cached_fit(original_fit, expression_arg, config_arg,
                                      dagma_cache, cache_identity, cache_counts)
        except Exception as exc:
            elapsed = time.perf_counter() - start
            fail_line = (
                f"[DAGMA {phase} {phase_idx:02d}/{phase_total:02d}] FAIL "
                f"overall={idx}/{total_rebuilds} "
                f"elapsed={elapsed:.1f}s "
                f"{type(exc).__name__}: {exc}"
            )
            print(fail_line, flush=True)
            try:
                with progress_log.open("a", encoding="utf-8") as f:
                    f.write(
                        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                        + fail_line
                        + "\n"
                    )
            except Exception:
                pass
            raise

        elapsed = time.perf_counter() - start

        # _fit_dagma_matrix currently returns (W, metadata).
        nonzero_edges = None
        try:
            W = np.asarray(result[0])
            nonzero_edges = int(np.count_nonzero(W))
        except Exception:
            pass

        done_line = (
            f"[DAGMA {phase} {phase_idx:02d}/{phase_total:02d}] DONE "
            f"overall={idx}/{total_rebuilds} "
            f"elapsed={elapsed:.1f}s "
            f"nonzero_edges={nonzero_edges}"
        )
        print(done_line, flush=True)
        try:
            with progress_log.open("a", encoding="utf-8") as f:
                f.write(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    + done_line
                    + "\n"
                )
        except Exception:
            pass

        return result

    dagma_module._fit_dagma_matrix = _fit_with_progress

    heartbeat = _ProgressHeartbeat(
        label=(
            f"DAGMA subtype={subtype} ratio={ratio} seed={seed}"
        ),
        interval_sec=30.0,
        log_path=progress_log,
    ).start()

    try:
        from threadpoolctl import threadpool_limits, threadpool_info
        with threadpool_limits(limits=args.dagma_threads):
            pools = threadpool_info()
            print('[DAGMA THREADPOOLS] ' + json.dumps(pools), flush=True)
            if any(p.get('num_threads', 1) > args.dagma_threads for p in pools):
                raise RuntimeError('Could not enforce numerical thread limit')
            audited = adapter.audit_candidates(X, artifact, candidates, context)
        diagnostics = read_json(dagma_cache / f'subtype_{subtype}' / 'dagma/reconstruction_diagnostics.json')
        if (diagnostics['bootstrap_successes'] / n_boot < cfg.min_success_rate
                or diagnostics['delete_successes'] / n_delete < cfg.min_success_rate):
            raise RuntimeError('DAGMA reconstruction success below frozen minimum; completed matrices are cached for retry.')
        audited = dagma_apply_absent_policy(audited)
    except Exception:
        heartbeat.stop(status="FAILED")
        raise
    else:
        heartbeat.stop(status="DONE")
    finally:
        # Never leave the module monkey-patched after this FEI unit.
        dagma_module._fit_dagma_matrix = original_fit

    print(
        f"[DAGMA NATIVE] audit_candidates complete: "
        f"rows={len(audited)} "
        f"rebuild_calls={fit_counter['value']}/{total_rebuilds}",
        flush=True,
    )

    if "method_specific_metrics" in audited.columns:
        audited["method_specific_metrics"] = [
            add_fei_payload_cell(
                v,
                {
                    "false_edge_injection_candidate_mode":
                        "FORCED_POST_CANDIDATE_REPLACEMENT",
                    "injection_label_hidden_during_audit": True,
                    "baseline_matrix_reused_from_frozen_native_registry": True,
                },
            )
            for v in audited["method_specific_metrics"]
        ]

    return finalize_output(
        audited,
        run_dir,
        "dagma",
        subtype,
        ratio,
        seed,
        args,
        extra_manifest={
            "baseline_native_registry": str(args.expanded10_registry),
            "dagma_context_defaults": defaults,
            "baseline_acyclicity_verified": True,
            "frozen_formal_baseline": str(formal_baseline_path),
            "runtime_contract": contract,
            "runtime_fingerprint": fingerprint,
            "rebuild_cache_counts": cache_counts,
            "threadpools_during_audit": pools,
            "baseline_absent_policy": "Not applicable baseline metrics; preserve measured reconstruction support; no forced rejection",
            "fei_absent_primary_evidence": ["selection_rate", "sample_removal_retention"],
        },
    )


# GRNFormer

def recursive_existing_path_values(obj: Any, key_hint: str = "") -> List[Tuple[str, Path]]:
    out = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            hint = f"{key_hint}.{k}" if key_hint else str(k)
            out.extend(recursive_existing_path_values(v, hint))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(recursive_existing_path_values(v, f"{key_hint}[{i}]"))
    elif isinstance(obj, str):
        p = Path(obj)
        if p.exists():
            out.append((key_hint, p.resolve()))

    return out


def resolve_grnformer_tf_file(args: argparse.Namespace) -> Path:
    if args.grnformer_tf_file is not None:
        p = args.grnformer_tf_file.resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    manifest_candidates = [
        args.root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "12_grnformer_native_audit_v1_0"
        / "run_manifest.json",
        args.grnformer_step90_dir / "run_manifest.json",
    ]

    hits = []

    for mp in manifest_candidates:
        if not mp.exists():
            continue

        try:
            obj = read_json(mp)
        except Exception:
            continue

        for key, p in recursive_existing_path_values(obj):
            if "tf" in key.lower() and p.is_file():
                hits.append(p)

    hits = list(dict.fromkeys(hits))

    if len(hits) == 1:
        return hits[0]

    # Conservative local search fallback.
    for pattern in ["*tf*.txt", "*TF*.txt", "*transcription*factor*.txt"]:
        for p in args.root.rglob(pattern):
            if p.is_file() and "runs" not in p.parts:
                hits.append(p.resolve())

    hits = list(dict.fromkeys(hits))

    if len(hits) == 1:
        return hits[0]

    raise RuntimeError(
        "Could not uniquely resolve GRNFormer TF file. "
        "Pass --grnformer_tf_file explicitly. "
        f"Candidates={hits[:20]}"
    )


def run_grnformer(
    args: argparse.Namespace,
    run_dir: Path,
    subtype: int,
    ratio: float,
    seed: int,
) -> Dict[str, Any]:
    root = args.root.resolve()
    adapter_dir = root / "adapters"
    bridge_dir = root / "bridge"

    for p in [root, adapter_dir, bridge_dir]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import grnformer_native

    blind = pd.read_parquet(
        run_dir / "candidate_tables_blind" / "grnformer.parquet"
    ).copy()

    keys = blind["skeleton_key"].astype(str).tolist()
    slot_map = dict(
        zip(
            blind["skeleton_key"].astype(str),
            pd.to_numeric(
                blind["candidate_rank"],
                errors="raise",
            ).astype(int),
        )
    )

    original_extract = grnformer_native.GRNFormerAdapter.extract_candidates

    def forced_extract(self, artifact, top_n_skeletons):
        sk = artifact["skeletons"].copy()
        lookup = sk.set_index("skeleton_key", drop=False)

        missing = [k for k in keys if k not in lookup.index]
        if missing:
            raise RuntimeError(
                f"GRNFormer forced candidates absent from scored universe: "
                f"{missing[:10]}"
            )

        selected = lookup.loc[keys].copy()
        if isinstance(selected, pd.Series):
            selected = selected.to_frame().T

        selected["candidate_rank"] = [
            slot_map[str(k)]
            for k in selected["skeleton_key"]
        ]
        selected["forced_candidate_slot"] = selected["candidate_rank"]
        selected["false_edge_injection_candidate_mode"] = (
            "FORCED_POST_CANDIDATE_REPLACEMENT"
        )
        selected = selected.sort_values(
            ["candidate_rank", "skeleton_key"],
            kind="mergesort",
        ).reset_index(drop=True)

        boundary = float(
            sk.sort_values(
                ["skeleton_score", "skeleton_key"],
                ascending=[False, True],
                kind="mergesort",
            ).iloc[int(top_n_skeletons) - 1]["skeleton_score"]
        )

        selected["audit_candidate_target_n"] = int(top_n_skeletons)
        selected["audit_boundary_score"] = boundary
        selected["boundary_ties_inclusive"] = False

        return selected, boundary

    grnformer_native.GRNFormerAdapter.extract_candidates = forced_extract

    runner_path = root / "scripts" / "grnformer_native_audit.py"
    runner = load_module(
        runner_path,
        "fei_grnformer_runner_v1",
    )

    tf_file = resolve_grnformer_tf_file(args)

    out = output_dir(run_dir, "grnformer")
    out.mkdir(parents=True, exist_ok=True)

    work = shared_cache_dir(
        args.fei_root,
        "grnformer",
        seed,
        subtype,
    ).parent

    argv = [
        str(runner_path),
        "--root", str(root),
        "--expression_csv", str(args.expression_csv),
        "--labels_csv", str(args.labels_csv),
        "--tf_file", str(tf_file),
        "--step90_dir", str(args.grnformer_step90_dir),
        "--subtypes", str(subtype),
        "--audit_top_n", "300",
        "--benchmark_k", "30",
        "--base_seed", str(seed),
        "--cuda_visible_devices", str(args.cuda_index),
        "--work_dir", str(work),
        "--publish_dir", str(out),
    ]

    if args.grnformer_repo is not None:
        argv += ["--grnformer_repo", str(args.grnformer_repo)]

    if args.grnformer_checkpoint is not None:
        argv += ["--checkpoint", str(args.grnformer_checkpoint)]

    old_argv = sys.argv[:]

    try:
        sys.argv = argv
        runner.main()
    finally:
        sys.argv = old_argv
        grnformer_native.GRNFormerAdapter.extract_candidates = original_extract

    audited_path = out / OUTPUT_FILES["audited"]
    if not audited_path.exists():
        raise FileNotFoundError(audited_path)

    audited = pd.read_parquet(audited_path)

    if "method_specific_metrics" in audited.columns:
        audited["method_specific_metrics"] = [
            add_fei_payload_cell(
                v,
                {
                    "false_edge_injection_candidate_mode":
                        "FORCED_POST_CANDIDATE_REPLACEMENT",
                    "injection_label_hidden_during_audit": True,
                },
            )
            for v in audited["method_specific_metrics"]
        ]

    return finalize_output(
        audited,
        run_dir,
        "grnformer",
        subtype,
        ratio,
        seed,
        args,
        extra_manifest={
            "tf_file": str(tf_file),
            "step90_dir": str(args.grnformer_step90_dir),
            "shared_work_dir": str(work),
        },
        extra_summary=[
            "GRNFormer full-fit scores are reused from the frozen Step90 "
            "artifact; forced candidates are audited against natural "
            "Top-300 reselection in bootstrap/deletion rebuilds.",
        ],
    )


# RegDiffusion

def required_module_constant(module: Any, name: str) -> Any:
    if not hasattr(module, name):
        raise AttributeError(
            f"{module.__name__} missing required constant: {name}"
        )
    return getattr(module, name)


def run_regdiffusion(
    args: argparse.Namespace,
    run_dir: Path,
    subtype: int,
    ratio: float,
    seed: int,
) -> Dict[str, Any]:
    root = args.root.resolve()
    runner_path = root / "scripts" / "regdiffusion_native_audit.py"
    mod = load_module(runner_path, "fei_regdiffusion_runner_v1")

    expr = mod.read_expression(args.expression_csv)
    labels = mod.read_labels(args.labels_csv)

    genes = expr.columns.to_numpy(dtype=str)
    X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
    n = len(X)

    base = pd.read_parquet(
        run_dir / "candidate_tables_blind" / "regdiffusion.parquet"
    ).copy()

    n_boot = int(required_module_constant(mod, "N_BOOT"))
    n_delete = int(required_module_constant(mod, "N_DELETE"))
    delete_frac = float(required_module_constant(mod, "DELETE_FRAC"))
    min_success_rate = float(required_module_constant(mod, "MIN_SUCCESS_RATE"))
    small_threshold = int(required_module_constant(mod, "SMALL_SUBTYPE_THRESHOLD"))

    rd = mod.import_regdiffusion(args.regdiffusion_repo)

    cache = shared_cache_dir(
        args.fei_root,
        "regdiffusion",
        seed,
        subtype,
    )
    cache.mkdir(parents=True, exist_ok=True)

    replicate_records = []
    candidate_records = []
    error_records = []

    print(
        f"[RegDiffusion] subtype={subtype} ratio={ratio} seed={seed} "
        f"bootstrap={n_boot} deletion={n_delete}",
        flush=True,
    )

    for r in range(n_boot):
        sample_seed = int(seed + subtype * 100000 + 1000 + r)
        model_seed = int(seed + subtype * 100000 + 11000 + r)
        rng = np.random.default_rng(sample_seed)
        idx = rng.integers(0, n, size=n, endpoint=False)
        Xr = X[idx]

        cache_path = cache / "bootstrap" / f"b{r:03d}.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        try:
            if cache_path.exists():
                sk = pd.read_parquet(cache_path)
                reused = True
            else:
                _, sk = mod.fit_regdiffusion(
                    rd,
                    Xr,
                    genes,
                    args.device,
                    model_seed,
                )
                sk.to_parquet(cache_path, index=False)
                reused = False

            rec, meta = mod.summarize_rebuild(
                base,
                sk,
                "bootstrap",
                r,
                model_seed,
            )
            candidate_records.append(rec)
            replicate_records.append({
                **meta,
                "sample_seed": sample_seed,
                "runtime_sec": float(time.perf_counter() - t0),
                "success": True,
                "cache_reused": reused,
                "error": None,
            })
            print(f"  [BOOT {r+1:02d}/{n_boot}] OK reused={reused}", flush=True)
        except Exception as exc:
            replicate_records.append({
                "replicate_type": "bootstrap",
                "replicate_index": r,
                "model_seed": model_seed,
                "sample_seed": sample_seed,
                "runtime_sec": float(time.perf_counter() - t0),
                "success": False,
                "cache_reused": False,
                "error": repr(exc),
            })
            error_records.append({
                "phase": "bootstrap",
                "replicate": r,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            })
            print(f"  [BOOT {r+1:02d}/{n_boot}] FAIL {exc!r}", flush=True)

    n_remove = max(1, int(round(n * delete_frac)))
    n_keep = n - n_remove

    for r in range(n_delete):
        sample_seed = int(seed + subtype * 100000 + 21000 + r)
        model_seed = int(seed + subtype * 100000 + 31000 + r)
        rng = np.random.default_rng(sample_seed)
        remove = np.sort(rng.choice(n, size=n_remove, replace=False))
        keep_mask = np.ones(n, dtype=bool)
        keep_mask[remove] = False
        Xr = X[keep_mask]

        cache_path = cache / "deletion" / f"d{r:03d}.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        try:
            if cache_path.exists():
                sk = pd.read_parquet(cache_path)
                reused = True
            else:
                _, sk = mod.fit_regdiffusion(
                    rd,
                    Xr,
                    genes,
                    args.device,
                    model_seed,
                )
                sk.to_parquet(cache_path, index=False)
                reused = False

            rec, meta = mod.summarize_rebuild(
                base,
                sk,
                "deletion",
                r,
                model_seed,
            )
            candidate_records.append(rec)
            replicate_records.append({
                **meta,
                "sample_seed": sample_seed,
                "runtime_sec": float(time.perf_counter() - t0),
                "success": True,
                "cache_reused": reused,
                "error": None,
            })
            print(f"  [DEL {r+1:02d}/{n_delete}] OK reused={reused}", flush=True)
        except Exception as exc:
            replicate_records.append({
                "replicate_type": "deletion",
                "replicate_index": r,
                "model_seed": model_seed,
                "sample_seed": sample_seed,
                "runtime_sec": float(time.perf_counter() - t0),
                "success": False,
                "cache_reused": False,
                "error": repr(exc),
            })
            error_records.append({
                "phase": "deletion",
                "replicate": r,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            })
            print(f"  [DEL {r+1:02d}/{n_delete}] FAIL {exc!r}", flush=True)

    reps = pd.DataFrame(replicate_records)

    boot_success = int(
        ((reps["replicate_type"] == "bootstrap") & reps["success"]).sum()
    )
    del_success = int(
        ((reps["replicate_type"] == "deletion") & reps["success"]).sum()
    )
    boot_success_rate = boot_success / n_boot
    del_success_rate = del_success / n_delete
    subtype_success_ok = (
        boot_success_rate >= min_success_rate
        and del_success_rate >= min_success_rate
    )

    if candidate_records:
        long = pd.concat(candidate_records, ignore_index=True)
    else:
        long = pd.DataFrame()

    rows = []

    for r in base.itertuples(index=False):
        key = str(r.skeleton_key)
        q = long.loc[long["skeleton_key"] == key].copy()

        qb = q.loc[q["replicate_type"] == "bootstrap"]
        qd = q.loc[q["replicate_type"] == "deletion"]

        boot_support = float(qb["selected_top300"].mean()) if len(qb) else 0.0
        del_support = float(qd["selected_top300"].mean()) if len(qd) else 0.0

        selected = q.loc[q["selected_top300"]]
        direction_consistency = (
            float(selected["same_direction_as_base"].mean())
            if len(selected)
            else 0.0
        )

        all_ranks = pd.to_numeric(q["rebuild_rank"], errors="coerce")
        selected_ranks = pd.to_numeric(
            selected["rebuild_rank"],
            errors="coerce",
        )

        gene_a = (
            str(r.gene_a)
            if hasattr(r, "gene_a")
            else str(r.skeleton_key).split("--")[0]
        )
        gene_b = (
            str(r.gene_b)
            if hasattr(r, "gene_b")
            else str(r.skeleton_key).split("--")[1]
        )

        rows.append({
            "method": "regdiffusion",
            "method_family": "diffusion_grn",
            "subtype": subtype,
            "n_samples": n,
            "small_subtype_flag": bool(n < small_threshold),
            "skeleton_key": key,
            "gene_a": gene_a,
            "gene_b": gene_b,
            "base_source": str(r.source),
            "base_target": str(r.target),
            "base_weight": float(r.weight) if hasattr(r, "weight") else np.nan,
            "base_abs_weight": float(r.abs_weight),
            "candidate_rank": int(r.candidate_rank),
            "native_full_rank": (
                float(r.native_full_rank)
                if hasattr(r, "native_full_rank")
                and pd.notna(r.native_full_rank)
                else np.nan
            ),
            "bootstrap_support": boot_support,
            "deletion_support": del_support,
            "direction_consistency": direction_consistency,
            "rebuild_rank_median_all": (
                float(all_ranks.median()) if len(all_ranks) else np.nan
            ),
            "rebuild_rank_iqr_all": (
                float(all_ranks.quantile(0.75) - all_ranks.quantile(0.25))
                if len(all_ranks)
                else np.nan
            ),
            "rebuild_rank_median_when_selected": (
                float(selected_ranks.median())
                if len(selected_ranks)
                else np.nan
            ),
            "selected_rebuild_count": int(len(selected)),
            "successful_rebuild_count": int(len(q)),
            "bootstrap_success_rate": float(boot_success_rate),
            "deletion_success_rate": float(del_success_rate),
            "audit_success_rate": float(
                (boot_success + del_success) / (n_boot + n_delete)
            ),
            "biological_sign_interpretation": False,
            "native_status": None,
        })

    audited = pd.DataFrame(rows)
    audited["native_status"] = [
        mod.status_for_row(r, subtype_success_ok)
        for r in audited.itertuples(index=False)
    ]

    return finalize_output(
        audited,
        run_dir,
        "regdiffusion",
        subtype,
        ratio,
        seed,
        args,
        extra_manifest={
            "repo": str(args.regdiffusion_repo),
            "shared_rebuild_cache": str(cache),
            "bootstrap_repeats": n_boot,
            "deletion_repeats": n_delete,
            "delete_fraction": delete_frac,
            "bootstrap_success_rate": boot_success_rate,
            "deletion_success_rate": del_success_rate,
            "rebuild_errors": error_records,
        },
    )


# GIRAFFE

def run_giraffe(
    args: argparse.Namespace,
    run_dir: Path,
    subtype: int,
    ratio: float,
    seed: int,
) -> Dict[str, Any]:
    root = args.root.resolve()
    runner_path = root / "scripts" / "giraffe_native_audit.py"
    mod = load_module(runner_path, "fei_giraffe_runner_v1")

    sys.path.insert(0, str(args.giraffe_repo.resolve()))
    from giraffe import Giraffe

    expr = mod.read_expression(args.expression_csv)
    labels = mod.read_labels(args.labels_csv)
    motif_df = mod.read_matrix(
        args.giraffe_prior_dir / "giraffe_brca102_motif_prior.csv"
    )
    ppi_df = mod.read_matrix(
        args.giraffe_prior_dir / "giraffe_brca102_ppi_prior.csv"
    )

    genes = list(expr.columns)
    motif_df = motif_df.loc[genes]
    tfs = list(motif_df.columns)
    ppi_df = ppi_df.loc[tfs, tfs]

    motif = motif_df.to_numpy(float)
    ppi = ppi_df.to_numpy(float)

    X = expr.loc[labels == subtype, genes].to_numpy(float).T
    n = X.shape[1]

    base = pd.read_parquet(
        run_dir / "candidate_tables_blind" / "giraffe.parquet"
    ).copy()

    # Current formal helper expects normalized endpoint schema.
    base = mod.normalize_formal_topk_schema(base, subtype)

    n_boot = int(required_module_constant(mod, "BOOTSTRAP_REPEATS"))
    n_delete = int(required_module_constant(mod, "DELETE_REPEATS"))
    delete_fraction = float(required_module_constant(mod, "DELETE_FRACTION"))
    min_success_rate = float(required_module_constant(mod, "MIN_SUCCESS_RATE"))
    small_threshold = int(required_module_constant(mod, "SMALL_SUBTYPE_THRESHOLD"))

    cache = shared_cache_dir(
        args.fei_root,
        "giraffe",
        seed,
        subtype,
    )
    cache.mkdir(parents=True, exist_ok=True)

    boot_records = []
    boot_fail = 0

    for b in range(n_boot):
        sample_seed = int(seed + subtype * 100000 + b)
        rng = np.random.default_rng(sample_seed)
        idx = rng.integers(0, n, size=n)
        model_seed = int(seed + 1000000 + subtype * 10000 + b)

        cp = cache / "bootstrap" / f"b{b:03d}.parquet"
        cp.parent.mkdir(parents=True, exist_ok=True)

        try:
            if cp.exists():
                table = pd.read_parquet(cp)
                reused = True
            else:
                R, _ = mod.fit_giraffe(
                    Giraffe,
                    X[:, idx],
                    motif.copy(),
                    ppi.copy(),
                    model_seed,
                )
                table = mod.skeleton_table(R, genes, tfs, motif)
                table.to_parquet(cp, index=False)
                reused = False

            boot_records.append(mod.rebuild_record(table))
            print(
                f"[GIRAFFE BOOT] subtype={subtype} {b+1}/{n_boot} reused={reused}",
                flush=True,
            )
        except Exception as exc:
            boot_fail += 1
            print(
                f"[GIRAFFE BOOT FAIL] subtype={subtype} b={b}: {exc}",
                flush=True,
            )

    keep_n = max(2, int(round(n * (1.0 - delete_fraction))))
    delete_records = []
    delete_fail = 0

    for d in range(n_delete):
        sample_seed = int(seed + 200000 + subtype * 100000 + d)
        rng = np.random.default_rng(sample_seed)
        idx = np.sort(rng.choice(n, size=keep_n, replace=False))
        model_seed = int(seed + 2000000 + subtype * 10000 + d)

        cp = cache / "deletion" / f"d{d:03d}.parquet"
        cp.parent.mkdir(parents=True, exist_ok=True)

        try:
            if cp.exists():
                table = pd.read_parquet(cp)
                reused = True
            else:
                R, _ = mod.fit_giraffe(
                    Giraffe,
                    X[:, idx],
                    motif.copy(),
                    ppi.copy(),
                    model_seed,
                )
                table = mod.skeleton_table(R, genes, tfs, motif)
                table.to_parquet(cp, index=False)
                reused = False

            delete_records.append(mod.rebuild_record(table))
            print(
                f"[GIRAFFE DEL] subtype={subtype} {d+1}/{n_delete} reused={reused}",
                flush=True,
            )
        except Exception as exc:
            delete_fail += 1
            print(
                f"[GIRAFFE DEL FAIL] subtype={subtype} d={d}: {exc}",
                flush=True,
            )

    boot_success_rate = len(boot_records) / n_boot
    delete_success_rate = len(delete_records) / n_delete
    subtype_ok = (
        boot_success_rate >= min_success_rate
        and delete_success_rate >= min_success_rate
    )

    edge_rows = []

    for r in base.itertuples(index=False):
        key = str(r.skeleton_key)
        base_source = str(r.source)
        base_target = str(r.target)
        base_sign = int(r.sign)
        base_weight = float(r.weight)
        base_abs = abs(base_weight)
        direct_prior = bool(r.direct_motif_prior_support)

        boot_top = []
        del_top = []
        dir_same = []
        sign_same = []
        abs_ratios = []
        rank_values = []

        for rec in boot_records + delete_records:
            rr = rec.get(key)
            if rr is None:
                continue
            dir_same.append(
                int(
                    rr["source"] == base_source
                    and rr["target"] == base_target
                )
            )
            sign_same.append(int(rr["sign"] == base_sign))
            if base_abs > 1e-12:
                abs_ratios.append(rr["abs_weight"] / base_abs)
            rank_values.append(rr["rank"])

        for rec in boot_records:
            rr = rec.get(key)
            boot_top.append(int(rr is not None and rr["in_topk"]))

        for rec in delete_records:
            rr = rec.get(key)
            del_top.append(int(rr is not None and rr["in_topk"]))

        boot_support = mod.safe_mean(boot_top)
        delete_support = mod.safe_mean(del_top)
        direction_consistency = mod.safe_mean(dir_same)
        sign_consistency = mod.safe_mean(sign_same)

        status = mod.classify_native(
            boot_support,
            delete_support,
            sign_consistency,
            direction_consistency,
            subtype_ok,
        )

        edge_rows.append({
            "method": "giraffe",
            "method_family": "biologically_informed_matrix_factorization",
            "subtype": subtype,
            "n_samples": n,
            "small_subtype": bool(n < small_threshold),
            "gene_a": str(r.gene_a),
            "gene_b": str(r.gene_b),
            "source": base_source,
            "target": base_target,
            "skeleton_key": key,
            "candidate_rank": int(r.candidate_rank),
            "native_full_rank": (
                float(r.native_full_rank)
                if hasattr(r, "native_full_rank")
                and pd.notna(r.native_full_rank)
                else np.nan
            ),
            "base_edge_score": base_abs,
            "base_weight": base_weight,
            "base_sign": base_sign,
            "direct_motif_prior_support": direct_prior,
            "bootstrap_support": boot_support,
            "sample_deletion_support": delete_support,
            "direction_consistency": direction_consistency,
            "sign_consistency": sign_consistency,
            "rebuild_abs_weight_ratio_median": mod.safe_median(abs_ratios),
            "rebuild_rank_median": mod.safe_median(rank_values),
            "bootstrap_success_rate": boot_success_rate,
            "deletion_success_rate": delete_success_rate,
            "necessity_score": np.nan,
            "edge_sufficiency_score": np.nan,
            "necessity_evidence_status": "NOT_APPLICABLE_METHOD_SPECIFIC",
            "native_evidence_mode":
                "EXTERNAL_PRIOR_CONDITIONED_SAMPLE_STABILITY",
            "native_status": status,
            "warning_flags": mod.warning_flags(
                boot_support,
                sign_consistency,
                direct_prior,
            ),
            "information_condition":
                "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
            "independent_evidence_eligibility":
                "CONDITIONAL_EXTERNAL_PRIOR",
            "graph_context_family_vote_eligibility":
                "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
            "prior_context":
                "DIRECT_MOTIF_SEEDED"
                if direct_prior
                else "NOT_DIRECT_MOTIF_SEEDED",
        })

    audited = pd.DataFrame(edge_rows)

    return finalize_output(
        audited,
        run_dir,
        "giraffe",
        subtype,
        ratio,
        seed,
        args,
        extra_manifest={
            "giraffe_repo": str(args.giraffe_repo),
            "prior_dir": str(args.giraffe_prior_dir),
            "formal_dir": str(args.giraffe_formal_dir),
            "shared_rebuild_cache": str(cache),
            "bootstrap_repeats": n_boot,
            "deletion_repeats": n_delete,
            "deletion_fraction": delete_fraction,
            "bootstrap_success_rate": boot_success_rate,
            "deletion_success_rate": delete_success_rate,
            "bootstrap_failures": boot_fail,
            "deletion_failures": delete_fail,
            "external_prior_conditioned": True,
        },
    )


# Execution dispatch

def run_one(args: argparse.Namespace) -> Dict[str, Any]:
    method = args.method.lower()
    subtype = int(args.subtype)
    ratio = float(args.ratio)
    seed = int(args.seed)

    if method not in METHODS:
        raise ValueError(f"Unsupported method: {method}")
    if ratio not in RATIOS:
        raise ValueError(f"Ratio must be one of {RATIOS}")
    if seed not in SEEDS:
        raise ValueError(f"Seed must be one of {SEEDS}")
    if subtype not in SUBTYPES:
        raise ValueError(f"Subtype must be one of {SUBTYPES}")

    run = run_dir_for(args.fei_root, ratio, seed, subtype)

    blind = run / "candidate_tables_blind" / f"{method}.parquet"
    labeled = run / "candidate_tables_labeled" / f"{method}.parquet"

    if not blind.exists() or not labeled.exists():
        raise FileNotFoundError(
            f"Expanded4 plan missing for {method}: {blind} / {labeled}. "
            "Run `plan-all` first."
        )

    print("=" * 100)
    print(
        f"[RUN] method={method} ratio={ratio} seed={seed} subtype={subtype}"
    )
    print(f"[DIR] {run}")
    print("=" * 100)

    if method == "dagma":
        return dagma_run_guarded(args, run, subtype, ratio, seed)
    if method == "grnformer":
        return run_grnformer(args, run, subtype, ratio, seed)
    if method == "regdiffusion":
        return run_regdiffusion(args, run, subtype, ratio, seed)
    if method == "giraffe":
        return run_giraffe(args, run, subtype, ratio, seed)

    raise ValueError(method)


def completed_unit(
    run: Path,
    method: str,
) -> bool:
    p = output_dir(run, method) / OUTPUT_FILES["validation"]
    if not p.exists():
        return False
    try:
        return read_json(p).get("status") == "PASSED"
    except Exception:
        return False


def subprocess_base_args(args: argparse.Namespace) -> List[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run-one",
        "--root", str(args.root),
        "--fei-root", str(args.fei_root),
        "--expression-csv", str(args.expression_csv),
        "--labels-csv", str(args.labels_csv),
        "--expanded10-registry", str(args.expanded10_registry),
        "--grnformer-step90-dir", str(args.grnformer_step90_dir),
        "--regdiffusion-fullfit-dir", str(args.regdiffusion_fullfit_dir),
        "--giraffe-prior-dir", str(args.giraffe_prior_dir),
        "--giraffe-formal-dir", str(args.giraffe_formal_dir),
        "--regdiffusion-repo", str(args.regdiffusion_repo),
        "--giraffe-repo", str(args.giraffe_repo),
        "--device", str(args.device),
        "--cuda-index", str(args.cuda_index),
        "--dagma-threads", str(args.dagma_threads),
    ]

    if args.dagma_step75_config is not None:
        cmd += ['--dagma-step75-config', str(args.dagma_step75_config)]
    if args.archive_incompatible_dagma:
        cmd += ['--archive-incompatible-dagma']
    if args.grnformer_tf_file is not None:
        cmd += ["--grnformer-tf-file", str(args.grnformer_tf_file)]
    if args.grnformer_repo is not None:
        cmd += ["--grnformer-repo", str(args.grnformer_repo)]
    if args.grnformer_checkpoint is not None:
        cmd += ["--grnformer-checkpoint", str(args.grnformer_checkpoint)]

    return cmd


def smoke(args: argparse.Namespace) -> None:
    methods = [m.lower() for m in args.methods]
    rows = []

    for method in methods:
        cmd = subprocess_base_args(args)
        cmd += [
            "--method", method,
            "--ratio", str(args.ratio),
            "--seed", str(args.seed),
            "--subtype", str(args.subtype),
        ]

        print("[SMOKE CMD]", " ".join(cmd), flush=True)
        t0 = time.time()
        cp = subprocess.run(cmd)
        rows.append({
            "method": method,
            "ratio": args.ratio,
            "seed": args.seed,
            "subtype": args.subtype,
            "returncode": cp.returncode,
            "runtime_sec": time.time() - t0,
        })

        if cp.returncode != 0 and args.fail_fast:
            break

    qc = pd.DataFrame(rows)
    out = (
        args.fei_root
        / "_framework_validity_qc"
        / "09_expanded4_fei_smoke_v1"
    )
    out.mkdir(parents=True, exist_ok=True)
    qc.to_csv(out / "smoke_status_v1.csv", index=False)

    if (qc["returncode"] != 0).any():
        raise RuntimeError("Expanded4 FEI smoke contains failures.")

    print("[PASS] Expanded4 FEI smoke passed.")


def batch(args: argparse.Namespace) -> None:
    methods = [m.lower() for m in args.methods]
    rows = []

    # Method -> seed -> subtype -> ratio maximizes reuse of shared rebuild cache.
    for method in methods:
        for seed in SEEDS:
            for subtype in SUBTYPES:
                for ratio in RATIOS:
                    run = run_dir_for(
                        args.fei_root,
                        ratio,
                        seed,
                        subtype,
                    )

                    complete = (dagma_current_output(args, run, subtype, ratio, seed)
                                if method == 'dagma' else completed_unit(run, method)) if args.resume else False
                    if complete:
                        print(
                            f"[SKIP] {method} ratio={ratio} "
                            f"seed={seed} subtype={subtype}"
                        )
                        rows.append({
                            "method": method,
                            "ratio": ratio,
                            "seed": seed,
                            "subtype": subtype,
                            "status": "SKIPPED_COMPLETE",
                            "returncode": 0,
                            "runtime_sec": 0.0,
                        })
                        continue

                    cmd = subprocess_base_args(args)
                    cmd += [
                        "--method", method,
                        "--ratio", str(ratio),
                        "--seed", str(seed),
                        "--subtype", str(subtype),
                    ]

                    print("[BATCH CMD]", " ".join(cmd), flush=True)
                    t0 = time.time()
                    cp = subprocess.run(cmd)

                    row = {
                        "method": method,
                        "ratio": ratio,
                        "seed": seed,
                        "subtype": subtype,
                        "status": (
                            "PASSED"
                            if cp.returncode == 0
                            else "FAILED"
                        ),
                        "returncode": cp.returncode,
                        "runtime_sec": time.time() - t0,
                    }
                    rows.append(row)

                    qc = pd.DataFrame(rows)
                    out = (
                        args.fei_root
                        / "_framework_validity_qc"
                        / "10_expanded4_fei_batch_v1"
                    )
                    out.mkdir(parents=True, exist_ok=True)
                    qc.to_csv(
                        out / "batch_status_v1.csv",
                        index=False,
                    )

                    if cp.returncode != 0 and args.fail_fast:
                        raise RuntimeError(
                            f"Batch failed: {row}"
                        )

    qc = pd.DataFrame(rows)
    failures = qc[qc["returncode"] != 0]

    if len(failures):
        raise RuntimeError(
            f"Expanded4 FEI batch has {len(failures)} failures."
        )

    print("[PASS] Expanded4 FEI batch completed.")


def validate_all(args: argparse.Namespace) -> None:
    rows = []

    for method in METHODS:
        for ratio in RATIOS:
            for seed in SEEDS:
                for subtype in SUBTYPES:
                    run = run_dir_for(
                        args.fei_root,
                        ratio,
                        seed,
                        subtype,
                    )

                    report = validate_method_output(
                        run,
                        method,
                        subtype,
                        ratio,
                        seed,
                    )
                    if method == 'dagma' and report['status'] == 'PASSED':
                        if not dagma_current_output(args, run, subtype, ratio, seed):
                            report['status'] = 'FAILED'
                            report['errors'].append('DAGMA v1.4 contract/output hash mismatch')
                            write_json(report, output_dir(run, method) / OUTPUT_FILES['validation'])
                    rows.append(report)

    df = pd.DataFrame(rows)
    out = (
        args.fei_root
        / "_framework_validity_qc"
        / "11_expanded4_fei_validation_v1"
    )
    out.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        out / "expanded4_fei_validation_matrix_v1.csv",
        index=False,
    )

    pass_count = int((df["status"] == "PASSED").sum())
    expected = len(METHODS) * len(RATIOS) * len(SEEDS) * len(SUBTYPES)

    summary = [
        "# Expanded4 FEI Validation v1",
        "",
        f"- PASS: **{pass_count}/{expected}**",
        f"- Expected method-level units: **{expected}**",
    ]

    (out / "summary.md").write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    if pass_count != expected:
        raise RuntimeError(
            f"Expanded4 FEI validation incomplete: {pass_count}/{expected}"
        )

    print(f"[PASS] Expanded4 FEI validation {pass_count}/{expected}")


# CLI

def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument('--dagma-step75-config', type=Path, default=None)
    p.add_argument('--dagma-threads', type=int, default=4)
    p.add_argument('--archive-incompatible-dagma', action='store_true')
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--fei-root", type=Path, default=DEFAULT_FEI_ROOT)
    p.add_argument("--expression-csv", type=Path, default=DEFAULT_EXPRESSION)
    p.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS)

    p.add_argument(
        "--expanded10-registry",
        type=Path,
        default=DEFAULT_EXPANDED10_REGISTRY,
    )
    p.add_argument(
        "--grnformer-step90-dir",
        type=Path,
        default=DEFAULT_GRNFORMER_STEP90,
    )
    p.add_argument(
        "--regdiffusion-fullfit-dir",
        type=Path,
        default=DEFAULT_REGDIFFUSION_FULLFIT,
    )
    p.add_argument(
        "--giraffe-prior-dir",
        type=Path,
        default=DEFAULT_GIRAFFE_PRIOR,
    )
    p.add_argument(
        "--giraffe-formal-dir",
        type=Path,
        default=DEFAULT_GIRAFFE_FORMAL,
    )

    p.add_argument(
        "--grnformer-repo",
        type=Path,
        default=DEFAULT_GRNFORMER_REPO,
    )
    p.add_argument(
        "--grnformer-checkpoint",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--grnformer-tf-file",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--regdiffusion-repo",
        type=Path,
        default=DEFAULT_REGDIFFUSION_REPO,
    )
    p.add_argument(
        "--giraffe-repo",
        type=Path,
        default=DEFAULT_GIRAFFE_REPO,
    )

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cuda-index", default="0")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Expanded4 BRCA false-edge injection driver v1.0"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser('dagma-preflight')
    add_common_args(p)

    p = sub.add_parser("plan-all")
    add_common_args(p)
    p.add_argument(
        "--sampling-policy",
        choices=["auto", "nested", "independent"],
        default="auto",
    )
    p.add_argument("--overwrite-plan", action="store_true")

    p = sub.add_parser("run-one")
    add_common_args(p)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--ratio", required=True, type=float)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--subtype", required=True, type=int)

    p = sub.add_parser("smoke")
    add_common_args(p)
    p.add_argument(
        "--methods",
        nargs="+",
        default=METHODS,
        choices=METHODS,
    )
    p.add_argument("--ratio", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=20260729)
    p.add_argument("--subtype", type=int, default=0)
    p.add_argument("--fail-fast", action="store_true")

    p = sub.add_parser("batch")
    add_common_args(p)
    p.add_argument(
        "--methods",
        nargs="+",
        default=METHODS,
        choices=METHODS,
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fail-fast", action="store_true")

    p = sub.add_parser("validate-all")
    add_common_args(p)

    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    # Normalize path args.
    path_fields = [
        "root",
        "fei_root",
        "expression_csv",
        "labels_csv",
        "expanded10_registry",
        "grnformer_step90_dir",
        "regdiffusion_fullfit_dir",
        "giraffe_prior_dir",
        "giraffe_formal_dir",
        "grnformer_repo",
        "regdiffusion_repo",
        "giraffe_repo",
    ]

    for field in path_fields:
        if hasattr(args, field):
            value = getattr(args, field)
            if value is not None:
                setattr(args, field, Path(value).resolve())

    if getattr(args, "grnformer_checkpoint", None) is not None:
        args.grnformer_checkpoint = args.grnformer_checkpoint.resolve()
    if getattr(args, "grnformer_tf_file", None) is not None:
        args.grnformer_tf_file = args.grnformer_tf_file.resolve()

    if str(args.root) not in sys.path:
        sys.path.insert(0, str(args.root))
    if args.command == 'dagma-preflight':
        dagma_preflight(args)
    elif args.command == "plan-all":
        plan_all(args)
    elif args.command == "run-one":
        run_one(args)
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "batch":
        batch(args)
    elif args.command == "validate-all":
        validate_all(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
