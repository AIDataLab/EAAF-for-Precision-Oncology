#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

from eaaf_release_paths import project_root, relocate_manifest_paths
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = project_root()
FEI_ROOT = ROOT / "runs/BRCA_results/validation/false_edge_injection"
EXPRESSION = ROOT / "network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"
LABELS = ROOT / "network_inputs/BRCA/tree_grn/BRCA_sample_labels.csv"
EXPANDED10_REGISTRY = (
    ROOT / "runs/BRCA_results_expanded_v1/28_expanded10_native_registry_v1_0/"
    "unified_native_edges_expanded10_v1_0.parquet"
)

METHODS4 = ("dagma", "grnformer", "regdiffusion", "giraffe")
BASE6 = ("pearson", "spearman", "wgcna", "genie3", "grnboost2", "gesubnet")
METHODS10 = BASE6 + METHODS4
RATIOS = (5.0, 10.0, 20.0)
SEEDS = (20260729, 20260730, 20260731, 20260801, 20260802)
SUBTYPES = (0, 1, 2, 3, 4)

METHOD_FAMILY = {
    "pearson": "association",
    "spearman": "association",
    "wgcna": "module_topology",
    "genie3": "predictive_grn",
    "grnboost2": "predictive_grn",
    "gesubnet": "model_structural",
    "dagma": "causal_dag",
    "grnformer": "pretrained_gnn_grn",
    "regdiffusion": "diffusion_grn",
    "giraffe": "biologically_informed_matrix_factorization",
}

METHOD_OFFSETS = {
    "dagma": 110003,
    "grnformer": 220009,
    "regdiffusion": 330017,
    "giraffe": 440023,
}

POSITIVE_NATIVE = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
}

def ratio_token(ratio: float) -> str:
    x = float(ratio)
    return str(int(x)) if x.is_integer() else str(x).replace(".", "p")

def run_dir(fei_root: Path, ratio: float, seed: int, subtype: int) -> Path:
    return (
        Path(fei_root)
        / "runs"
        / f"ratio{ratio_token(ratio)}_seed{int(seed)}"
        / f"BRCA_FEI_subtype{int(subtype)}_ratio{ratio_token(ratio)}_seed{int(seed)}"
    )

def shared_cache_dir(fei_root: Path, method: str, seed: int, subtype: int, mode: str) -> Path:
    return (
        Path(fei_root)
        / "_expanded4_shared_cache_v2"
        / str(method)
        / str(mode)
        / f"seed{int(seed)}"
        / f"subtype_{int(subtype)}"
    )

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(obj: Any, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

def read_json(path: Path) -> Dict[str, Any]:
    x = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(x, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return relocate_manifest_paths(x, ROOT)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def read_expression(path: Path = EXPRESSION) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    if df.shape[1] != 102:
        raise AssertionError(f"Expected 102 genes, got {df.shape}")
    return df

def read_labels(path: Path = LABELS) -> pd.Series:
    df = pd.read_csv(path)
    if "subtype" not in df.columns:
        raise KeyError(f"Missing subtype column: {path}")
    return pd.to_numeric(df["subtype"], errors="raise").astype(int)

def canonical_pair(a: Any, b: Any) -> str:
    x, y = sorted((str(a).strip().upper(), str(b).strip().upper()))
    if not x or not y or x == y:
        raise ValueError(f"Invalid pair: {a}, {b}")
    return f"{x}--{y}"

def directed_pair(a: Any, b: Any) -> str:
    x = str(a).strip().upper()
    y = str(b).strip().upper()
    if not x or not y or x == y:
        raise ValueError(f"Invalid directed pair: {a}, {b}")
    return f"{x}__TO__{y}"

def split_skeleton_key(v: Any) -> Tuple[str, str]:
    s = str(v).strip()
    for sep in ("__PAIR__", "__TO__", "__UNDIRECTED__", "--", "__"):
        if sep in s:
            p = s.split(sep)
            if len(p) == 2 and p[0] and p[1]:
                return p[0], p[1]
    raise ValueError(f"Cannot split skeleton key: {v!r}")

def identity_series(df: pd.DataFrame, method: str) -> pd.Series:
    m = str(method).lower()
    if m == "dagma":
        if {"regulator", "target"}.issubset(df.columns):
            return pd.Series(
                [directed_pair(a, b) for a, b in zip(df["regulator"], df["target"])],
                index=df.index,
            )
        if {"gene_a", "gene_b"}.issubset(df.columns):
            return pd.Series(
                [directed_pair(a, b) for a, b in zip(df["gene_a"], df["gene_b"])],
                index=df.index,
            )
    if "skeleton_key" in df.columns:
        return pd.Series(
            [canonical_pair(*split_skeleton_key(v)) for v in df["skeleton_key"]],
            index=df.index,
        )
    if {"gene_a", "gene_b"}.issubset(df.columns):
        return pd.Series(
            [canonical_pair(a, b) for a, b in zip(df["gene_a"], df["gene_b"])],
            index=df.index,
        )
    if {"gene_low", "gene_high"}.issubset(df.columns):
        return pd.Series(
            [canonical_pair(a, b) for a, b in zip(df["gene_low"], df["gene_high"])],
            index=df.index,
        )
    if {"source", "target"}.issubset(df.columns):
        return pd.Series(
            [canonical_pair(a, b) for a, b in zip(df["source"], df["target"])],
            index=df.index,
        )
    raise KeyError(f"Cannot derive {method} identity from {list(df.columns)}")

def parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.select_dtypes(include=["object"]).columns:
        def enc(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                v = v.tolist()
            if isinstance(v, set):
                v = sorted(v, key=str)
            if isinstance(v, (list, tuple, dict)):
                return json.dumps(v, ensure_ascii=False, sort_keys=isinstance(v, dict), default=str)
            return v
        if out[c].map(lambda v: isinstance(v, (list, tuple, set, dict, np.ndarray))).any():
            out[c] = out[c].map(enc)
    return out

def add_metrics_payload(value: Any, extra: Dict[str, Any]) -> str:
    payload: Dict[str, Any]
    if isinstance(value, dict):
        payload = dict(value)
    elif isinstance(value, str) and value.strip():
        try:
            x = json.loads(value)
            payload = dict(x) if isinstance(x, dict) else {"legacy_value": value}
        except Exception:
            payload = {"legacy_value": value}
    else:
        payload = {}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

def append_warning(value: Any, token: str) -> str:
    toks = []
    if value is not None:
        if isinstance(value, str):
            raw = value.replace(",", ";").split(";")
            toks.extend(x.strip() for x in raw if x.strip())
        elif isinstance(value, (list, tuple, set)):
            toks.extend(str(x).strip() for x in value if str(x).strip())
    if token not in toks:
        toks.append(token)
    return ";".join(toks)

def resolve_gene_columns(df: pd.DataFrame) -> Tuple[str, str]:
    for a, b in (
        ("gene_a", "gene_b"),
        ("regulator", "target"),
        ("source", "target"),
        ("gene_low", "gene_high"),
    ):
        if a in df.columns and b in df.columns:
            return a, b
    raise KeyError(f"No endpoint columns in {list(df.columns)}")
