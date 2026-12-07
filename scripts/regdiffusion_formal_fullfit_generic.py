#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic multi-cancer RegDiffusion formal full-fit shim v1.1.

Scientific protocol is inherited from the frozen BRCA Step96 v1.0 implementation.
This shim removes only BRCA-specific input-shape/subtype-count/102-gene assertions.
It preserves RegDiffusion model parameters, seed rule, skeleton ranking, Native K=300,
and Benchmark preview K=30.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL_ID = "REGDIFFUSION_FORMAL_FULLFIT_GENERIC_V1_1"
SHIM_ID = "regdiffusion-formal-fullfit-generic-shim-1.1"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import legacy RegDiffusion runner: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Expression table is empty: {path}")
    first = str(df.columns[0])
    if first.lower() in {"sample_id", "sample", "id", "index", "unnamed: 0"}:
        df = df.set_index(df.columns[0])
    else:
        probe = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        if probe.isna().any():
            df = df.set_index(df.columns[0])
    df.columns = [str(c).strip().upper() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        dup = pd.Index(df.columns)[pd.Index(df.columns).duplicated()].tolist()
        raise ValueError(f"Duplicate gene columns after upper-casing: {dup[:20]}")
    df = df.apply(pd.to_numeric, errors="raise")
    arr = df.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Expression contains non-finite values.")
    if df.shape[1] < 2:
        raise ValueError(f"Need at least 2 genes, got {df.shape[1]}")
    return df


def read_labels(path: Path, n_expected: int) -> np.ndarray:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Labels table is empty: {path}")
    candidates = [c for c in df.columns if str(c).lower() in {"subtype", "label", "cluster", "class"}]
    if candidates:
        s = df[candidates[0]]
    elif df.shape[1] >= 2 and str(df.columns[0]).lower() in {"sample_id", "sample", "id", "index", "unnamed: 0"}:
        s = df.iloc[:, 1]
    else:
        s = df.iloc[:, -1]
    labels = pd.to_numeric(s, errors="raise").astype(int).to_numpy()
    if len(labels) != n_expected:
        raise ValueError(f"Expression/labels row mismatch: {n_expected} != {len(labels)}")
    return labels


def parse_subtypes(values: list[str] | None, labels: np.ndarray) -> list[int]:
    observed = sorted(np.unique(labels).astype(int).tolist())
    if not values:
        return observed
    requested = [int(x) for x in values]
    missing = sorted(set(requested) - set(observed))
    if missing:
        raise ValueError(f"Requested subtypes absent from labels: {missing}; observed={observed}")
    return requested


def fallback_make_directed_table(adj: np.ndarray, genes: np.ndarray) -> pd.DataFrame:
    rows = []
    n = len(genes)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            w = float(adj[i, j])
            rows.append({"source": str(genes[i]), "target": str(genes[j]), "weight": w, "abs_weight": abs(w)})
    return pd.DataFrame(rows)


def fallback_make_skeleton_table(directed: pd.DataFrame) -> pd.DataFrame:
    e = directed.copy()
    e["gene_low"] = np.where(e["source"] < e["target"], e["source"], e["target"])
    e["gene_high"] = np.where(e["source"] < e["target"], e["target"], e["source"])
    e["skeleton_key"] = e["gene_low"] + "--" + e["gene_high"]
    e = e.sort_values(["abs_weight", "source", "target"], ascending=[False, True, True], kind="mergesort")
    rep = e.drop_duplicates("skeleton_key", keep="first").copy()
    lookup = {(r.source, r.target): float(r.weight) for r in directed.itertuples(index=False)}
    rep["reverse_weight"] = [lookup[(b, a)] for a, b in zip(rep["source"], rep["target"])]
    rep["reverse_abs_weight"] = rep["reverse_weight"].abs()
    rep["direction_margin"] = rep["abs_weight"] - rep["reverse_abs_weight"]
    denom = rep["abs_weight"] + rep["reverse_abs_weight"]
    rep["direction_margin_ratio"] = np.where(denom > 0, rep["direction_margin"] / denom, 0.0)
    rep = rep.sort_values(["abs_weight", "skeleton_key"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    rep["skeleton_rank"] = np.arange(1, len(rep) + 1, dtype=int)
    return rep


def convergence_summary(log_df: pd.DataFrame) -> dict:
    if log_df is None or log_df.empty:
        return {}
    out = {"training_log_rows": int(len(log_df))}
    for col in ["loss", "train_loss", "adj_change", "adjacency_change"]:
        if col in log_df.columns:
            s = pd.to_numeric(log_df[col], errors="coerce").dropna()
            if len(s):
                out[f"{col}_last"] = float(s.iloc[-1])
                out[f"{col}_min"] = float(s.min())
    return out


def main() -> None:
    ap = argparse.ArgumentParser("Generic multi-cancer RegDiffusion formal full-fit; frozen Step96 protocol.")
    ap.add_argument("--legacy_runner", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--expression_csv", type=Path, required=True)
    ap.add_argument("--labels_csv", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subtypes", nargs="*", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base_seed", type=int, default=2024)
    ap.add_argument("--n_steps", type=int, default=1000)
    ap.add_argument("--native_k", type=int, default=300)
    ap.add_argument("--benchmark_k", type=int, default=30)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    if args.n_steps != 1000:
        raise ValueError("Frozen protocol requires n_steps=1000.")
    if args.native_k != 300 or args.benchmark_k != 30:
        raise ValueError("Frozen protocol requires Native K=300 and Benchmark K=30.")

    legacy_path = args.legacy_runner.resolve()
    legacy = load_module(legacy_path, "_regdiffusion_step96_legacy")
    repo = args.repo.resolve()
    if not (repo / "regdiffusion/trainer.py").exists():
        raise FileNotFoundError(repo / "regdiffusion/trainer.py")

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv, len(expr))
    subtypes = parse_subtypes(args.subtypes, labels)
    genes = expr.columns.to_numpy(dtype=str)
    n_genes = len(genes)
    skeleton_capacity = n_genes * (n_genes - 1) // 2
    if skeleton_capacity < args.native_k:
        raise RuntimeError(
            f"RegDiffusion Native K={args.native_k} exceeds unordered skeleton capacity={skeleton_capacity} "
            f"for dataset={args.dataset}, genes={n_genes}."
        )

    rd = legacy.import_regdiffusion(repo)
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    make_directed = getattr(legacy, "make_directed_table", fallback_make_directed_table)
    make_skeleton = getattr(legacy, "make_skeleton_table", fallback_make_skeleton_table)
    conv_fn = getattr(legacy, "convergence_summary", convergence_summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subtype_rows = []

    print(f"[REGDIFFUSION GENERIC FULLFIT] dataset={args.dataset} shape={expr.shape} subtypes={subtypes}", flush=True)
    print(f"[REGDIFFUSION GENERIC FULLFIT] shim={SHIM_ID}; legacy={legacy_path}", flush=True)

    for subtype in subtypes:
        X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
        if len(X) < 2:
            raise RuntimeError(f"Subtype {subtype}: fewer than 2 samples.")
        seed = int(args.base_seed + subtype * 10007)
        out = args.out_dir / f"subtype_{subtype}"
        out.mkdir(parents=True, exist_ok=True)

        print(
            f"[RUN] subtype={subtype} n={len(X)} d={n_genes} steps=1000 seed={seed} device={args.device}",
            flush=True,
        )
        t0 = time.perf_counter()
        trainer = rd.RegDiffusionTrainer(
            X,
            T=5000,
            start_noise=0.0001,
            end_noise=0.02,
            time_dim=64,
            celltype_dim=4,
            hidden_dims=[16, 16, 16],
            init_coef=5,
            lr_nn=1e-3,
            lr_adj=None,
            weight_decay_nn=0.1,
            weight_decay_adj=0.01,
            sparse_loss_coef=0.25,
            adj_dropout=0.30,
            batch_size=128,
            n_steps=1000,
            train_split=1.0,
            train_split_seed=123,
            device=args.device,
            compile=False,
            evaluator=None,
            gradient_accumulation=False,
            use_amp=False,
            memory_efficient=False,
            seed=seed,
        )
        trainer.train()
        runtime = time.perf_counter() - t0
        adj = np.asarray(trainer.get_adj(), dtype=np.float32)
        if adj.shape != (n_genes, n_genes):
            raise AssertionError(f"Unexpected adjacency shape: {adj.shape}; expected {(n_genes, n_genes)}")
        if not np.isfinite(adj).all():
            raise FloatingPointError(f"Non-finite adjacency for subtype {subtype}")
        np.fill_diagonal(adj, 0.0)

        directed = make_directed(adj, genes)
        skeleton = make_skeleton(directed)
        if len(skeleton) != skeleton_capacity:
            raise AssertionError(f"Expected {skeleton_capacity} skeletons, got {len(skeleton)}")
        candidates = skeleton.head(args.native_k).copy()
        candidates["candidate_rank"] = np.arange(1, len(candidates) + 1, dtype=int)
        benchmark_preview = skeleton.head(args.benchmark_k).copy()

        log_df = trainer.logger.to_df()
        conv = conv_fn(log_df)

        np.save(out / "adjacency_fullfit.npy", adj)
        directed.to_parquet(out / "directed_scores_fullfit.parquet", index=False)
        skeleton.to_parquet(out / "skeleton_scores_fullfit.parquet", index=False)
        candidates.to_parquet(out / "native_candidates_top300.parquet", index=False)
        benchmark_preview.to_parquet(out / "benchmark_preview_top30.parquet", index=False)
        log_df.to_csv(out / "training_log.csv", index=False)

        offdiag = adj[~np.eye(n_genes, dtype=bool)]
        row = {
            "subtype": int(subtype),
            "n_samples": int(len(X)),
            "n_genes": int(n_genes),
            "seed": int(seed),
            "runtime_sec": float(runtime),
            "rankable_skeletons": int(len(skeleton)),
            "native_candidate_count": int(len(candidates)),
            "benchmark_preview_count": int(len(benchmark_preview)),
            "nonzero_directed_edges": int(np.count_nonzero(offdiag)),
            "negative_directed_edges": int(np.sum(offdiag < 0)),
            "positive_directed_edges": int(np.sum(offdiag > 0)),
            "zero_directed_edges": int(np.sum(offdiag == 0)),
            "adj_min_offdiag": float(np.min(offdiag)),
            "adj_max_offdiag": float(np.max(offdiag)),
            "adj_abs_median_offdiag": float(np.median(np.abs(offdiag))),
            "top30_score_min": float(benchmark_preview["abs_weight"].min()),
            "top300_score_min": float(candidates["abs_weight"].min()),
            **conv,
        }
        subtype_rows.append(row)
        print(f"[OK] subtype={subtype} runtime={runtime:.2f}s top300_min={row['top300_score_min']:.6g}", flush=True)

    summary = pd.DataFrame(subtype_rows)
    summary.to_csv(args.out_dir / "regdiffusion_fullfit_summary.csv", index=False)
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "generic_shim_id": SHIM_ID,
        "legacy_protocol_source": str(legacy_path),
        "legacy_protocol_source_sha256": sha256_file(legacy_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_blind": True,
        "reference_evidence_map_read": False,
        "dataset": str(args.dataset).upper(),
        "method": "regdiffusion",
        "method_family": "diffusion_grn",
        "method_subfamily": "denoising_diffusion_adjacency_learning",
        "analysis_universe_gene_count": int(n_genes),
        "subtypes": [int(x) for x in subtypes],
        "legacy_brca_shape_assertions_used": False,
        "frozen_model_parameters": {
            "T": 5000, "start_noise": 0.0001, "end_noise": 0.02,
            "time_dim": 64, "celltype_dim": 4, "hidden_dims": [16,16,16],
            "init_coef": 5, "lr_nn": 0.001, "lr_adj": None,
            "weight_decay_nn": 0.1, "weight_decay_adj": 0.01,
            "sparse_loss_coef": 0.25, "adj_dropout": 0.30,
            "batch_size": 128, "n_steps": 1000, "train_split": 1.0,
            "train_split_seed": 123, "compile": False,
            "gradient_accumulation": False, "use_amp": False,
            "memory_efficient": False,
        },
        "candidate_protocol": {
            "native_k": 300,
            "benchmark_k": 30,
            "directed_score": "abs(raw RegDiffusion adjacency weight)",
            "skeleton_score": "max(abs(A->B), abs(B->A))",
            "representative_direction": "direction attaining skeleton score; lexical tie-break",
            "biological_sign_interpretation": False,
        },
        "inputs": {
            "expression_csv": str(args.expression_csv.resolve()),
            "expression_sha256": sha256_file(args.expression_csv),
            "labels_csv": str(args.labels_csv.resolve()),
            "labels_sha256": sha256_file(args.labels_csv),
        },
        "software": {
            "python": platform.python_version(), "torch": torch.__version__,
            "repo": str(repo),
            "repo_pyproject_sha256": sha256_file(repo / "pyproject.toml") if (repo / "pyproject.toml").exists() else None,
        },
        "subtype_summary": subtype_rows,
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# RegDiffusion Generic Formal Full-Fit v1.1", "",
        f"- Dataset: `{str(args.dataset).upper()}`",
        f"- Analysis genes: `{n_genes}`",
        f"- Subtypes: `{subtypes}`",
        "- Scientific model protocol: frozen BRCA Step96 v1.0, unchanged",
        "- Removed assumptions: 638 samples, 102 genes, 5 fixed subtypes, 5151 fixed skeletons",
        "- Native K: 300", "- Benchmark preview K: 30", "",
        "## Subtype summary", "", summary.to_markdown(index=False), "",
        "This stage freezes method-native candidates only and does not use Reference evidence.",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[PASS] Generic RegDiffusion full-fit completed: {args.out_dir}")


if __name__ == "__main__":
    main()
