from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL_ID = "BRCA_REGDIFFUSION_FORMAL_FULLFIT_V1_0"
FROZEN_SUBTYPE_COUNTS = {0: 119, 1: 54, 2: 320, 3: 124, 4: 21}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if str(df.columns[0]).strip().lower() in {
        "sample", "sample_id", "sampleid", "id", "index", "unnamed: 0"
    }:
        df = df.iloc[:, 1:]
    x = df.apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any():
        raise ValueError("Expression contains NaN/non-numeric values.")
    x.columns = [str(c).strip().upper() for c in x.columns]
    if x.columns.duplicated().any():
        raise ValueError("Duplicate gene names.")
    return x


def read_labels(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    preferred = [
        c for c in df.columns
        if str(c).strip().lower() in {"label", "labels", "subtype", "class", "y"}
    ]
    col = preferred[0] if preferred else df.columns[-1]
    return pd.to_numeric(df[col], errors="raise").astype(int).to_numpy()


def import_regdiffusion(repo: Path):
    repo = repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return importlib.import_module("regdiffusion")


def make_directed_table(adj: np.ndarray, genes: np.ndarray) -> pd.DataFrame:
    n = adj.shape[0]
    src_idx, tgt_idx = np.where(~np.eye(n, dtype=bool))
    weights = adj[src_idx, tgt_idx].astype(float)
    out = pd.DataFrame({
        "source": genes[src_idx],
        "target": genes[tgt_idx],
        "weight": weights,
        "abs_weight": np.abs(weights),
    })
    out = out.sort_values(
        ["abs_weight", "source", "target"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    out["directed_rank"] = np.arange(1, len(out) + 1, dtype=int)
    return out


def make_skeleton_table(directed: pd.DataFrame) -> pd.DataFrame:
    e = directed.copy()
    e["gene_low"] = np.where(e["source"] < e["target"], e["source"], e["target"])
    e["gene_high"] = np.where(e["source"] < e["target"], e["target"], e["source"])
    e["skeleton_key"] = e["gene_low"] + "--" + e["gene_high"]
    e = e.sort_values(
        ["abs_weight", "source", "target"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    rep = e.drop_duplicates("skeleton_key", keep="first").copy()

    lookup = {(r.source, r.target): float(r.weight)
              for r in directed.itertuples(index=False)}
    rep["reverse_weight"] = [
        lookup[(b, a)] for a, b in zip(rep["source"], rep["target"])
    ]
    rep["reverse_abs_weight"] = rep["reverse_weight"].abs()
    rep["direction_margin"] = rep["abs_weight"] - rep["reverse_abs_weight"]
    denom = rep["abs_weight"] + rep["reverse_abs_weight"]
    rep["direction_margin_ratio"] = np.where(
        denom > 0, rep["direction_margin"] / denom, 0.0
    )

    rep = rep.sort_values(
        ["abs_weight", "skeleton_key"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    rep["skeleton_rank"] = np.arange(1, len(rep) + 1, dtype=int)
    return rep


def convergence_summary(log_df: pd.DataFrame) -> dict:
    out = {"n_logged_steps": int(len(log_df))}
    for col in ["train_loss", "adj_change"]:
        if col not in log_df.columns:
            continue
        vals = pd.to_numeric(log_df[col], errors="coerce").to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            continue
        tail = vals[-min(100, len(vals)):]
        out[f"{col}_last"] = float(vals[-1])
        out[f"{col}_tail100_mean"] = float(np.mean(tail))
        out[f"{col}_tail100_abs_mean"] = float(np.mean(np.abs(tail)))
        out[f"{col}_tail100_abs_max"] = float(np.max(np.abs(tail)))
    return out


def main():
    ap = argparse.ArgumentParser(
        "Formal RegDiffusion 1000-step full-fit / candidate freeze for BRCA-102."
    )
    ap.add_argument(
        "--repo", type=Path,
        default=Path("/data/WJR/gesubnet_agent/external/RegDiffusion")
    )
    ap.add_argument(
        "--expression_csv", type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs/"
            "BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"
        )
    )
    ap.add_argument(
        "--labels_csv", type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs/"
            "BRCA/tree_grn/BRCA_sample_labels.csv"
        )
    )
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--base_seed", type=int, default=2024)
    ap.add_argument("--n_steps", type=int, default=1000)
    ap.add_argument("--native_k", type=int, default=300)
    ap.add_argument("--benchmark_k", type=int, default=30)
    ap.add_argument(
        "--out_dir", type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/19_regdiffusion_formal_fullfit_v1_0"
        )
    )
    args = ap.parse_args()

    if args.n_steps != 1000:
        raise ValueError("Protocol V1.0 freezes n_steps=1000.")
    if args.native_k != 300 or args.benchmark_k != 30:
        raise ValueError("Protocol V1.0 freezes Native K=300 and Benchmark K=30.")

    repo = args.repo.resolve()
    if not (repo / "regdiffusion/trainer.py").exists():
        raise FileNotFoundError(f"RegDiffusion source not found: {repo}")

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv)

    if expr.shape != (638, 102):
        raise AssertionError(f"Expected frozen shape (638,102), got {expr.shape}")
    counts = {int(s): int(np.sum(labels == s)) for s in sorted(np.unique(labels))}
    if counts != FROZEN_SUBTYPE_COUNTS:
        raise AssertionError(f"Subtype counts mismatch: {counts}")

    rd = import_regdiffusion(repo)
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    genes = expr.columns.to_numpy(dtype=str)
    subtype_rows = []

    for subtype in range(5):
        X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
        seed = int(args.base_seed + subtype * 10007)
        out = args.out_dir / f"subtype_{subtype}"
        out.mkdir(parents=True, exist_ok=True)

        print(
            f"[RUN] subtype={subtype} n={len(X)} d=102 "
            f"steps=1000 seed={seed} device={args.device}",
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
        if adj.shape != (102, 102):
            raise AssertionError(f"Unexpected adjacency shape: {adj.shape}")
        if not np.isfinite(adj).all():
            raise FloatingPointError(f"Non-finite adjacency for subtype {subtype}")
        np.fill_diagonal(adj, 0.0)

        directed = make_directed_table(adj, genes)
        skeleton = make_skeleton_table(directed)
        if len(skeleton) != 5151:
            raise AssertionError(f"Expected 5151 skeletons, got {len(skeleton)}")

        candidates = skeleton.head(args.native_k).copy()
        candidates["candidate_rank"] = np.arange(1, len(candidates) + 1)
        benchmark_preview = skeleton.head(args.benchmark_k).copy()

        log_df = trainer.logger.to_df()
        conv = convergence_summary(log_df)

        np.save(out / "adjacency_fullfit.npy", adj)
        directed.to_parquet(out / "directed_scores_fullfit.parquet", index=False)
        skeleton.to_parquet(out / "skeleton_scores_fullfit.parquet", index=False)
        candidates.to_parquet(out / "native_candidates_top300.parquet", index=False)
        benchmark_preview.to_parquet(
            out / "benchmark_preview_top30.parquet", index=False
        )
        log_df.to_csv(out / "training_log.csv", index=False)

        offdiag = adj[~np.eye(102, dtype=bool)]
        row = {
            "subtype": subtype,
            "n_samples": int(len(X)),
            "seed": seed,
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
        print(
            f"[OK] subtype={subtype} runtime={runtime:.2f}s "
            f"negative={row['negative_directed_edges']} "
            f"top300_min={row['top300_score_min']:.6g}",
            flush=True,
        )

    summary = pd.DataFrame(subtype_rows)
    summary.to_csv(args.out_dir / "regdiffusion_fullfit_summary.csv", index=False)

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_blind": True,
        "reference_evidence_map_read": False,
        "dataset": "BRCA",
        "method": "regdiffusion",
        "method_family": "diffusion_grn",
        "method_subfamily": "denoising_diffusion_adjacency_learning",
        "information_condition": "target_expression_only",
        "data_domain_flag": "CONDITIONAL_BULK_STANDARDIZED_EXPRESSION_ADAPTATION",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "frozen_model_parameters": {
            "T": 5000,
            "start_noise": 0.0001,
            "end_noise": 0.02,
            "time_dim": 64,
            "celltype_dim": 4,
            "hidden_dims": [16, 16, 16],
            "init_coef": 5,
            "lr_nn": 0.001,
            "lr_adj_rule": "1/(n_gene-1)/50",
            "weight_decay_nn": 0.1,
            "weight_decay_adj": 0.01,
            "sparse_loss_coef": 0.25,
            "adj_dropout": 0.30,
            "batch_size": 128,
            "n_steps": 1000,
            "train_split": 1.0,
            "train_split_seed": 123,
            "compile": False,
            "gradient_accumulation": False,
            "use_amp": False,
            "memory_efficient": False
        },
        "candidate_protocol": {
            "native_k": 300,
            "benchmark_k": 30,
            "directed_score": "abs(raw RegDiffusion adjacency weight)",
            "skeleton_score": "max(abs(A->B), abs(B->A))",
            "representative_direction":
                "direction attaining skeleton score; lexical tie-break",
            "biological_sign_interpretation": False,
            "note":
                "Raw adjacency sign is not treated as activation/repression."
        },
        "convergence_policy": {
            "fixed_steps": 1000,
            "adaptive_extension": False,
            "diagnostic_only":
                "training loss and adj_change are recorded without post-hoc "
                "per-subtype step extension"
        },
        "small_subtype_policy": {
            "threshold": 30,
            "subtype_4_small": True,
            "note":
                "Official batch_size=128 is retained; official sampler uses "
                "replacement when n_samples < batch_size."
        },
        "inputs": {
            "expression_csv": str(args.expression_csv.resolve()),
            "expression_sha256": sha256_file(args.expression_csv),
            "labels_csv": str(args.labels_csv.resolve()),
            "labels_sha256": sha256_file(args.labels_csv)
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "repo": str(repo),
            "repo_pyproject_sha256":
                sha256_file(repo / "pyproject.toml")
                if (repo / "pyproject.toml").exists() else None
        },
        "subtype_summary": subtype_rows,
        "next_step":
            "Run formal RegDiffusion Native Audit using bootstrap/deletion "
            "rebuilds under this frozen 1000-step protocol."
    }

    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# RegDiffusion Formal Full-Fit v1.0",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        "- Reference-blind: yes",
        "- Full-fit steps: 1000",
        "- Native candidate K: 300",
        "- Benchmark preview K: 30",
        "- Biological activation/repression sign interpretation: no",
        "",
        "## Subtype summary",
        "",
        summary.to_markdown(index=False),
        "",
        "This step freezes candidates only. It does not assign Native reliability "
        "or join Reference evidence."
    ]
    (args.out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print("")
    print("[PASS] Step96 formal full-fit completed.")
    print(summary.to_string(index=False))
    print(f"Manifest: {args.out_dir / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
