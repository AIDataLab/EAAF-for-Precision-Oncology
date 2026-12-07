from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROTOCOL_ID = "BRCA_REGDIFFUSION_NATIVE_AUDIT_V1_0"
FROZEN_SUBTYPE_COUNTS = {0: 119, 1: 54, 2: 320, 3: 124, 4: 21}

NATIVE_K = 300
N_BOOT = 30
N_DELETE = 20
DELETE_FRAC = 0.20
MIN_SUCCESS_RATE = 0.80
SMALL_SUBTYPE_THRESHOLD = 30

HIGH_BOOT = 0.70
HIGH_DELETE = 0.80
HIGH_DIRECTION = 0.70

INT_BOOT = 0.50
INT_DELETE = 0.60
INT_DIRECTION = 0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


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


def make_skeleton_table(adj: np.ndarray, genes: np.ndarray) -> pd.DataFrame:
    n = len(genes)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = str(genes[i]), str(genes[j])
            wab = float(adj[i, j])
            wba = float(adj[j, i])
            aab = abs(wab)
            aba = abs(wba)

            if aab > aba:
                source, target, weight, reverse_weight = a, b, wab, wba
            elif aba > aab:
                source, target, weight, reverse_weight = b, a, wba, wab
            else:
                # deterministic lexical direction tie-break
                if a <= b:
                    source, target, weight, reverse_weight = a, b, wab, wba
                else:
                    source, target, weight, reverse_weight = b, a, wba, wab

            score = abs(weight)
            rev_score = abs(reverse_weight)
            denom = score + rev_score
            rows.append({
                "gene_low": min(a, b),
                "gene_high": max(a, b),
                "skeleton_key": f"{min(a,b)}--{max(a,b)}",
                "source": source,
                "target": target,
                "weight": weight,
                "abs_weight": score,
                "reverse_weight": reverse_weight,
                "reverse_abs_weight": rev_score,
                "direction_margin": score - rev_score,
                "direction_margin_ratio": ((score - rev_score) / denom) if denom > 0 else 0.0,
            })

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["abs_weight", "skeleton_key"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=int)
    return out


def fit_regdiffusion(rd, X: np.ndarray, genes: np.ndarray, device: str, seed: int):
    set_all_seeds(seed)
    trainer = rd.RegDiffusionTrainer(
        X.astype(np.float32, copy=False),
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
        device=device,
        compile=False,
        evaluator=None,
        gradient_accumulation=False,
        use_amp=False,
        memory_efficient=False,
        seed=seed,
    )
    trainer.train()
    adj = np.asarray(trainer.get_adj(), dtype=np.float32)
    if adj.shape != (len(genes), len(genes)):
        raise AssertionError(f"Unexpected adjacency shape: {adj.shape}")
    if not np.isfinite(adj).all():
        raise FloatingPointError("Non-finite adjacency.")
    np.fill_diagonal(adj, 0.0)
    sk = make_skeleton_table(adj, genes)
    return adj, sk


def load_base_candidates(fullfit_dir: Path, subtype: int) -> pd.DataFrame:
    p = fullfit_dir / f"subtype_{subtype}" / "native_candidates_top300.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_parquet(p)
    if len(df) != NATIVE_K:
        raise AssertionError(f"Subtype {subtype}: expected {NATIVE_K} base candidates, got {len(df)}")
    needed = {"skeleton_key", "source", "target", "abs_weight"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"Subtype {subtype}: base candidates missing {sorted(missing)}")
    if "candidate_rank" not in df.columns:
        df = df.copy()
        df["candidate_rank"] = np.arange(1, len(df) + 1, dtype=int)
    return df.copy()


def summarize_rebuild(
    base: pd.DataFrame,
    sk: pd.DataFrame,
    rep_type: str,
    rep_index: int,
    model_seed: int,
) -> tuple[pd.DataFrame, dict]:
    lookup = sk.set_index("skeleton_key", drop=False)
    top = sk.head(NATIVE_K)
    top_keys = set(top["skeleton_key"].astype(str))

    rows = []
    for r in base.itertuples(index=False):
        key = str(r.skeleton_key)
        x = lookup.loc[key]
        rows.append({
            "skeleton_key": key,
            "selected_top300": key in top_keys,
            "rebuild_rank": int(x["rank"]),
            "rebuild_abs_weight": float(x["abs_weight"]),
            "rebuild_source": str(x["source"]),
            "rebuild_target": str(x["target"]),
            "same_direction_as_base": (
                str(x["source"]) == str(r.source)
                and str(x["target"]) == str(r.target)
            ),
            "replicate_type": rep_type,
            "replicate_index": int(rep_index),
            "model_seed": int(model_seed),
        })

    meta = {
        "replicate_type": rep_type,
        "replicate_index": int(rep_index),
        "model_seed": int(model_seed),
        "top300_unique": int(top["skeleton_key"].nunique()),
    }
    return pd.DataFrame(rows), meta


def status_for_row(row, subtype_success_ok: bool) -> str:
    if not subtype_success_ok:
        return "AUDIT_FAILED"

    b = float(row.bootstrap_support)
    d = float(row.deletion_support)
    c = float(row.direction_consistency)

    if b >= HIGH_BOOT and d >= HIGH_DELETE and c >= HIGH_DIRECTION:
        return "HIGH_NATIVE_RELIABILITY"
    if b >= INT_BOOT and d >= INT_DELETE and c >= INT_DIRECTION:
        return "INTERMEDIATE_NATIVE_RELIABILITY"
    return "LOW_NATIVE_RELIABILITY"


def main():
    ap = argparse.ArgumentParser(
        "Formal rebuild-based Native Audit for RegDiffusion on frozen BRCA-102."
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
    ap.add_argument(
        "--fullfit_dir", type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/19_regdiffusion_formal_fullfit_v1_0"
        )
    )
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--base_seed", type=int, default=2024)
    ap.add_argument(
        "--out_dir", type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/20_regdiffusion_native_audit_v1_0"
        )
    )
    args = ap.parse_args()

    repo = args.repo.resolve()
    if not (repo / "regdiffusion/trainer.py").exists():
        raise FileNotFoundError(repo)

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv)
    if expr.shape != (638, 102):
        raise AssertionError(f"Expected frozen BRCA shape (638,102), got {expr.shape}")
    counts = {int(s): int(np.sum(labels == s)) for s in sorted(np.unique(labels))}
    if counts != FROZEN_SUBTYPE_COUNTS:
        raise AssertionError(f"Subtype counts mismatch: {counts}")

    rd = import_regdiffusion(repo)
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    genes = expr.columns.to_numpy(dtype=str)

    subtype_summaries = []
    all_audited = []

    for subtype in range(5):
        subtype_dir = args.out_dir / f"subtype_{subtype}"
        subtype_dir.mkdir(parents=True, exist_ok=True)

        X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
        n = len(X)
        base = load_base_candidates(args.fullfit_dir, subtype)

        replicate_records = []
        candidate_records = []
        error_records = []

        # Bootstrap rebuilds
        print(f"\n[SUBTYPE {subtype}] bootstrap rebuilds", flush=True)
        for r in range(N_BOOT):
            sample_seed = int(args.base_seed + subtype * 100000 + 1000 + r)
            model_seed = int(args.base_seed + subtype * 100000 + 11000 + r)
            rng = np.random.default_rng(sample_seed)
            idx = rng.integers(0, n, size=n, endpoint=False)
            Xr = X[idx]

            t0 = time.perf_counter()
            try:
                _, sk = fit_regdiffusion(rd, Xr, genes, args.device, model_seed)
                rec, meta = summarize_rebuild(base, sk, "bootstrap", r, model_seed)
                candidate_records.append(rec)
                replicate_records.append({
                    **meta,
                    "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_unique_source_samples": int(len(np.unique(idx))),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": True,
                    "error": None,
                })
                print(f"  [BOOT {r+1:02d}/{N_BOOT}] OK", flush=True)
            except Exception as e:
                replicate_records.append({
                    "replicate_type": "bootstrap",
                    "replicate_index": r,
                    "model_seed": model_seed,
                    "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_unique_source_samples": int(len(np.unique(idx))),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": False,
                    "error": repr(e),
                })
                error_records.append({
                    "subtype": subtype,
                    "replicate_type": "bootstrap",
                    "replicate_index": r,
                    "error": repr(e),
                    "traceback": traceback.format_exc(),
                })
                print(f"  [BOOT {r+1:02d}/{N_BOOT}] FAIL {e!r}", flush=True)

        # 20% sample-deletion rebuilds
        print(f"[SUBTYPE {subtype}] deletion rebuilds", flush=True)
        n_remove = max(1, int(round(n * DELETE_FRAC)))
        n_keep = n - n_remove
        if n_keep < 2:
            raise RuntimeError(f"Subtype {subtype}: too few samples after deletion.")

        for r in range(N_DELETE):
            sample_seed = int(args.base_seed + subtype * 100000 + 21000 + r)
            model_seed = int(args.base_seed + subtype * 100000 + 31000 + r)
            rng = np.random.default_rng(sample_seed)
            remove = np.sort(rng.choice(n, size=n_remove, replace=False))
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[remove] = False
            Xr = X[keep_mask]

            t0 = time.perf_counter()
            try:
                _, sk = fit_regdiffusion(rd, Xr, genes, args.device, model_seed)
                rec, meta = summarize_rebuild(base, sk, "deletion", r, model_seed)
                candidate_records.append(rec)
                replicate_records.append({
                    **meta,
                    "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_removed": int(n_remove),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": True,
                    "error": None,
                })
                print(f"  [DEL {r+1:02d}/{N_DELETE}] OK", flush=True)
            except Exception as e:
                replicate_records.append({
                    "replicate_type": "deletion",
                    "replicate_index": r,
                    "model_seed": model_seed,
                    "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_removed": int(n_remove),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": False,
                    "error": repr(e),
                })
                error_records.append({
                    "subtype": subtype,
                    "replicate_type": "deletion",
                    "replicate_index": r,
                    "error": repr(e),
                    "traceback": traceback.format_exc(),
                })
                print(f"  [DEL {r+1:02d}/{N_DELETE}] FAIL {e!r}", flush=True)

        reps = pd.DataFrame(replicate_records)
        reps.to_csv(subtype_dir / "rebuild_manifest.csv", index=False)

        if error_records:
            pd.DataFrame(error_records).to_json(
                subtype_dir / "rebuild_errors.jsonl",
                orient="records", lines=True, force_ascii=False
            )

        boot_success = int(
            ((reps["replicate_type"] == "bootstrap") & reps["success"]).sum()
        )
        del_success = int(
            ((reps["replicate_type"] == "deletion") & reps["success"]).sum()
        )
        boot_success_rate = boot_success / N_BOOT
        del_success_rate = del_success / N_DELETE
        subtype_success_ok = (
            boot_success_rate >= MIN_SUCCESS_RATE
            and del_success_rate >= MIN_SUCCESS_RATE
        )

        if candidate_records:
            long = pd.concat(candidate_records, ignore_index=True)
        else:
            long = pd.DataFrame(columns=[
                "skeleton_key", "selected_top300", "rebuild_rank",
                "rebuild_abs_weight", "rebuild_source", "rebuild_target",
                "same_direction_as_base", "replicate_type",
                "replicate_index", "model_seed"
            ])
        long.to_parquet(subtype_dir / "candidate_rebuild_long.parquet", index=False)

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
                if len(selected) else 0.0
            )

            all_ranks = pd.to_numeric(q["rebuild_rank"], errors="coerce")
            selected_ranks = pd.to_numeric(
                selected["rebuild_rank"], errors="coerce"
            )

            row = {
                "method": "regdiffusion",
                "method_family": "diffusion_grn",
                "subtype": subtype,
                "n_samples": n,
                "small_subtype_flag": bool(n < SMALL_SUBTYPE_THRESHOLD),
                "skeleton_key": key,
                "gene_a": str(r.gene_low) if hasattr(r, "gene_low") else key.split("--")[0],
                "gene_b": str(r.gene_high) if hasattr(r, "gene_high") else key.split("--")[1],
                "base_source": str(r.source),
                "base_target": str(r.target),
                "base_weight": float(r.weight) if hasattr(r, "weight") else np.nan,
                "base_abs_weight": float(r.abs_weight),
                "candidate_rank": int(r.candidate_rank),
                "bootstrap_support": boot_support,
                "deletion_support": del_support,
                "direction_consistency": direction_consistency,
                "rebuild_rank_median_all": (
                    float(all_ranks.median()) if len(all_ranks) else np.nan
                ),
                "rebuild_rank_iqr_all": (
                    float(all_ranks.quantile(0.75) - all_ranks.quantile(0.25))
                    if len(all_ranks) else np.nan
                ),
                "rebuild_rank_median_when_selected": (
                    float(selected_ranks.median()) if len(selected_ranks) else np.nan
                ),
                "selected_rebuild_count": int(len(selected)),
                "successful_rebuild_count": int(len(q)),
                "bootstrap_success_rate": float(boot_success_rate),
                "deletion_success_rate": float(del_success_rate),
                "audit_success_rate": float(
                    (boot_success + del_success) / (N_BOOT + N_DELETE)
                ),
                "biological_sign_interpretation": False,
                "native_status": None,
            }
            rows.append(row)

        audited = pd.DataFrame(rows)
        audited["native_status"] = [
            status_for_row(r, subtype_success_ok)
            for r in audited.itertuples(index=False)
        ]

        audited.to_parquet(subtype_dir / "audited_edges.parquet", index=False)
        all_audited.append(audited)

        status_counts = audited["native_status"].value_counts().to_dict()
        summary = {
            "subtype": subtype,
            "n_samples": n,
            "small_subtype_flag": bool(n < SMALL_SUBTYPE_THRESHOLD),
            "audited_edges": int(len(audited)),
            "bootstrap_success": boot_success,
            "bootstrap_total": N_BOOT,
            "bootstrap_success_rate": float(boot_success_rate),
            "deletion_success": del_success,
            "deletion_total": N_DELETE,
            "deletion_success_rate": float(del_success_rate),
            "subtype_audit_success_gate_pass": bool(subtype_success_ok),
            "HIGH_NATIVE_RELIABILITY": int(status_counts.get("HIGH_NATIVE_RELIABILITY", 0)),
            "INTERMEDIATE_NATIVE_RELIABILITY": int(status_counts.get("INTERMEDIATE_NATIVE_RELIABILITY", 0)),
            "LOW_NATIVE_RELIABILITY": int(status_counts.get("LOW_NATIVE_RELIABILITY", 0)),
            "AUDIT_FAILED": int(status_counts.get("AUDIT_FAILED", 0)),
            "bootstrap_support_mean": float(audited["bootstrap_support"].mean()),
            "deletion_support_mean": float(audited["deletion_support"].mean()),
            "direction_consistency_mean": float(audited["direction_consistency"].mean()),
        }
        subtype_summaries.append(summary)
        print(f"[SUBTYPE {subtype}] {summary}", flush=True)

    unified = pd.concat(all_audited, ignore_index=True)
    unified.to_parquet(args.out_dir / "audited_edges.parquet", index=False)

    summary_df = pd.DataFrame(subtype_summaries)
    summary_df.to_csv(args.out_dir / "native_audit_summary.csv", index=False)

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
        "base_candidate_protocol":
            "BRCA_REGDIFFUSION_FORMAL_FULLFIT_V1_0 Top-300 skeletons/subtype",
        "audit_protocol": {
            "native_k": NATIVE_K,
            "bootstrap_rebuilds": N_BOOT,
            "sample_deletion_rebuilds": N_DELETE,
            "sample_deletion_fraction": DELETE_FRAC,
            "minimum_success_rate": MIN_SUCCESS_RATE,
            "small_subtype_threshold": SMALL_SUBTYPE_THRESHOLD,
            "high_rule":
                "bootstrap_support>=0.70 AND deletion_support>=0.80 "
                "AND direction_consistency>=0.70",
            "intermediate_rule":
                "bootstrap_support>=0.50 AND deletion_support>=0.60 "
                "AND direction_consistency>=0.50",
            "low_rule":
                "otherwise when subtype rebuild success gate passes",
            "audit_failed_rule":
                "bootstrap or deletion successful rebuild rate < 0.80",
            "biological_sign_consistency_used": False,
            "direction_consistency_definition":
                "Among successful rebuilds in which the edge re-enters Top-300, "
                "fraction retaining the base representative direction.",
            "support_denominator":
                "successful rebuilds only",
        },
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
            "memory_efficient": False,
        },
        "inputs": {
            "expression_csv": str(args.expression_csv.resolve()),
            "expression_sha256": sha256_file(args.expression_csv),
            "labels_csv": str(args.labels_csv.resolve()),
            "labels_sha256": sha256_file(args.labels_csv),
            "fullfit_dir": str(args.fullfit_dir.resolve()),
            "fullfit_manifest_sha256": (
                sha256_file(args.fullfit_dir / "run_manifest.json")
                if (args.fullfit_dir / "run_manifest.json").exists() else None
            ),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "repo": str(repo),
            "repo_pyproject_sha256": (
                sha256_file(repo / "pyproject.toml")
                if (repo / "pyproject.toml").exists() else None
            ),
        },
        "subtype_summary": subtype_summaries,
        "next_step":
            "If Native Audit completes, append RegDiffusion to the expanded "
            "registry and run the RegDiffusion-only Evidence-Aware Benchmark. "
            "Do not recompute final Graph Context/N1-CF until the 10-model set is frozen."
    }

    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# RegDiffusion Native Audit v1.0",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        "- Reference-blind: yes",
        "- Base candidates: Top-300 skeletons/subtype from frozen 1000-step full fit",
        "- Bootstrap rebuilds: 30",
        "- 20% sample-deletion rebuilds: 20",
        "- Biological activation/repression sign consistency: not used",
        "",
        "## Status rules",
        "",
        "- HIGH: bootstrap >= 0.70, deletion >= 0.80, direction >= 0.70",
        "- INTERMEDIATE: bootstrap >= 0.50, deletion >= 0.60, direction >= 0.50",
        "- LOW: otherwise, if rebuild success gate passes",
        "- AUDIT_FAILED: bootstrap or deletion rebuild success rate < 0.80",
        "",
        "## Summary",
        "",
        summary_df.to_markdown(index=False),
        "",
        "Subtype 4 is retained with `small_subtype_flag=true`; this flag does not "
        "silently relabel edges as biologically false or unreliable.",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")

    print("")
    print("[PASS] Step97 RegDiffusion Native Audit complete.")
    print(summary_df.to_string(index=False))
    print(f"Unified audited edges: {args.out_dir / 'audited_edges.parquet'}")


if __name__ == "__main__":
    main()
