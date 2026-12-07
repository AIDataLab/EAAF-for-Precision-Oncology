from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_REPO = Path("/data/WJR/gesubnet_agent/external/GRNformer")
PROTOCOL_ID = "BRCA_GRNFORMER_NATIVE_AUDIT_V1_0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(repo: Path) -> str | None:
    try:
        p = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15
        )
        if p.returncode == 0:
            return p.stdout.strip()
    except Exception:
        pass
    return None


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] > 1:
        first = str(df.columns[0]).strip().lower()
        if first in {"sample", "sample_id", "sampleid", "id", "index", "unnamed: 0"}:
            df = df.drop(columns=[df.columns[0]])
    df.columns = [str(c).strip().upper() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("Duplicate gene names.")
    df = df.apply(pd.to_numeric, errors="raise")
    if df.shape[1] != 102:
        raise ValueError(f"Expected frozen BRCA-102; got {df.shape[1]} genes.")
    return df


def read_labels(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    preferred = [
        c for c in df.columns
        if str(c).strip().lower() in {"label", "labels", "subtype", "class", "y"}
    ]
    col = preferred[0] if preferred else df.columns[-1]
    return pd.to_numeric(df[col], errors="raise").to_numpy(dtype=int)


def read_tf_list(path: Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    vals: list[str] = []
    for line in text.splitlines():
        for token in line.replace(",", " ").split():
            token = token.strip().strip('"').strip("'")
            if token:
                vals.append(token.upper())
    return sorted(set(vals))


def load_artifact_from_dir(run_dir: Path) -> dict | None:
    directed = Path(run_dir) / "scored_directed_candidates.csv"
    skeleton = Path(run_dir) / "scored_skeleton_ranking.csv"
    if not directed.exists() or not skeleton.exists():
        return None
    edges = pd.read_csv(directed)
    sk = pd.read_csv(skeleton)
    return {
        "edges": edges,
        "skeletons": sk,
        "runtime_sec": 0.0,
        "reused_cached_artifact": True,
        "scored_candidates_path": str(directed),
        "skeleton_ranking_path": str(skeleton),
    }


def top_with_ties(df: pd.DataFrame, n: int, score_col: str) -> tuple[set[str], float]:
    if len(df) < n:
        raise RuntimeError(f"Need Top-{n}, but only {len(df)} rows.")
    boundary = float(df.iloc[n - 1][score_col])
    key_col = "skeleton_key" if "skeleton_key" in df.columns else "edge_key"
    keys = set(df.loc[df[score_col] >= boundary, key_col].astype(str))
    return keys, boundary


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return float(len(a & b) / len(u)) if u else 1.0


def safe_mean(x: list[float]) -> float | None:
    return float(np.mean(x)) if x else None


def safe_std(x: list[float]) -> float | None:
    return float(np.std(x, ddof=1)) if len(x) >= 2 else (0.0 if len(x) == 1 else None)


def med_abs_shift(vals: list[float], ref: float) -> float | None:
    if not vals:
        return None
    return float(np.median(np.abs(np.asarray(vals, dtype=float) - float(ref))))


def rank_stability_local(median_abs_shift: float | None, audit_top_n: int) -> float | None:
    if median_abs_shift is None:
        return None
    return float(max(0.0, 1.0 - median_abs_shift / float(audit_top_n)))


def status_from_support(
    bootstrap_support: float | None,
    deletion_support: float | None,
    direction_consistency: float | None,
    direction_evaluable: bool,
    audit_ok: bool,
) -> str:
    if not audit_ok or bootstrap_support is None or deletion_support is None:
        return "AUDIT_FAILED"

    d_hi = (not direction_evaluable) or (
        direction_consistency is not None and direction_consistency >= 0.70
    )
    d_mid = (not direction_evaluable) or (
        direction_consistency is not None and direction_consistency >= 0.50
    )

    if bootstrap_support >= 0.70 and deletion_support >= 0.80 and d_hi:
        return "HIGH_NATIVE_RELIABILITY"
    if bootstrap_support >= 0.50 and deletion_support >= 0.60 and d_mid:
        return "INTERMEDIATE_NATIVE_RELIABILITY"
    return "LOW_NATIVE_RELIABILITY"


def direction_info(
    directed: pd.DataFrame,
    source: str,
    target: str,
) -> dict:
    """
    Determine whether both directions are admissible/scored and whether the
    full-fit direction is strictly identifiable.
    """
    m = directed.set_index("edge_key")["base_edge_score"].to_dict()
    fwd = f"{source}__TO__{target}"
    rev = f"{target}__TO__{source}"
    fwd_score = m.get(fwd)
    rev_score = m.get(rev)
    reciprocal = rev_score is not None
    if not reciprocal:
        return {
            "forward_score": float(fwd_score) if fwd_score is not None else None,
            "reverse_score": None,
            "direction_evaluable": False,
            "full_direction_tied": False,
            "full_winner": fwd,
            "full_direction_margin": None,
        }

    f = float(fwd_score)
    r = float(rev_score)
    tied = bool(f == r)
    winner = None if tied else (fwd if f > r else rev)
    return {
        "forward_score": f,
        "reverse_score": r,
        "direction_evaluable": not tied,
        "full_direction_tied": tied,
        "full_winner": winner,
        "full_direction_margin": float(abs(f - r)),
    }


def replicate_direction_winner(
    directed: pd.DataFrame,
    skeleton_row: pd.Series,
) -> tuple[str | None, bool]:
    source = str(skeleton_row["gene_a"])
    target = str(skeleton_row["gene_b"])
    scores = directed.set_index("edge_key")["base_edge_score"].to_dict()
    fwd = f"{source}__TO__{target}"
    rev = f"{target}__TO__{source}"
    if fwd not in scores or rev not in scores:
        return None, False
    f = float(scores[fwd])
    r = float(scores[rev])
    if f == r:
        return None, True
    return (fwd if f > r else rev), False


def ensure_three_file_publish_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for p in path.iterdir():
        if p.is_file() and p.name not in {
            "summary.md", "audited_edges.parquet", "run_manifest.json"
        }:
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)


def write_summary(
    path: Path,
    subtype_summaries: list[dict],
    audited: pd.DataFrame,
    params: dict,
) -> None:
    lines = []
    lines.append("# GRNFormer Native Audit Summary\n")
    lines.append(f"- Protocol: `{PROTOCOL_ID}`")
    lines.append("- Method semantics: dense TF→target scoring; no `score>0` edge-selection rule.")
    lines.append(
        f"- Audit candidate budget: Top-{params['audit_top_n']} skeletons per subtype, "
        "including all ties at the boundary."
    )
    lines.append(
        f"- Bootstrap rebuilds: {params['n_bootstrap']}; sample-deletion rebuilds: "
        f"{params['n_deletion']} at deletion fraction {params['deletion_fraction']:.2f}."
    )
    lines.append(
        f"- Benchmark diagnostic K: {params['benchmark_k']}; small subtype threshold: "
        f"{params['small_subtype_threshold']}."
    )
    lines.append(
        "- Native status uses method-aware Top-N reselection robustness. "
        "It is not biological truth and does not use the Reference Evidence Map."
    )
    lines.append("")

    hdr = (
        "| subtype | n | audit candidates | bootstrap success | deletion success | "
        "boot Top30 Jaccard | deletion Top30 Jaccard | HIGH | INTERMEDIATE | LOW |"
    )
    lines.append(hdr)
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in subtype_summaries:
        lines.append(
            f"| {s['subtype']} | {s['n_samples']} | {s['n_audit_candidates']} | "
            f"{s['bootstrap_success_rate']:.3f} | {s['deletion_success_rate']:.3f} | "
            f"{s['bootstrap_topk_jaccard_mean']:.3f} | "
            f"{s['deletion_topk_jaccard_mean']:.3f} | "
            f"{s['status_counts'].get('HIGH_NATIVE_RELIABILITY', 0)} | "
            f"{s['status_counts'].get('INTERMEDIATE_NATIVE_RELIABILITY', 0)} | "
            f"{s['status_counts'].get('LOW_NATIVE_RELIABILITY', 0)} |"
        )

    lines.append("")
    lines.append("## Interpretation boundaries\n")
    lines.append(
        "HIGH/INTERMEDIATE/LOW quantify GRNFormer-native ranking robustness under "
        "patient bootstrap and sample deletion. They do **not** mean true/partly true/false."
    )
    lines.append(
        "Direction consistency is evaluated only when both reciprocal TF→TF directions "
        "are admissible and the full-fit direction has a strict score winner. "
        "TF→non-TF orientation is structurally constrained and is not counted as learned "
        "direction evidence."
    )
    lines.append(
        "Subtype 4 is flagged as a small subtype because n<30; results are retained but "
        "should be interpreted with this sample-size warning."
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser("Formal rank-aware GRNFormer Native Audit v1.0")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--grnformer_repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--grnformer_python", default=sys.executable)
    ap.add_argument("--expression_csv", type=Path, required=True)
    ap.add_argument("--labels_csv", type=Path, required=True)
    ap.add_argument("--tf_file", type=Path, required=True)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_REPO / "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt",
    )
    ap.add_argument(
        "--step90_dir",
        type=Path,
        default=DEFAULT_ROOT / "runs/BRCA_results_expanded_v1/11_grnformer_capacity_smoke_v1_1",
        help="Optional source of already-computed full-fit subtype artifacts.",
    )
    ap.add_argument("--subtypes", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--audit_top_n", type=int, default=300)
    ap.add_argument("--benchmark_k", type=int, default=30)
    ap.add_argument("--n_bootstrap", type=int, default=30)
    ap.add_argument("--n_deletion", type=int, default=20)
    ap.add_argument("--deletion_fraction", type=float, default=0.20)
    ap.add_argument("--min_success_rate", type=float, default=0.80)
    ap.add_argument("--small_subtype_threshold", type=int, default=30)
    ap.add_argument("--base_seed", type=int, default=2024)
    ap.add_argument("--coexpression_threshold", type=float, default=0.1)
    ap.add_argument("--max_subgraph_size", type=int, default=100)
    ap.add_argument("--cuda_visible_devices", default="3")
    ap.add_argument(
        "--work_dir",
        type=Path,
        default=DEFAULT_ROOT / "runs/_work/grnformer_native_audit_v1_0",
    )
    ap.add_argument(
        "--publish_dir",
        type=Path,
        default=DEFAULT_ROOT / "runs/BRCA_results_expanded_v1/12_grnformer_native_audit_v1_0",
    )
    ap.add_argument("--cleanup_work", action="store_true")
    args = ap.parse_args()

    if args.audit_top_n < args.benchmark_k:
        raise ValueError("audit_top_n must be >= benchmark_k.")
    if not (0 < args.deletion_fraction < 1):
        raise ValueError("deletion_fraction must be in (0,1).")

    adapter_dir = Path(__file__).resolve().parents[1] / "adapters"
    bridge_dir = Path(__file__).resolve().parents[1] / "bridge"
    for p in [adapter_dir, bridge_dir]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from grnformer_native import GRNFormerAdapter
    from grnformer_bridge_v1_1 import GRNFormerConfig

    start_utc = datetime.now(timezone.utc)
    t0 = time.time()

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv)
    if len(expr) != len(labels):
        raise ValueError(f"Expression rows={len(expr)} != labels={len(labels)}")

    tfs = read_tf_list(args.tf_file)

    cfg = GRNFormerConfig(
        repo=args.grnformer_repo,
        checkpoint=args.checkpoint,
        python_executable=args.grnformer_python,
        coexpression_threshold=args.coexpression_threshold,
        max_subgraph_size=args.max_subgraph_size,
        cuda_visible_devices=args.cuda_visible_devices,
        omp_threads=1,
    )
    adapter = GRNFormerAdapter(cfg)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    ensure_three_file_publish_dir(args.publish_dir)

    all_rows = []
    subtype_summaries = []
    failures = []

    for subtype in args.subtypes:
        idx = np.where(labels == subtype)[0]
        X = expr.iloc[idx].reset_index(drop=True)
        n = len(X)
        small_subtype = bool(n < args.small_subtype_threshold)
        subtype_work = args.work_dir / f"subtype_{subtype}"
        subtype_work.mkdir(parents=True, exist_ok=True)

        print(f"\n=== subtype={subtype} n={n} small={small_subtype} ===", flush=True)

        # Reuse Step90 full fit when available; otherwise rebuild.
        step90_sub = args.step90_dir / f"subtype_{subtype}"
        full = load_artifact_from_dir(step90_sub)
        if full is None:
            full_run = subtype_work / "full"
            full = load_artifact_from_dir(full_run)
            if full is None:
                full = adapter.build_network(X, tfs, full_run)
        else:
            print(f"[REUSE] full fit from {step90_sub}", flush=True)

        full_edges = full["edges"].copy()
        full_sk = full["skeletons"].copy()
        if len(full_sk) < args.audit_top_n:
            raise RuntimeError(
                f"Subtype {subtype}: only {len(full_sk)} skeletons; "
                f"cannot audit Top-{args.audit_top_n}."
            )

        candidates, boundary_score = adapter.extract_candidates(full, args.audit_top_n)
        full_topk, full_topk_boundary = top_with_ties(
            full_sk, args.benchmark_k, "skeleton_score"
        )
        full_topn, _ = top_with_ties(full_sk, args.audit_top_n, "skeleton_score")

        # Per-candidate accumulators keyed by skeleton_key.
        acc = {}
        for _, row in candidates.iterrows():
            key = str(row["skeleton_key"])
            d = direction_info(full_edges, str(row["gene_a"]), str(row["gene_b"]))
            acc[key] = {
                "row": row.to_dict(),
                "direction": d,
                "boot_score": [],
                "boot_rank": [],
                "boot_selected": [],
                "boot_direction_match": [],
                "boot_direction_tie": [],
                "del_score": [],
                "del_rank": [],
                "del_selected": [],
                "del_direction_match": [],
                "del_direction_tie": [],
            }

        boot_success = 0
        deletion_success = 0
        boot_topk_jaccard = []
        boot_topn_jaccard = []
        del_topk_jaccard = []
        del_topn_jaccard = []

        # Bootstrap rebuilds.
        for b in range(args.n_bootstrap):
            seed = int(args.base_seed + subtype * 100000 + 1000 + b)
            rng = np.random.default_rng(seed)
            sampled = rng.integers(0, n, size=n)
            Xb = X.iloc[sampled].reset_index(drop=True)
            rdir = subtype_work / "bootstrap" / f"b{b:03d}_seed{seed}"

            try:
                art = load_artifact_from_dir(rdir)
                if art is None:
                    art = adapter.build_network(Xb, tfs, rdir)
                rep_sk = art["skeletons"].copy()
                rep_edges = art["edges"].copy()
                rep_topk, _ = top_with_ties(rep_sk, args.benchmark_k, "skeleton_score")
                rep_topn, _ = top_with_ties(rep_sk, args.audit_top_n, "skeleton_score")
                boot_topk_jaccard.append(jaccard(full_topk, rep_topk))
                boot_topn_jaccard.append(jaccard(full_topn, rep_topn))

                sk_map = rep_sk.set_index("skeleton_key").to_dict("index")
                for key, a in acc.items():
                    rr = sk_map.get(key)
                    if rr is not None:
                        a["boot_score"].append(float(rr["skeleton_score"]))
                        a["boot_rank"].append(float(rr["skeleton_rank"]))
                        a["boot_selected"].append(key in rep_topn)
                    else:
                        a["boot_selected"].append(False)

                    if a["direction"]["direction_evaluable"]:
                        winner, tied = replicate_direction_winner(
                            rep_edges, pd.Series(a["row"])
                        )
                        a["boot_direction_tie"].append(bool(tied))
                        if not tied and winner is not None:
                            a["boot_direction_match"].append(
                                winner == a["direction"]["full_winner"]
                            )
                boot_success += 1
                print(f"[BOOT OK] subtype={subtype} {b+1}/{args.n_bootstrap}", flush=True)
            except Exception as e:
                failures.append({
                    "subtype": int(subtype),
                    "phase": "bootstrap",
                    "replicate": int(b),
                    "seed": seed,
                    "error": repr(e),
                })
                print(f"[BOOT FAIL] subtype={subtype} b={b}: {e}", flush=True)

        # Sample-deletion rebuilds.
        n_keep = max(2, int(round(n * (1.0 - args.deletion_fraction))))
        for d_idx in range(args.n_deletion):
            seed = int(args.base_seed + subtype * 100000 + 50000 + d_idx)
            rng = np.random.default_rng(seed)
            keep_idx = np.sort(rng.choice(n, size=n_keep, replace=False))
            Xd = X.iloc[keep_idx].reset_index(drop=True)
            rdir = subtype_work / "deletion" / f"d{d_idx:03d}_seed{seed}"

            try:
                art = load_artifact_from_dir(rdir)
                if art is None:
                    art = adapter.build_network(Xd, tfs, rdir)
                rep_sk = art["skeletons"].copy()
                rep_edges = art["edges"].copy()
                rep_topk, _ = top_with_ties(rep_sk, args.benchmark_k, "skeleton_score")
                rep_topn, _ = top_with_ties(rep_sk, args.audit_top_n, "skeleton_score")
                del_topk_jaccard.append(jaccard(full_topk, rep_topk))
                del_topn_jaccard.append(jaccard(full_topn, rep_topn))

                sk_map = rep_sk.set_index("skeleton_key").to_dict("index")
                for key, a in acc.items():
                    rr = sk_map.get(key)
                    if rr is not None:
                        a["del_score"].append(float(rr["skeleton_score"]))
                        a["del_rank"].append(float(rr["skeleton_rank"]))
                        a["del_selected"].append(key in rep_topn)
                    else:
                        a["del_selected"].append(False)

                    if a["direction"]["direction_evaluable"]:
                        winner, tied = replicate_direction_winner(
                            rep_edges, pd.Series(a["row"])
                        )
                        a["del_direction_tie"].append(bool(tied))
                        if not tied and winner is not None:
                            a["del_direction_match"].append(
                                winner == a["direction"]["full_winner"]
                            )
                deletion_success += 1
                print(
                    f"[DEL OK] subtype={subtype} {d_idx+1}/{args.n_deletion}",
                    flush=True,
                )
            except Exception as e:
                failures.append({
                    "subtype": int(subtype),
                    "phase": "deletion",
                    "replicate": int(d_idx),
                    "seed": seed,
                    "error": repr(e),
                })
                print(f"[DEL FAIL] subtype={subtype} d={d_idx}: {e}", flush=True)

        boot_success_rate = boot_success / args.n_bootstrap if args.n_bootstrap else 1.0
        del_success_rate = (
            deletion_success / args.n_deletion if args.n_deletion else 1.0
        )
        audit_ok = (
            boot_success_rate >= args.min_success_rate
            and del_success_rate >= args.min_success_rate
        )

        subtype_rows = []
        for key, a in acc.items():
            r = a["row"]
            d = a["direction"]
            boot_support = (
                float(np.mean(a["boot_selected"])) if a["boot_selected"] else None
            )
            del_support = (
                float(np.mean(a["del_selected"])) if a["del_selected"] else None
            )

            boot_dir_cons = (
                float(np.mean(a["boot_direction_match"]))
                if a["boot_direction_match"] else None
            )
            del_dir_cons = (
                float(np.mean(a["del_direction_match"]))
                if a["del_direction_match"] else None
            )

            # Conservative combined direction consistency across successful
            # bootstrap + deletion non-tied evaluations.
            dir_vals = (
                [float(x) for x in a["boot_direction_match"]]
                + [float(x) for x in a["del_direction_match"]]
            )
            direction_consistency = float(np.mean(dir_vals)) if dir_vals else None

            b_shift = med_abs_shift(a["boot_rank"], float(r["skeleton_rank"]))
            d_shift = med_abs_shift(a["del_rank"], float(r["skeleton_rank"]))

            status = status_from_support(
                boot_support,
                del_support,
                direction_consistency,
                bool(d["direction_evaluable"]),
                audit_ok,
            )

            out = {
                "method": "grnformer",
                "method_family": "pretrained_gnn_grn",
                "method_subfamily": "graph_transformer",
                "information_condition": (
                    "external_supervised_pretraining_plus_target_expression"
                ),
                "subtype": int(subtype),
                "n_samples": int(n),
                "small_subtype": small_subtype,
                "gene_a": str(r["gene_a"]),
                "gene_b": str(r["gene_b"]),
                "directed": True,
                "skeleton_key": key,
                "representative_direction": str(r["representative_direction"]),
                "base_edge_score": float(r["skeleton_score"]),
                "base_edge_score_type": "max_grnformer_probability_over_directions",
                "full_skeleton_rank": int(r["skeleton_rank"]),
                "audit_candidate_target_n": int(args.audit_top_n),
                "audit_boundary_score": float(boundary_score),
                "boundary_ties_inclusive": True,
                "full_forward_score": d["forward_score"],
                "full_reverse_score": d["reverse_score"],
                "direction_evaluable": bool(d["direction_evaluable"]),
                "full_direction_tied": bool(d["full_direction_tied"]),
                "full_direction_margin": d["full_direction_margin"],
                "bootstrap_success_rate": float(boot_success_rate),
                "deletion_success_rate": float(del_success_rate),
                "bootstrap_topn_reselection": boot_support,
                "deletion_topn_reselection": del_support,
                "bootstrap_score_mean": safe_mean(a["boot_score"]),
                "bootstrap_score_std": safe_std(a["boot_score"]),
                "bootstrap_rank_mean": safe_mean(a["boot_rank"]),
                "bootstrap_rank_std": safe_std(a["boot_rank"]),
                "bootstrap_rank_median_abs_shift": b_shift,
                "bootstrap_rank_stability_local": rank_stability_local(
                    b_shift, args.audit_top_n
                ),
                "deletion_score_mean": safe_mean(a["del_score"]),
                "deletion_score_std": safe_std(a["del_score"]),
                "deletion_rank_mean": safe_mean(a["del_rank"]),
                "deletion_rank_std": safe_std(a["del_rank"]),
                "deletion_rank_median_abs_shift": d_shift,
                "deletion_rank_stability_local": rank_stability_local(
                    d_shift, args.audit_top_n
                ),
                "bootstrap_direction_consistency": boot_dir_cons,
                "deletion_direction_consistency": del_dir_cons,
                "direction_consistency": direction_consistency,
                "bootstrap_direction_tie_rate": (
                    float(np.mean(a["boot_direction_tie"]))
                    if a["boot_direction_tie"] else None
                ),
                "deletion_direction_tie_rate": (
                    float(np.mean(a["del_direction_tie"]))
                    if a["del_direction_tie"] else None
                ),
                "native_status": status,
                "status_rule_version": "GRNFORMER_RANK_AWARE_V1_0",
                "reference_used_in_native_audit": False,
            }
            subtype_rows.append(out)
            all_rows.append(out)

        st_df = pd.DataFrame(subtype_rows)
        status_counts = st_df["native_status"].value_counts().to_dict()
        subtype_summaries.append({
            "subtype": int(subtype),
            "n_samples": int(n),
            "small_subtype": small_subtype,
            "n_full_scored_skeletons": int(len(full_sk)),
            "n_audit_candidates": int(len(candidates)),
            "audit_boundary_score": float(boundary_score),
            "benchmark_topk_boundary_score": float(full_topk_boundary),
            "bootstrap_success_rate": float(boot_success_rate),
            "deletion_success_rate": float(del_success_rate),
            "bootstrap_topk_jaccard_mean": float(np.mean(boot_topk_jaccard))
                if boot_topk_jaccard else float("nan"),
            "bootstrap_topn_jaccard_mean": float(np.mean(boot_topn_jaccard))
                if boot_topn_jaccard else float("nan"),
            "deletion_topk_jaccard_mean": float(np.mean(del_topk_jaccard))
                if del_topk_jaccard else float("nan"),
            "deletion_topn_jaccard_mean": float(np.mean(del_topn_jaccard))
                if del_topn_jaccard else float("nan"),
            "status_counts": {str(k): int(v) for k, v in status_counts.items()},
            "audit_ok": bool(audit_ok),
        })

    audited = pd.DataFrame(all_rows)

    # Deterministic row ordering.
    audited = audited.sort_values(
        ["subtype", "full_skeleton_rank", "skeleton_key"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    audited_path = args.publish_dir / "audited_edges.parquet"
    try:
        audited.to_parquet(audited_path, index=False)
    except Exception as e:
        raise RuntimeError(
            "Failed to write audited_edges.parquet. Install pyarrow in the current "
            f"environment. Original error: {e}"
        ) from e

    params = {
        "audit_top_n": int(args.audit_top_n),
        "benchmark_k": int(args.benchmark_k),
        "n_bootstrap": int(args.n_bootstrap),
        "n_deletion": int(args.n_deletion),
        "deletion_fraction": float(args.deletion_fraction),
        "min_success_rate": float(args.min_success_rate),
        "small_subtype_threshold": int(args.small_subtype_threshold),
        "base_seed": int(args.base_seed),
        "coexpression_threshold": float(args.coexpression_threshold),
        "max_subgraph_size": int(args.max_subgraph_size),
        "boundary_ties_inclusive": True,
    }

    summary_path = args.publish_dir / "summary.md"
    write_summary(summary_path, subtype_summaries, audited, params)

    end_utc = datetime.now(timezone.utc)
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": end_utc.isoformat(),
        "started_at_utc": start_utc.isoformat(),
        "runtime_sec": float(time.time() - t0),
        "method_metadata": adapter.method_metadata(),
        "candidate_semantics": {
            "model_type": "dense_edge_scoring",
            "audit_unit": "skeleton",
            "audit_candidate_rule": (
                "Top-N skeletons by max reciprocal-direction GRNFormer score, "
                "including all ties at Nth boundary"
            ),
            "edge_existence_threshold": None,
            "direction_preserved_as_attribute": True,
        },
        "native_status_rules": {
            "HIGH_NATIVE_RELIABILITY": (
                "bootstrap_topn_reselection>=0.70 AND "
                "deletion_topn_reselection>=0.80 AND "
                "(direction not evaluable OR direction_consistency>=0.70)"
            ),
            "INTERMEDIATE_NATIVE_RELIABILITY": (
                "bootstrap_topn_reselection>=0.50 AND "
                "deletion_topn_reselection>=0.60 AND "
                "(direction not evaluable OR direction_consistency>=0.50)"
            ),
            "LOW_NATIVE_RELIABILITY": "otherwise when audit success rate is sufficient",
            "AUDIT_FAILED": "bootstrap or deletion successful-rebuild rate below min_success_rate",
        },
        "parameters": params,
        "subtype_summaries": subtype_summaries,
        "failures": failures,
        "inputs": {
            "expression_csv": str(args.expression_csv.resolve()),
            "expression_sha256": sha256_file(args.expression_csv),
            "labels_csv": str(args.labels_csv.resolve()),
            "labels_sha256": sha256_file(args.labels_csv),
            "tf_file": str(args.tf_file.resolve()),
            "tf_file_sha256": sha256_file(args.tf_file),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "grnformer_repo": str(args.grnformer_repo.resolve()),
            "grnformer_git_commit": git_commit(args.grnformer_repo),
            "step90_dir": str(args.step90_dir.resolve()),
        },
        "compatibility_patches": [
            {
                "file": "src/datamodules/grn_dataset_inference.py",
                "change": "torch.load(..., weights_only=False)",
                "reason": "PyTorch>=2.6 compatibility for locally generated PyG cache",
                "scientific_behavior_changed": False,
            }
        ],
        "resource_firewall": {
            "reference_evidence_map_used": False,
            "dream_truth_used": False,
            "candidate_threshold_tuned_from_reference": False,
        },
        "formal_outputs": [
            "summary.md",
            "audited_edges.parquet",
            "run_manifest.json",
        ],
    }
    manifest_path = args.publish_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    if args.cleanup_work:
        shutil.rmtree(args.work_dir, ignore_errors=True)

    print("\n[DONE]")
    print(f"  {summary_path}")
    print(f"  {audited_path}")
    print(f"  {manifest_path}")
    print(f"  audited rows: {len(audited)}")
    print(f"  failures: {len(failures)}")


if __name__ == "__main__":
    main()
