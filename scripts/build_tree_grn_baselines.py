#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from arboreto.algo import genie3, grnboost2
from distributed import Client, LocalCluster


VALID_METHODS = {"genie3", "grnboost2"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(obj, path: Path):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def call_arboreto(func, expression, genes, client, seed):
    """Pass only parameters supported by the installed arboreto version."""
    sig = inspect.signature(func)
    kwargs = {}
    candidates = {
        "expression_data": expression,
        "gene_names": genes,
        "tf_names": "all",
        "client_or_address": client,
        "seed": int(seed),
        "verbose": False,
    }
    for key, value in candidates.items():
        if key in sig.parameters:
            kwargs[key] = value
    return func(**kwargs)


def normalize_network(raw: pd.DataFrame, genes: list[str], method: str) -> pd.DataFrame:
    table = raw.copy()

    regulator_col = None
    target_col = None
    importance_col = None
    for c in ["TF", "tf", "regulator", "Regulator"]:
        if c in table.columns:
            regulator_col = c
            break
    for c in ["target", "Target"]:
        if c in table.columns:
            target_col = c
            break
    for c in ["importance", "Importance", "importance_raw"]:
        if c in table.columns:
            importance_col = c
            break

    if regulator_col is None or target_col is None or importance_col is None:
        raise RuntimeError(
            f"{method}: unsupported arboreto output columns: {list(table.columns)}"
        )

    table = table.rename(
        columns={
            regulator_col: "regulator",
            target_col: "target",
            importance_col: "importance_raw",
        }
    )[["regulator", "target", "importance_raw"]].copy()

    table["regulator"] = table["regulator"].astype(str).str.strip().str.upper()
    table["target"] = table["target"].astype(str).str.strip().str.upper()
    table["importance_raw"] = pd.to_numeric(
        table["importance_raw"], errors="raise"
    ).astype(float)

    gene_set = set(genes)
    table = table[
        table["regulator"].isin(gene_set)
        & table["target"].isin(gene_set)
        & table["regulator"].ne(table["target"])
    ].copy()

    if not np.isfinite(table["importance_raw"].to_numpy()).all():
        raise RuntimeError(f"{method}: non-finite importance values.")
    if table.duplicated(["regulator", "target"]).any():
        raise RuntimeError(f"{method}: duplicate directed pairs.")

    # Preserve zero-valued edges if arboreto returns them. For GRNBoost2 the
    # historical full network consisted of returned links; for GENIE3 all
    # directed non-self pairs were historically returned.
    table = table.sort_values(
        ["target", "importance_raw", "regulator"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    target_sum = table.groupby("target")["importance_raw"].transform("sum")
    bad_target = table.loc[target_sum <= 0, "target"].unique().tolist()
    if bad_target:
        raise RuntimeError(
            f"{method}: targets have non-positive total importance: {bad_target[:20]}"
        )
    table["importance_target_normalized"] = (
        table["importance_raw"] / target_sum
    )
    table["rank_within_target"] = (
        table.groupby("target", sort=False).cumcount() + 1
    ).astype(int)

    # Global rank is descriptive only; target-wise rank defines candidates.
    global_order = table.sort_values(
        ["importance_raw", "target", "regulator"],
        ascending=[False, True, True],
        kind="mergesort",
    ).index
    rank_map = pd.Series(
        np.arange(1, len(table) + 1, dtype=int),
        index=global_order,
    )
    table["rank_global"] = rank_map.loc[table.index].to_numpy(dtype=int)

    table["edge_key"] = table["regulator"] + "__TO__" + table["target"]
    return table[
        [
            "regulator",
            "target",
            "importance_raw",
            "importance_target_normalized",
            "rank_within_target",
            "rank_global",
            "edge_key",
        ]
    ].copy()


def baseline_complete(final_dir: Path, candidate_k: int, gene_count: int) -> bool:
    n = final_dir / "full_directed_network.parquet"
    c = final_dir / "candidate_edges_per_target.parquet"
    m = final_dir / "baseline_manifest.json"
    if not (n.is_file() and c.is_file() and m.is_file()):
        return False
    try:
        cand = pd.read_parquet(c)
        if len(cand) != int(candidate_k) * int(gene_count):
            return False
        if cand["target"].nunique() != int(gene_count):
            return False
        if not pd.to_numeric(
            cand["rank_within_target"], errors="raise"
        ).between(1, candidate_k).all():
            return False
    except Exception:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--expression_csv", type=Path, required=True)
    ap.add_argument("--labels_csv", type=Path, required=True)
    ap.add_argument("--baseline_root", type=Path, required=True)
    ap.add_argument(
        "--methods",
        default="genie3,grnboost2",
        help="Comma separated: genie3,grnboost2",
    )
    ap.add_argument("--subtype", default="all")
    ap.add_argument("--candidate_per_target", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--n_workers", type=int, default=4)
    ap.add_argument("--threads_per_worker", type=int, default=1)
    ap.add_argument("--memory_limit", default="4GB")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dataset = args.dataset.upper()
    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    baseline_root = args.baseline_root.resolve()
    baseline_root.mkdir(parents=True, exist_ok=True)

    expr = pd.read_csv(expression_csv)
    labels = pd.read_csv(labels_csv)
    if "sample_id" not in expr.columns:
        raise RuntimeError("expression_csv lacks sample_id")
    if not {"sample_id", "subtype"}.issubset(labels.columns):
        raise RuntimeError("labels_csv lacks sample_id/subtype")
    if expr["sample_id"].astype(str).tolist() != labels["sample_id"].astype(str).tolist():
        raise RuntimeError("expression/labels sample order mismatch")

    genes = [str(c).strip().upper() for c in expr.columns if c != "sample_id"]
    X = expr.drop(columns=["sample_id"]).copy()
    X.columns = genes
    X = X.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise RuntimeError("Expression contains non-finite values.")

    methods = [x.strip().lower() for x in args.methods.split(",") if x.strip()]
    invalid = sorted(set(methods) - VALID_METHODS)
    if invalid:
        raise ValueError(f"Unsupported methods: {invalid}")

    subtype_values = sorted(
        pd.to_numeric(labels["subtype"], errors="raise").astype(int).unique().tolist()
    )
    subtypes = subtype_values if args.subtype == "all" else [int(args.subtype)]

    summary_rows = []
    print("=" * 100, flush=True)
    print("Generic Tree-GRN baseline build", flush=True)
    print("Dataset:", dataset, flush=True)
    print("Genes:", len(genes), flush=True)
    print("Subtypes:", subtypes, flush=True)
    print("Methods:", methods, flush=True)
    print("=" * 100, flush=True)

    for method in methods:
        for subtype in subtypes:
            final_dir = (
                baseline_root / method / f"subtype_{subtype}" / "final"
            )
            if (
                not args.force
                and baseline_complete(
                    final_dir, args.candidate_per_target, len(genes)
                )
            ):
                print(
                    f"[SKIP] {method} subtype={subtype}: baseline complete {final_dir}",
                    flush=True,
                )
                manifest = json.loads(
                    (final_dir / "baseline_manifest.json").read_text(encoding="utf-8")
                )
                summary_rows.append(
                    {
                        "method": method,
                        "subtype": subtype,
                        "status": "REUSED",
                        "n_samples": manifest.get("n_samples"),
                        "n_genes": manifest.get("n_genes"),
                        "full_edges": manifest.get("full_edges"),
                        "candidate_edges": manifest.get("candidate_edges"),
                        "output_dir": str(final_dir),
                    }
                )
                continue

            mask = pd.to_numeric(labels["subtype"], errors="raise").astype(int).eq(subtype)
            Xs = X.loc[mask.to_numpy()].reset_index(drop=True)
            variances = Xs.var(axis=0, ddof=0)
            zero = variances[variances <= 1e-12].index.tolist()
            if zero:
                raise RuntimeError(
                    f"{dataset} {method} subtype={subtype}: zero-variance genes remain: "
                    + ", ".join(zero[:30])
                )
            if len(Xs) < 6:
                raise RuntimeError(f"subtype={subtype}: too few samples {len(Xs)}")

            final_dir.mkdir(parents=True, exist_ok=True)
            method_seed = (
                int(args.seed)
                + int(subtype) * 10007
                + (500003 if method == "genie3" else 0)
            )

            print(
                f"[BUILD] method={method} subtype={subtype} "
                f"samples={len(Xs)} genes={len(genes)} seed={method_seed}",
                flush=True,
            )
            t0 = time.time()

            cluster = LocalCluster(
                n_workers=int(args.n_workers),
                threads_per_worker=int(args.threads_per_worker),
                processes=True,
                memory_limit=str(args.memory_limit),
                dashboard_address=None,
            )
            client = Client(cluster)
            try:
                raw = call_arboreto(
                    genie3 if method == "genie3" else grnboost2,
                    Xs,
                    genes,
                    client,
                    method_seed,
                )
            finally:
                client.close()
                cluster.close()

            network = normalize_network(raw, genes, method)
            target_count = int(network["target"].nunique())
            if target_count != len(genes):
                missing = sorted(set(genes) - set(network["target"]))
                raise RuntimeError(
                    f"{method} subtype={subtype}: target coverage "
                    f"{target_count}/{len(genes)}, missing={missing[:20]}"
                )

            candidates = network[
                network["rank_within_target"] <= int(args.candidate_per_target)
            ].copy()
            expected = len(genes) * int(args.candidate_per_target)
            if len(candidates) != expected:
                per_target = candidates.groupby("target").size()
                bad = per_target[per_target.ne(args.candidate_per_target)].to_dict()
                raise RuntimeError(
                    f"{method} subtype={subtype}: candidates={len(candidates)} "
                    f"expected={expected}; bad targets={bad}"
                )

            network.to_parquet(
                final_dir / "full_directed_network.parquet", index=False
            )
            network.to_csv(
                final_dir / "full_directed_network.csv", index=False
            )
            candidates.to_parquet(
                final_dir / "candidate_edges_per_target.parquet", index=False
            )
            candidates.to_csv(
                final_dir / "candidate_edges_per_target.csv", index=False
            )

            elapsed = time.time() - t0
            manifest = {
                "stage": "TREE_GRN_DATASET_BASELINE_V1_0",
                "created_utc": utc_now(),
                "dataset": dataset,
                "method": method,
                "subtype": int(subtype),
                "n_samples": int(len(Xs)),
                "n_genes": int(len(genes)),
                "regulator_mode": "all_genes",
                "candidate_per_target": int(args.candidate_per_target),
                "seed": int(method_seed),
                "full_edges": int(len(network)),
                "returned_target_count": int(network["target"].nunique()),
                "returned_regulator_count": int(network["regulator"].nunique()),
                "candidate_edges": int(len(candidates)),
                "candidate_target_coverage": int(candidates["target"].nunique()),
                "self_loops": int(
                    network["regulator"].eq(network["target"]).sum()
                ),
                "duplicate_directed_edges": int(
                    network.duplicated(["regulator", "target"]).sum()
                ),
                "elapsed_seconds": float(elapsed),
                "inputs": {
                    "expression_csv": str(expression_csv),
                    "expression_sha256": sha256(expression_csv),
                    "labels_csv": str(labels_csv),
                    "labels_sha256": sha256(labels_csv),
                },
                "versions": {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                },
                "interpretation_boundary": (
                    "Tree-GRN edge direction is predictive/auxiliary and does not "
                    "establish biological causality or activation/repression sign."
                ),
            }
            write_json(manifest, final_dir / "baseline_manifest.json")

            report = [
                f"# {method.upper()} Dataset Baseline",
                "",
                f"- Dataset: `{dataset}`",
                f"- Subtype: `{subtype}`",
                f"- Samples: `{len(Xs)}`",
                f"- Genes: `{len(genes)}`",
                "- Regulator mode: `all_genes`",
                f"- Random seed: `{method_seed}`",
                f"- Returned directed links: `{len(network)}`",
                f"- Candidate edges: `{len(candidates)}`",
                f"- Candidate target coverage: `{candidates['target'].nunique()}`",
                f"- Runtime seconds: `{elapsed:.3f}`",
                "",
                "## Interpretation boundary",
                "",
                "Directed scores are predictive feature-importance relationships; "
                "they are not causal direction and do not encode activation/repression.",
                "",
            ]
            (final_dir / "baseline_report.md").write_text(
                "\n".join(report), encoding="utf-8"
            )

            summary_rows.append(
                {
                    "method": method,
                    "subtype": subtype,
                    "status": "COMPLETED",
                    "n_samples": len(Xs),
                    "n_genes": len(genes),
                    "full_edges": len(network),
                    "candidate_edges": len(candidates),
                    "output_dir": str(final_dir),
                }
            )
            print(
                f"[OK] {method} subtype={subtype} full={len(network)} "
                f"candidate={len(candidates)}",
                flush=True,
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        baseline_root / "tree_grn_baseline_inventory.csv", index=False
    )
    write_json(
        {
            "stage": "TREE_GRN_DATASET_BASELINE_V1_0",
            "created_utc": utc_now(),
            "dataset": dataset,
            "methods": methods,
            "subtypes": subtypes,
            "gene_count": len(genes),
            "candidate_per_target": int(args.candidate_per_target),
            "status": "PASS",
            "rows": summary_rows,
        },
        baseline_root / "tree_grn_baseline_manifest.json",
    )
    print("=" * 100, flush=True)
    print("[DONE] TREE_GRN_DATASET_BASELINE_PASS", flush=True)
    print("[OUTPUT]", baseline_root, flush=True)


if __name__ == "__main__":
    main()
