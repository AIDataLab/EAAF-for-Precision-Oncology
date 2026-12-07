#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def read_gene_universe(path: Path) -> list[str]:
    genes = [x.strip().upper() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not genes:
        raise RuntimeError(f"Empty analysis gene universe: {path}")
    if len(genes) != len(set(genes)):
        raise RuntimeError(f"Duplicate genes in analysis universe: {path}")
    return genes


def resolve_endpoints(df: pd.DataFrame) -> tuple[str, str]:
    for a, b in [
        ("source_gene", "target_gene"),
        ("gene_a", "gene_b"),
        ("source", "target"),
        ("regulator", "target"),
    ]:
        if a in df.columns and b in df.columns:
            return a, b
    raise KeyError(
        "Cannot resolve GeSuBNet endpoint columns. Expected source_gene/target_gene "
        "(preferred) or another recognized endpoint pair."
    )


def canonical_key(a: str, b: str) -> str:
    a = str(a).strip().upper()
    b = str(b).strip().upper()
    return f"{a}--{b}" if a <= b else f"{b}--{a}"


def rank_series(df: pd.DataFrame) -> pd.Series:
    for c in ["rank", "candidate_rank", "target_rank", "edge_rank"]:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="raise").astype(int)
    return pd.Series(np.arange(1, len(df) + 1), index=df.index, dtype=int)


def discover_source(candidate_root: Path, subtype: int, k: int) -> tuple[Path, str]:
    gdir = candidate_root / "gesubnet"
    ranked = gdir / f"subtype_{subtype}_ranked_edges.csv"
    topk = gdir / f"subtype_{subtype}_candidate_edges_top{k}.csv"
    if ranked.is_file():
        return ranked, "RANKED_ELIGIBILITY_REFILL"
    if topk.is_file():
        return topk, "TOPK_REUSE_IF_FULLY_ELIGIBLE"
    raise FileNotFoundError(
        f"Subtype {subtype}: neither ranked nor Top-{k} GeSuBNet candidate file exists under {gdir}. "
        "Provide the dataset-specific candidate root; candidate scores/ranking will not be regenerated here."
    )


def prepare_one(
    *,
    candidate_root: Path,
    staging_root: Path,
    subtype: int,
    k: int,
    allowed: set[str],
    asset_gene_to_idx: dict[str, int],
) -> dict[str, Any]:
    src, mode = discover_source(candidate_root, subtype, k)
    df = pd.read_csv(src)
    if df.empty:
        raise RuntimeError(f"Empty candidate source: {src}")
    a_col, b_col = resolve_endpoints(df)
    a = df[a_col].astype(str).str.strip().str.upper()
    b = df[b_col].astype(str).str.strip().str.upper()
    if (a == b).any():
        # Self edges are not part of the undirected GeSuBNet candidate contract.
        df = df.loc[a.ne(b)].copy()
        a = df[a_col].astype(str).str.strip().str.upper()
        b = df[b_col].astype(str).str.strip().str.upper()

    df["_source_gene_norm"] = a
    df["_target_gene_norm"] = b
    df["_original_rank"] = rank_series(df)
    df["_skeleton_key"] = [canonical_key(x, y) for x, y in zip(a, b)]
    df = df.sort_values(["_original_rank", "_skeleton_key"], kind="mergesort")
    df = df.drop_duplicates("_skeleton_key", keep="first")

    eligible = df[
        df["_source_gene_norm"].isin(allowed)
        & df["_target_gene_norm"].isin(allowed)
    ].copy()

    if mode == "TOPK_REUSE_IF_FULLY_ELIGIBLE":
        # With only a truncated Top-K source, filtering away any row would require a deeper
        # ranked list to know the next eligible candidate.  Reuse is safe only when every
        # source row remains eligible; the source itself may legitimately contain < K rows
        # when the method-native generated network has limited capacity.
        if len(eligible) != len(df):
            raise RuntimeError(
                f"RANKED_REFILL_REQUIRED: subtype {subtype} truncated candidate source loses rows after "
                f"expression-supported filter ({len(eligible)}/{len(df)}), but no deeper ranked list is available: {src}"
            )
        selected = eligible.head(k).copy()
    else:
        selected = eligible.head(k).copy()

    if len(selected) <= 0:
        raise RuntimeError(
            f"Subtype {subtype}: zero eligible unique GeSuBNet edges remain after expression-supported filtering."
        )
    effective_k = int(len(selected))
    capacity_limited = bool(effective_k < int(k))

    # Validate endpoints against immutable asset node names and rewrite asset indices.
    missing_asset = sorted(
        (set(selected["_source_gene_norm"]) | set(selected["_target_gene_norm"]))
        - set(asset_gene_to_idx)
    )
    if missing_asset:
        raise RuntimeError(
            f"Subtype {subtype}: eligible candidates absent from GeSuBNet asset gene_names.npy: {missing_asset[:20]}"
        )

    # Preserve all original columns but normalize the endpoint fields used by the engine.
    selected["source_gene"] = selected["_source_gene_norm"]
    selected["target_gene"] = selected["_target_gene_norm"]
    selected["source_idx"] = selected["source_gene"].map(asset_gene_to_idx).astype(int)
    selected["target_idx"] = selected["target_gene"].map(asset_gene_to_idx).astype(int)
    selected["rank"] = selected["_original_rank"].astype(int)
    selected["target_rank"] = selected["rank"]
    selected["candidate_rank"] = selected["rank"]

    selected = selected.drop(
        columns=["_source_gene_norm", "_target_gene_norm", "_original_rank", "_skeleton_key"],
        errors="ignore",
    )

    out = staging_root / "gesubnet" / f"subtype_{subtype}_candidate_edges_top{k}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out, index=False)

    return {
        "subtype": int(subtype),
        "source": str(src.resolve()),
        "source_sha256": sha256(src),
        "source_mode": mode,
        "source_rows": int(len(df)),
        "eligible_rows": int(len(eligible)),
        "requested_top_k": int(k),
        "effective_top_k": int(effective_k),
        "capacity_limited": bool(capacity_limited),
        "selected_rows": int(len(selected)),
        "selected_original_rank_min": int(selected["rank"].min()),
        "selected_original_rank_max": int(selected["rank"].max()),
        "output": str(out.resolve()),
        "output_sha256": sha256(out),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--asset_dir", type=Path, required=True)
    ap.add_argument("--candidate_root", type=Path, required=True)
    ap.add_argument("--gene_universe", type=Path, required=True)
    ap.add_argument("--subtypes", type=int, nargs="+", required=True)
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--out_dir", type=Path, required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    asset_dir = args.asset_dir.resolve()
    candidate_root = args.candidate_root.resolve()
    universe_path = args.gene_universe.resolve()
    out_dir = args.out_dir.resolve()
    gene_names_path = asset_dir / "global" / "gene_names.npy"
    for p in [asset_dir, candidate_root, universe_path, gene_names_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    asset_genes = [str(x).strip().upper() for x in np.load(gene_names_path, allow_pickle=True).tolist()]
    if len(asset_genes) != len(set(asset_genes)):
        raise RuntimeError(f"Duplicate GeSuBNet asset gene names: {gene_names_path}")
    gene_to_idx = {g: i for i, g in enumerate(asset_genes)}
    analysis_genes = read_gene_universe(universe_path)
    outside_asset = sorted(set(analysis_genes) - set(asset_genes))
    if outside_asset:
        raise RuntimeError(
            f"Frozen analysis universe is not a subset of GeSuBNet asset genes: {outside_asset[:20]}"
        )

    results = []
    for subtype in args.subtypes:
        results.append(
            prepare_one(
                candidate_root=candidate_root,
                staging_root=out_dir,
                subtype=int(subtype),
                k=int(args.top_k),
                allowed=set(analysis_genes),
                asset_gene_to_idx=gene_to_idx,
            )
        )

    manifest = {
        "protocol_id": "GESUBNET_EXPRESSION_SUPPORTED_CANDIDATE_STAGING_V1_2",
        "created_at_utc": now_utc(),
        "dataset": str(args.dataset).upper(),
        "analysis_universe": "expression_supported_v1",
        "scientific_policy": {
            "model_retrained": False,
            "candidate_scores_recomputed": False,
            "ranking_recomputed": False,
            "reference_map_used": False,
            "eligibility_then_topk": True,
            "requested_top_k": int(args.top_k),
            "capacity_policy": "effective_top_k=min(requested_top_k, eligible unique skeleton capacity); never pad/invent edges",
            "ranking_policy": "preserve original GeSuBNet method-native rank; filter endpoints to frozen analysis universe; take first effective K eligible unique skeletons",
            "fallback_policy": "if only Top-K is available and filtering removes rows, fail RANKED_REFILL_REQUIRED",
        },
        "inputs": {
            "asset_dir": str(asset_dir),
            "asset_gene_names": str(gene_names_path),
            "asset_gene_names_sha256": sha256(gene_names_path),
            "candidate_root": str(candidate_root),
            "gene_universe": str(universe_path),
            "gene_universe_sha256": sha256(universe_path),
        },
        "asset_gene_count": len(asset_genes),
        "analysis_gene_count": len(analysis_genes),
        "subtypes": [int(x) for x in args.subtypes],
        "results": results,
        "status": ("PASS_CAPACITY_LIMITED" if any(bool(r.get("capacity_limited")) for r in results) else "PASS"),
    }
    write_json(manifest, out_dir / "candidate_staging_manifest.json")
    summary = [
        "# GeSuBNet expression-supported candidate staging",
        "",
        f"- Dataset: `{str(args.dataset).upper()}`",
        f"- Asset genes: `{len(asset_genes)}`",
        f"- Analysis genes: `{len(analysis_genes)}`",
        f"- Requested Top-K: `{int(args.top_k)}`",
        f"- Capacity limited: `{any(bool(r.get('capacity_limited')) for r in results)}`",
        "- Model retrained: `False`",
        "- Candidate scores/ranking recomputed: `False`",
        "- Reference map used: `False`",
        "",
        "| subtype | source_mode | source_rows | eligible_rows | requested K | effective K | capacity limited | max original rank |",
        "|---:|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in results:
        summary.append(
            f"| {r['subtype']} | {r['source_mode']} | {r['source_rows']} | {r['eligible_rows']} | "
            f"{r['requested_top_k']} | {r['effective_top_k']} | {r['capacity_limited']} | {r['selected_original_rank_max']} |"
        )
    (out_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("[GESUBNET CANDIDATE STAGING]", manifest["status"], out_dir)
    for r in results:
        print(
            f"  subtype={r['subtype']} mode={r['source_mode']} eligible={r['eligible_rows']} "
            f"requested={r['requested_top_k']} effective={r['effective_top_k']} "
            f"capacity_limited={r['capacity_limited']} max_original_rank={r['selected_original_rank_max']}"
        )


if __name__ == "__main__":
    main()
