#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent")
DEFAULT_AUDIT_ROOT = DEFAULT_ROOT / "1_audit_framework_v2"
DEFAULT_EXPLAINER_ROOT = DEFAULT_ROOT / "candidate_selection"
DEFAULT_ASSET_ROOT = DEFAULT_ROOT / "explain_assets"
DEFAULT_GENERATOR = DEFAULT_EXPLAINER_ROOT / "select_candidate_edges_from_multiple_networks.py"

EXPECTED_SUBTYPES = {
    "GBM": [0, 1, 2, 3, 4],
    "LGG": [0, 1, 2],
    "OV": [0, 1, 2, 3],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_genes(path: Path) -> list[str]:
    arr = np.load(path, allow_pickle=True)
    return [str(x) for x in arr.tolist()]


def read_labels(path: Path) -> np.ndarray:
    return np.asarray(np.load(path, allow_pickle=True)).astype(int).reshape(-1)


def discover_subtypes(asset_dir: Path) -> list[int]:
    out = []
    for p in asset_dir.glob("subtype_*"):
        if not p.is_dir():
            continue
        tail = p.name.replace("subtype_", "", 1)
        if tail.isdigit():
            out.append(int(tail))
    return sorted(out)


def load_edge_score_table(path: Path, genes: list[str], subtype: int) -> pd.DataFrame:
    try:
        d = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        d = pd.DataFrame()

    required_base = [
        "method", "subtype", "source_gene", "target_gene", "edge_weight",
        "edge_type", "num_samples_for_subtype", "abs_edge_weight", "edge_rank",
    ]

    if d.empty:
        return pd.DataFrame(columns=required_base)

    # Source/target identity: prefer explicit asset columns; otherwise recover from indices.
    if "source_idx" not in d.columns or "target_idx" not in d.columns:
        raise ValueError(f"{path}: source_idx/target_idx are required for provenance-safe reconstruction")

    src_idx = pd.to_numeric(d["source_idx"], errors="raise").astype(int)
    tgt_idx = pd.to_numeric(d["target_idx"], errors="raise").astype(int)
    if ((src_idx < 0) | (src_idx >= len(genes)) | (tgt_idx < 0) | (tgt_idx >= len(genes))).any():
        raise ValueError(f"{path}: source_idx/target_idx outside asset gene_names range")

    src_from_idx = pd.Series([genes[i] for i in src_idx], index=d.index, dtype="object")
    tgt_from_idx = pd.Series([genes[i] for i in tgt_idx], index=d.index, dtype="object")

    if "source_gene" in d.columns:
        src_existing = d["source_gene"].astype(str)
        if not src_existing.eq(src_from_idx.astype(str)).all():
            bad = d.loc[~src_existing.eq(src_from_idx.astype(str)), ["source_idx", "source_gene"]].head(5)
            raise ValueError(f"{path}: source_gene disagrees with asset gene index. Examples: {bad.to_dict('records')}")
    if "target_gene" in d.columns:
        tgt_existing = d["target_gene"].astype(str)
        if not tgt_existing.eq(tgt_from_idx.astype(str)).all():
            bad = d.loc[~tgt_existing.eq(tgt_from_idx.astype(str)), ["target_idx", "target_gene"]].head(5)
            raise ValueError(f"{path}: target_gene disagrees with asset gene index. Examples: {bad.to_dict('records')}")

    # The saved GeSuBNet edge score is the model-native generated-edge score used as
    # the network edge weight for candidate ranking. Do not recompute it here.
    score_col = None
    for c in ("edge_score", "edge_weight", "score"):
        if c in d.columns:
            score_col = c
            break
    if score_col is None:
        raise ValueError(f"{path}: no edge_score/edge_weight/score column found")

    w = pd.to_numeric(d[score_col], errors="coerce")

    out = pd.DataFrame({
        "method": "gesubnet",
        "subtype": int(subtype),
        "source_gene": src_from_idx.astype(str),
        "target_gene": tgt_from_idx.astype(str),
        "edge_weight": w.astype(float),
        "edge_type": "gesubnet_generated",
        "source_idx": src_idx,
        "target_idx": tgt_idx,
    })
    out["abs_edge_weight"] = out["edge_weight"].abs()
    out["edge_rank"] = np.arange(1, len(out) + 1, dtype=int)
    return out


def load_expression_supported_genes(audit_root: Path, dataset: str) -> set[str]:
    base = audit_root / "network_inputs" / dataset / "expression_supported_v1"
    expected = base / f"{dataset}_gene_universe.txt"
    if expected.exists():
        return {x.strip() for x in expected.read_text(encoding="utf-8").splitlines() if x.strip()}

    candidates = sorted(base.glob("*gene_universe*.txt"))
    if len(candidates) == 1:
        return {x.strip() for x in candidates[0].read_text(encoding="utf-8").splitlines() if x.strip()}
    raise FileNotFoundError(
        f"Cannot uniquely resolve expression_supported_v1 gene universe for {dataset}: {base}"
    )


def skeleton_key(a: str, b: str) -> str:
    a, b = str(a), str(b)
    return "--".join(sorted((a, b)))


def build_dataset(
    dataset: str,
    asset_root: Path,
    explainer_root: Path,
    audit_root: Path,
    generator: Path,
    python_exe: str,
    top_k: int,
    force: bool,
) -> dict:
    dataset = dataset.upper()
    if dataset not in EXPECTED_SUBTYPES:
        raise ValueError(f"Unsupported dataset {dataset}; expected one of {sorted(EXPECTED_SUBTYPES)}")

    asset_dir = asset_root / dataset / "GCN"
    global_dir = asset_dir / "global"
    genes_path = global_dir / "gene_names.npy"
    labels_path = global_dir / "labels.npy"
    expr_path = global_dir / "expression_matrix.csv"

    for p in (asset_dir, genes_path, labels_path, expr_path, generator):
        if not p.exists():
            raise FileNotFoundError(p)

    genes = read_genes(genes_path)
    labels = read_labels(labels_path)
    subtypes = discover_subtypes(asset_dir)
    label_subtypes = sorted(np.unique(labels).astype(int).tolist())
    expected = EXPECTED_SUBTYPES[dataset]
    if subtypes != expected:
        raise ValueError(f"{dataset}: asset subtype dirs={subtypes}, expected={expected}")
    if label_subtypes != expected:
        raise ValueError(f"{dataset}: label subtypes={label_subtypes}, expected={expected}")

    network_input_dir = explainer_root / dataset / "network_input_from_gesubnet_assets"
    summary_dir = network_input_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    all_edges_path = summary_dir / "all_network_edges.csv"

    candidate_root = explainer_root / dataset / "candidate_edges"
    candidate_method_dir = candidate_root / "gesubnet"

    if candidate_method_dir.exists() and any(candidate_method_dir.iterdir()) and not force:
        # Allow idempotent resume only if all formal ranked/topK files already exist.
        complete = all(
            (candidate_method_dir / f"subtype_{s}_ranked_edges.csv").exists()
            and (candidate_method_dir / f"subtype_{s}_candidate_edges_top{top_k}.csv").exists()
            for s in expected
        )
        if complete:
            print(f"[RESUME] {dataset}: candidate exports already complete -> {candidate_method_dir}")
        else:
            raise FileExistsError(
                f"{dataset}: partial candidate directory exists: {candidate_method_dir}. "
                "Inspect it or rerun with --force only if it is a failed partial export."
            )
    else:
        parts = []
        source_files = []
        subtype_counts = {int(s): int((labels == s).sum()) for s in expected}
        for s in expected:
            p = asset_dir / f"subtype_{s}" / "edge_scores.csv"
            if not p.exists():
                raise FileNotFoundError(p)
            d = load_edge_score_table(p, genes, s)
            if d.empty:
                raise RuntimeError(
                    f"{dataset} subtype {s}: existing GeSuBNet edge_scores.csv is empty; "
                    "cannot create a Top-30 candidate export without changing method output."
                )
            d["num_samples_for_subtype"] = subtype_counts[s]
            parts.append(d)
            source_files.append(p)
            print(
                f"[ASSET] {dataset} subtype={s}: edges={len(d)} "
                f"finite_scores={int(np.isfinite(d['edge_weight']).sum())}/{len(d)}"
            )

        all_edges = pd.concat(parts, ignore_index=True)
        # Preserve all generated rows. The frozen candidate generator handles normalization/ranking.
        all_edges.to_csv(all_edges_path, index=False)

        provenance = {
            "dataset": dataset,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "Legacy candidate-generator input reconstructed from existing GeSuBNet assets",
            "asset_dir": str(asset_dir),
            "asset_gene_count": len(genes),
            "subtypes": expected,
            "all_network_edges_csv": str(all_edges_path),
            "all_network_edges_rows": int(len(all_edges)),
            "source_edge_score_files": [
                {"path": str(p), "sha256": sha256_file(p)} for p in source_files
            ],
            "gene_names_sha256": sha256_file(genes_path),
            "labels_sha256": sha256_file(labels_path),
            "expression_sha256": sha256_file(expr_path),
            "edge_weight_mapping": "existing edge_scores.csv:edge_score -> all_network_edges.csv:edge_weight",
            "scientific_changes": "NONE",
        }
        (summary_dir / "gesubnet_asset_to_all_network_edges_manifest.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        cmd = [
            python_exe, "-u", str(generator),
            "--asset_dir", str(asset_dir),
            "--network_input_dir", str(network_input_dir),
            "--out_dir", str(candidate_root),
            "--dataset", dataset,
            "--orientation", "auto",
            "--subtype", "all",
            "--methods", "gesubnet",
            "--top_k", str(top_k),
            "--weight_edge", "0.40",
            "--weight_specificity", "0.30",
            "--weight_expr", "0.20",
            "--weight_degree", "0.10",
        ]
        print("[RUN]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    # Formal QC of generated canonical candidate exports.
    supported = load_expression_supported_genes(audit_root, dataset)
    qc_rows = []
    failures = []
    for s in expected:
        ranked_path = candidate_method_dir / f"subtype_{s}_ranked_edges.csv"
        top_path = candidate_method_dir / f"subtype_{s}_candidate_edges_top{top_k}.csv"
        if not ranked_path.exists() or not top_path.exists():
            failures.append(f"subtype {s}: missing ranked/top{top_k} file")
            continue
        ranked = pd.read_csv(ranked_path)
        top = pd.read_csv(top_path)
        required = {"source_gene", "target_gene", "candidate_score", "rank", "source_idx", "target_idx"}
        missing = sorted(required - set(ranked.columns))
        if missing:
            failures.append(f"subtype {s}: ranked missing columns {missing}")
            continue
        expected_canonical_top = min(int(top_k), int(len(ranked)))
        if len(top) != expected_canonical_top:
            failures.append(
                f"subtype {s}: canonical topK rows={len(top)} != expected min(K,ranked)={expected_canonical_top}"
            )

        elig = ranked[
            ranked["source_gene"].astype(str).isin(supported)
            & ranked["target_gene"].astype(str).isin(supported)
        ].copy()
        elig["_skeleton"] = [
            skeleton_key(a, b) for a, b in zip(elig["source_gene"], elig["target_gene"])
        ]
        elig_unique = elig.drop_duplicates("_skeleton", keep="first")
        eligible_unique_count = int(len(elig_unique))
        effective_k = min(int(top_k), eligible_unique_count)
        capacity_limited = bool(effective_k < int(top_k))
        if effective_k <= 0:
            failures.append(
                f"subtype {s}: zero expression-supported unique skeletons; no Native candidate can be audited"
            )
        qc_rows.append({
            "dataset": dataset,
            "subtype": s,
            "canonical_ranked_rows": int(len(ranked)),
            "canonical_topk_rows": int(len(top)),
            "expression_supported_gene_count": int(len(supported)),
            "requested_top_k": int(top_k),
            "effective_top_k": int(effective_k),
            "capacity_limited": bool(capacity_limited),
            "expression_supported_unique_skeleton_capacity": eligible_unique_count,
            "step120_candidate_feasible": bool(effective_k > 0),
            "ranked_path": str(ranked_path),
            "topk_path": str(top_path),
        })

    qc_df = pd.DataFrame(qc_rows)
    qc_path = candidate_root / "summary" / "gesubnet_multicancer_candidate_qc.csv"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_df.to_csv(qc_path, index=False)

    any_capacity_limited = bool(len(qc_df) and qc_df.get("capacity_limited", pd.Series(dtype=bool)).fillna(False).astype(bool).any())
    manifest = {
        "dataset": dataset,
        "status": ("FAIL" if failures else ("PASS_CAPACITY_LIMITED" if any_capacity_limited else "PASS")),
        "asset_dir": str(asset_dir),
        "candidate_root": str(candidate_root),
        "generator": str(generator),
        "generator_sha256": sha256_file(generator),
        "requested_top_k": top_k,
        "capacity_policy": "effective_k=min(requested_top_k, expression_supported eligible unique skeleton capacity); never invent/pad edges",
        "candidate_formula": {
            "edge_weight": 0.40,
            "subtype_specificity": 0.30,
            "expression_difference": 0.20,
            "degree": 0.10,
        },
        "expression_supported_filter_applied_to_ranking": False,
        "expression_supported_filter_role": "QC_ONLY_HERE; formal filtering/refill occurs in Step120",
        "failures": failures,
        "qc_csv": str(qc_path),
    }
    manifest_path = candidate_root / "summary" / "gesubnet_multicancer_candidate_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(qc_df.to_string(index=False))
    if failures:
        raise RuntimeError(f"{dataset} GeSuBNet candidate generation QC failed: {failures}")
    if any_capacity_limited:
        limited = qc_df.loc[qc_df["capacity_limited"].astype(bool), ["subtype", "canonical_ranked_rows", "expression_supported_unique_skeleton_capacity", "effective_top_k"]]
        print(f"[PASS_CAPACITY_LIMITED] {dataset}: method-native ranked exports are valid; some subtype(s) cannot reach requested Top-{top_k} after eligibility filtering.")
        print(limited.to_string(index=False))
    else:
        print(f"[PASS] {dataset}: GeSuBNet ranked + Top-{top_k} candidate exports ready at {candidate_root}")
    return manifest


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["GBM", "LGG", "OV"])
    p.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    p.add_argument("--explainer-root", type=Path, default=DEFAULT_EXPLAINER_ROOT)
    p.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    p.add_argument("--generator", type=Path, default=DEFAULT_GENERATOR)
    p.add_argument("--python", dest="python_exe", default=sys.executable)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    results = []
    for ds in args.datasets:
        print("\n" + "=" * 110)
        print(f"[DATASET] {ds.upper()}")
        print("=" * 110)
        results.append(
            build_dataset(
                dataset=ds,
                asset_root=args.asset_root.resolve(),
                explainer_root=args.explainer_root.resolve(),
                audit_root=args.audit_root.resolve(),
                generator=args.generator.resolve(),
                python_exe=args.python_exe,
                top_k=int(args.top_k),
                force=bool(args.force),
            )
        )

    print("\n" + "=" * 110)
    print("[ALL DONE]")
    for r in results:
        print(f"{r['dataset']}: {r['status']} -> {r['candidate_root']}")


if __name__ == "__main__":
    main()
