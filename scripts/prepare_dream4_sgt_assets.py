#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def require_parquet_engine() -> None:
    try:
        import pyarrow  # noqa: F401
        return
    except Exception:
        pass
    try:
        import fastparquet  # noqa: F401
        return
    except Exception:
        pass
    raise RuntimeError(
        "A parquet engine is required because the formal framework contract uses parquet. "
        "Install pyarrow (recommended) or fastparquet in the same Python environment."
    )

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")


def read_json(path: Path) -> dict[str, Any]:
    x = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(x, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return x


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def node_number(x: str) -> tuple[int, str]:
    s = str(x).strip().strip('"').strip("'")
    m = re.search(r"(\d+)$", s)
    return (int(m.group(1)) if m else 10**9, s)


def normalize_node(x: Any) -> str:
    s = str(x).strip().strip('"').strip("'")
    if not s:
        raise ValueError("Empty node identifier")
    m = re.search(r"(\d+)$", s)
    return f"G{int(m.group(1))}" if m else s


def canonical_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if node_number(a) <= node_number(b) else (b, a)


def infer_network_id(path: Path) -> int | None:
    name = path.name.lower()
    patterns = [
        r"size[_-]?100[_-]?(?:multifactorial[_-]?)?(\d)(?:\D|$)",
        r"multifactorial[_-]?(\d)(?:\D|$)",
        r"network[_-]?(\d)(?:\D|$)",
        r"[_-](\d)\.(?:tsv|txt|csv)$",
    ]
    for pattern in patterns:
        m = re.search(pattern, name)
        if m and 1 <= int(m.group(1)) <= 5:
            return int(m.group(1))
    return None


def _candidate_priority(path: Path, kind: str, network_id: int) -> tuple[int, int, str]:
    """Rank DREAM4 archive candidates so the formal noisy challenge files win.

    The full GNW archive also contains supplementary no-noise and time-series
    exports. Those are valid files, but they are not the Size100 multifactorial
    steady-state inputs used by this benchmark.
    """
    full = str(path).lower().replace("\\", "/")
    name = path.name.lower()
    score = 0

    if kind == "expression":
        # Hard exclusions are handled in discover_files; these are preferences.
        exact_stems = {
            f"insilico_size100_{network_id}_multifactorial.tsv",
            f"dream4_insilico_size100_multifactorial_{network_id}.tsv",
            f"dream4_insilico_size100_multifactorial_{network_id}.txt",
        }
        if name in exact_stems:
            score += 1000
        if "multifactorial" in name:
            score += 100
        if "size 100" in full or "/size100/" in full or "size_100" in full:
            score += 20
        if "training" in full or "challenge" in full:
            score += 10
    else:
        if "goldstandard" in name or "gold_standard" in name:
            score += 200
        if f"size100_{network_id}" in name or f"size_100_{network_id}" in name:
            score += 100
        if "gold standard" in full or "/goldstandard/" in full:
            score += 20

    # Prefer shallower, canonical challenge paths over supplementary derivatives.
    depth_penalty = len(path.parts)
    return (score, -depth_penalty, str(path))


def discover_files(base: Path, kind: str) -> dict[int, Path]:
    suffixes = {".tsv", ".txt", ".csv"}
    candidates: dict[int, list[Path]] = defaultdict(list)

    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in suffixes:
            continue

        name = p.name.lower()
        full = str(p).lower().replace("\\", "/")
        if "size100" not in name and "size_100" not in name:
            continue

        if kind == "expression":
            if "multifactorial" not in name or "gold" in name:
                continue
            # We need the noisy, steady-state multifactorial challenge file.
            # The complete archive also includes no-noise and time-series variants.
            excluded_tokens = (
                "timeseries", "time_series", "time-series",
                "nonoise", "no_noise", "no-noise",
                "without experimental noise", "supplementary information",
                "perturbation", "perturbations",
            )
            if any(token in full for token in excluded_tokens):
                continue
        else:
            if "gold" not in name and "goldstandard" not in name:
                continue
            # Avoid alternate signed/no-noise/supplementary truth exports when the
            # canonical challenge gold standard is present.
            excluded_tokens = (
                "timeseries", "time_series", "time-series",
                "nonoise", "no_noise", "no-noise",
                "without experimental noise", "supplementary information",
                "signed",
            )
            if any(token in full for token in excluded_tokens):
                continue

        network_id = infer_network_id(p)
        if network_id is None:
            continue
        candidates[network_id].append(p.resolve())

    found: dict[int, Path] = {}
    for network_id, paths in sorted(candidates.items()):
        ranked = sorted(
            paths,
            key=lambda p: _candidate_priority(p, kind, network_id),
            reverse=True,
        )
        if not ranked:
            continue
        found[network_id] = ranked[0]
        if len(ranked) > 1:
            print(
                f"[DISCOVERY] network={network_id} kind={kind} selected={ranked[0]} "
                f"ignored={len(ranked)-1}",
                file=sys.stderr,
            )
    return found


def read_table_auto(path: Path, header: int | None = "infer") -> pd.DataFrame:
    errors = []
    for sep in ["\t", None, r"\s+", ","]:
        try:
            kwargs = {"header": header, "comment": "#"}
            if sep is None:
                kwargs.update({"sep": None, "engine": "python"})
            elif sep == r"\s+":
                kwargs.update({"sep": sep, "engine": "python"})
            else:
                kwargs.update({"sep": sep})
            df = pd.read_csv(path, **kwargs)
            if df.shape[0] > 0 and df.shape[1] >= 2:
                return df
        except Exception as exc:
            errors.append(repr(exc))
    raise RuntimeError(f"Cannot parse {path}: {errors[-3:]}")


def read_expression(path: Path, expected_genes: int) -> pd.DataFrame:
    df = read_table_auto(path, header="infer")
    # Remove a likely row-name/sample-id column.
    if df.shape[1] == expected_genes + 1:
        first_numeric = pd.to_numeric(df.iloc[:, 0], errors="coerce").notna().mean()
        if first_numeric < 0.95 or str(df.columns[0]).lower().startswith("unnamed"):
            df = df.iloc[:, 1:]
    # Some exports are genes x samples.
    if df.shape[1] != expected_genes and df.shape[0] == expected_genes:
        first_col = df.iloc[:, 0].astype(str) if df.shape[1] > 1 else None
        if first_col is not None and first_col.str.match(r"^[A-Za-z_]*\d+$").mean() > 0.8:
            df = df.set_index(df.columns[0]).T
        else:
            df = df.T
    if df.shape[1] != expected_genes:
        raise ValueError(f"Expression {path} has shape {df.shape}; expected {expected_genes} gene columns")
    df.columns = [normalize_node(c) for c in df.columns]
    if len(set(df.columns)) != expected_genes:
        raise ValueError(f"Expression {path} has duplicate/invalid normalized gene names")
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Expression {path} contains missing or non-finite values")
    ordered = sorted(df.columns, key=node_number)
    return df.loc[:, ordered].reset_index(drop=True)


def read_gold(path: Path, expected_genes: int) -> pd.DataFrame:
    df = read_table_auto(path, header=None)
    if df.shape[1] < 2:
        raise ValueError(f"Gold standard requires at least two columns: {path}")
    out = pd.DataFrame({"source": df.iloc[:, 0].map(normalize_node), "target": df.iloc[:, 1].map(normalize_node)})
    if df.shape[1] >= 3:
        indicator = pd.to_numeric(df.iloc[:, 2], errors="coerce")
        vals = set(indicator.dropna().astype(int).unique())
        if indicator.notna().mean() >= 0.8 and vals <= {0, 1}:
            out = out.loc[indicator.fillna(0).astype(int).eq(1)].copy()
    out = out[out["source"] != out["target"]].drop_duplicates().reset_index(drop=True)
    nodes = set(out["source"]) | set(out["target"])
    bad = [g for g in nodes if node_number(g)[0] > expected_genes]
    if bad:
        raise ValueError(f"Gold standard {path} contains nodes outside G1..G{expected_genes}: {bad[:10]}")
    if out.empty:
        raise ValueError(f"No positive directed edges parsed from {path}")
    return out


def two_hop_skeleton(edges: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    direct = set()
    for a, b in edges:
        x, y = canonical_pair(a, b)
        direct.add((x, y))
        adj[a].add(b); adj[b].add(a)
    result: set[tuple[str, str]] = set()
    for nbrs in adj.values():
        arr = sorted(nbrs, key=node_number)
        for i, a in enumerate(arr[:-1]):
            for b in arr[i+1:]:
                pair = canonical_pair(a, b)
                if pair not in direct:
                    result.add(pair)
    return result


def beta_score(rng: np.random.Generator, pair_type: str) -> float:
    params = {
        "direct_true": (8.0, 2.0),
        "two_hop_nonedge": (3.0, 5.0),
        "inactive_subtype_edge": (2.5, 5.5),
        "never_true_nonedge": (1.5, 8.0),
    }
    a, b = params[pair_type]
    return float(rng.beta(a, b))


def build_pathways(
    truth_directed: pd.DataFrame,
    genes: list[str],
    cfg: dict[str, Any],
    rng: np.random.Generator,
    subtype: int,
) -> pd.DataFrame:
    out_neighbors: dict[str, set[str]] = defaultdict(set)
    in_neighbors: dict[str, set[str]] = defaultdict(set)
    for row in truth_directed.itertuples(index=False):
        out_neighbors[row.source].add(row.target)
        in_neighbors[row.target].add(row.source)
    regulators = sorted(genes, key=lambda g: (-len(out_neighbors[g]), node_number(g)))
    n_pathways = int(cfg["pathway_count_per_subtype"])
    max_size = int(cfg["pathway_max_size"])
    miss = float(cfg["pathway_member_missing_rate"])
    false_rate = float(cfg["pathway_false_member_rate"])
    rows = []
    used_signatures: set[tuple[str, ...]] = set()
    for rank, regulator in enumerate(regulators):
        # Stop by the number of completed unique pathways, not by the number
        # of membership rows. A pathway usually contains far more than three
        # genes, so using len(rows) caused the loop to stop after only 1–2
        # pathways even when pathway_count_per_subtype was 10 or 12.
        if len(used_signatures) >= n_pathways:
            break
        members = {regulator} | out_neighbors[regulator] | in_neighbors[regulator]
        for child in list(out_neighbors[regulator]):
            members |= set(list(out_neighbors[child])[:3])
        members = set(sorted(members, key=node_number)[:max_size])
        if len(members) < 3:
            continue
        kept = {g for g in members if rng.random() >= miss}
        kept.add(regulator)
        target_false = max(0, int(round(len(kept) * false_rate)))
        available = [g for g in genes if g not in kept]
        if target_false and available:
            kept |= set(rng.choice(available, size=min(target_false, len(available)), replace=False).tolist())
        if len(kept) < 3:
            continue
        signature = tuple(sorted(kept, key=node_number))
        if signature in used_signatures:
            continue
        used_signatures.add(signature)
        pid = f"SYN_PATHWAY_S{subtype}_{len(used_signatures):02d}"
        for g in signature:
            rows.append({"subtype": subtype, "pathway_id": pid, "gene": g, "anchor_regulator": regulator})
        if len(used_signatures) >= n_pathways:
            break
    if len(used_signatures) < n_pathways:
        degree_summary = {
            "nodes": len(genes),
            "regulators_with_out_degree": sum(bool(out_neighbors[g]) for g in genes),
            "nodes_with_any_degree": sum(bool(out_neighbors[g] or in_neighbors[g]) for g in genes),
            "requested_pathways": n_pathways,
            "created_pathways": len(used_signatures),
        }
        raise RuntimeError(
            f"Could only create {len(used_signatures)} pathways for subtype {subtype}; "
            f"diagnostics={degree_summary}"
        )
    print(
        f"[PATHWAY] subtype={subtype} "
        f"created={len(used_signatures)} membership_rows={len(rows)}"
    )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--dream4-dir", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--run-id", default="SGT_DREAM4_FULL_seed20260811")
    ap.add_argument("--external-condition", choices=["standard", "sparse", "noisy"], default="standard")
    ap.add_argument("--external-seed", type=int, default=20262811)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    require_parquet_engine()
    root = args.root.resolve()
    dream4_dir = args.dream4_dir.resolve()
    protocol_path = args.protocol.resolve()
    protocol = read_json(protocol_path)
    expected_genes = int(protocol["benchmark_source"]["node_count"])
    run_dir = root / "runs/BRCA_results/validation/synthetic_ground_truth/runs" / args.run_id
    if run_dir.exists() and any(run_dir.iterdir()) and not args.force:
        raise FileExistsError(f"Run directory is not empty; use --force only after reviewing it: {run_dir}")
    if args.force and run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "00_data/assets/global").mkdir(parents=True, exist_ok=True)
    (run_dir / "00_data/normalized").mkdir(parents=True, exist_ok=True)
    (run_dir / "03_synthetic_external_knowledge").mkdir(parents=True, exist_ok=True)
    (run_dir / "90_ground_truth_private").mkdir(parents=True, exist_ok=True)
    (run_dir / "91_ground_truth_evaluation").mkdir(parents=True, exist_ok=True)

    expr_files = discover_files(dream4_dir, "expression")
    gold_files = discover_files(dream4_dir, "gold")
    if set(expr_files) != {1,2,3,4,5} or set(gold_files) != {1,2,3,4,5}:
        raise RuntimeError(
            "Auto-discovery requires exactly networks 1..5. "
            f"expression={expr_files}, gold={gold_files}. Rename files to include Size100 and network id 1..5."
        )

    expression_parts = []
    label_rows = []
    truth_parts = []
    gene_order: list[str] | None = None
    raw_hashes = {}
    for network_id in range(1, 6):
        subtype = network_id - 1
        expr = read_expression(expr_files[network_id], expected_genes)
        gold = read_gold(gold_files[network_id], expected_genes)
        if gene_order is None:
            gene_order = list(expr.columns)
        elif list(expr.columns) != gene_order:
            raise ValueError(f"Gene order mismatch in network {network_id}")
        sample_ids = [f"DREAM4_N{network_id}_S{i:04d}" for i in range(len(expr))]
        expr.index = sample_ids
        expression_parts.append(expr)
        label_rows.extend({"sample_id": sid, "subtype": subtype, "network_id": network_id} for sid in sample_ids)
        gold["subtype"] = subtype
        gold["network_id"] = network_id
        gold["pair_gene1"] = [canonical_pair(a,b)[0] for a,b in gold[["source","target"]].itertuples(index=False, name=None)]
        gold["pair_gene2"] = [canonical_pair(a,b)[1] for a,b in gold[["source","target"]].itertuples(index=False, name=None)]
        gold["is_true_directed_edge"] = True
        gold["is_true_skeleton_edge"] = True
        truth_parts.append(gold)
        raw_hashes[f"expression_network_{network_id}"] = sha256_file(expr_files[network_id])
        raw_hashes[f"gold_network_{network_id}"] = sha256_file(gold_files[network_id])

    assert gene_order is not None
    expression = pd.concat(expression_parts, axis=0)
    labels = pd.DataFrame(label_rows)
    truth = pd.concat(truth_parts, ignore_index=True)
    presence = truth.groupby(["pair_gene1","pair_gene2"])["subtype"].nunique().to_dict()
    truth["truth_scope"] = [
        "shared_all_conditions" if presence[(a,b)] == 5 else
        "shared_multi_conditions" if presence[(a,b)] >= 2 else
        "condition_specific"
        for a,b in truth[["pair_gene1","pair_gene2"]].itertuples(index=False, name=None)
    ]

    # Existing correlation runner contract: CSV with an index column, labels.npy, gene_names.npy.
    global_dir = run_dir / "00_data/assets/global"
    expression.to_csv(global_dir / "expression_matrix.csv", index=True)
    np.save(global_dir / "labels.npy", labels["subtype"].to_numpy(dtype=int))
    np.save(global_dir / "gene_names.npy", np.asarray(gene_order, dtype=object))
    expression.to_csv(run_dir / "00_data/normalized/expression_sample_by_gene.csv", index_label="sample_id")
    labels.to_csv(run_dir / "00_data/normalized/labels.csv", index=False)

    truth_path = run_dir / "90_ground_truth_private/truth_edges_by_subtype.parquet"
    truth.to_parquet(truth_path, index=False)
    all_true_any = set(zip(truth["pair_gene1"], truth["pair_gene2"]))
    universe_parts = []
    for subtype in range(5):
        st_truth = truth[truth["subtype"] == subtype]
        directed = set(st_truth[["source","target"]].itertuples(index=False, name=None))
        skeleton = set(st_truth[["pair_gene1","pair_gene2"]].itertuples(index=False, name=None))
        two_hop = two_hop_skeleton(directed)
        rows = []
        for i, a in enumerate(gene_order[:-1]):
            for b in gene_order[i+1:]:
                pair = canonical_pair(a,b)
                if pair in skeleton:
                    pair_type, is_true = "direct_true", True
                elif pair in all_true_any:
                    pair_type, is_true = "inactive_subtype_edge", False
                elif pair in two_hop:
                    pair_type, is_true = "two_hop_nonedge", False
                else:
                    pair_type, is_true = "never_true_nonedge", False
                rows.append({
                    "subtype": subtype,
                    "pair_gene1": pair[0],
                    "pair_gene2": pair[1],
                    "is_true_skeleton_edge": is_true,
                    "pair_type": pair_type,
                    "truth_presence_count_across_conditions": int(presence.get(pair, 0)),
                })
        universe_parts.append(pd.DataFrame(rows))
    universe = pd.concat(universe_parts, ignore_index=True)
    universe_path = run_dir / "90_ground_truth_private/truth_pair_universe.parquet"
    universe.to_parquet(universe_path, index=False)

    # Controlled synthetic external evidence: created before method outputs.
    ext_cfg = protocol["external_evidence"]["conditions"][args.external_condition]
    rng = np.random.default_rng(args.external_seed)
    pathway_parts = []
    for subtype in range(5):
        pathway_parts.append(build_pathways(
            truth[truth["subtype"] == subtype], gene_order, ext_cfg, rng, subtype
        ))
    pathways = pd.concat(pathway_parts, ignore_index=True)
    memberships: dict[tuple[int,str], set[str]] = defaultdict(set)
    for row in pathways.itertuples(index=False):
        memberships[(int(row.subtype), str(row.gene))].add(str(row.pathway_id))

    ext_rows = []
    probs = ext_cfg["physical_support_probability"]
    threshold = float(ext_cfg["physical_qualified_score_threshold"])
    for row in universe.itertuples(index=False):
        prob = float(probs[row.pair_type])
        physical_match = bool(rng.random() < prob)
        physical_score = beta_score(rng, row.pair_type) if physical_match else 0.0
        physical_qualified = bool(physical_match and physical_score >= threshold)
        shared = sorted(
            memberships[(int(row.subtype), row.pair_gene1)] &
            memberships[(int(row.subtype), row.pair_gene2)]
        )
        reactome_match = bool(shared)
        reactome_specific = bool(shared and min(
            int((pathways["pathway_id"] == pid).sum()) for pid in shared
        ) <= 15)
        ext_rows.append({
            "subtype": int(row.subtype),
            "gene_a": row.pair_gene1,
            "gene_b": row.pair_gene2,
            "string_physical_match": physical_match,
            "string_physical_score": physical_score,
            "string_physical_qualified_match": physical_qualified,
            "reactome_shared_pathway_match": reactome_match,
            "reactome_specific_shared_pathway_match": reactome_specific,
            "reactome_shared_pathway_count": len(shared),
            "reactome_shared_pathways": ";".join(shared),
            "any_external_support": bool(physical_match or reactome_match),
            "multi_source_external_support": bool(physical_match and reactome_match),
            "qualified_any_external_support": bool(physical_qualified or reactome_specific),
            "qualified_multi_source_external_support": bool(physical_qualified and reactome_specific),
            "external_evidence_source": "SYNTHETIC_CONTROLLED",
            "external_evidence_condition": args.external_condition,
        })
    external = pd.DataFrame(ext_rows)
    ext_dir = run_dir / "03_synthetic_external_knowledge"
    external.to_parquet(ext_dir / "synthetic_pair_external_evidence.parquet", index=False)
    pathways.to_csv(ext_dir / "synthetic_pathway_membership.csv", index=False)
    external.loc[external["string_physical_match"], ["subtype","gene_a","gene_b","string_physical_score"]].to_csv(
        ext_dir / "synthetic_physical_links.tsv", sep="\t", index=False
    )

    # Compatibility copies for Tree-GRN runners with explicit CSV inputs.
    expression.reset_index(names="sample_id").to_csv(run_dir / "00_data/normalized/tree_grn_expression.csv", index=False)
    labels[["sample_id","subtype"]].to_csv(run_dir / "00_data/normalized/tree_grn_labels.csv", index=False)

    outputs = [
        global_dir / "expression_matrix.csv",
        global_dir / "labels.npy",
        global_dir / "gene_names.npy",
        run_dir / "00_data/normalized/expression_sample_by_gene.csv",
        run_dir / "00_data/normalized/labels.csv",
        truth_path,
        universe_path,
        ext_dir / "synthetic_pair_external_evidence.parquet",
        ext_dir / "synthetic_pathway_membership.csv",
        ext_dir / "synthetic_physical_links.tsv",
    ]
    counts = universe.groupby("pair_type").size().to_dict()
    ext_truth_join = external.merge(
        universe[["subtype","pair_gene1","pair_gene2","pair_type","is_true_skeleton_edge"]],
        left_on=["subtype","gene_a","gene_b"], right_on=["subtype","pair_gene1","pair_gene2"], validate="one_to_one"
    )
    realized = ext_truth_join.groupby("pair_type").agg(
        rows=("pair_type","size"),
        physical_support_rate=("string_physical_match","mean"),
        physical_qualified_rate=("string_physical_qualified_match","mean"),
        pathway_support_rate=("reactome_shared_pathway_match","mean"),
        qualified_any_rate=("qualified_any_external_support","mean"),
    ).reset_index().to_dict(orient="records")

    manifest = {
        "status": "PREPARED",
        "protocol_version": protocol["protocol_version"],
        "run_id": args.run_id,
        "run_dir": str(run_dir),
        "dream4_dir": str(dream4_dir),
        "raw_inputs": {
            "expression": {str(k): str(v) for k,v in expr_files.items()},
            "gold": {str(k): str(v) for k,v in gold_files.items()},
            "sha256": raw_hashes,
        },
        "shape": {"samples": int(len(expression)), "genes": int(len(gene_order)), "subtypes": 5},
        "samples_per_subtype": labels["subtype"].value_counts().sort_index().astype(int).to_dict(),
        "truth": {"directed_rows": int(len(truth)), "pair_universe_rows": int(len(universe)), "pair_type_counts": counts},
        "external_evidence": {
            "condition": args.external_condition,
            "seed": args.external_seed,
            "frozen_config": ext_cfg,
            "realized_rates": realized,
        },
        "outputs": {str(p.relative_to(run_dir)): {"path": str(p), "sha256": sha256_file(p)} for p in outputs},
        "leakage_boundary": {
            "truth_available_to_methods": False,
            "truth_available_to_native_audit": False,
            "truth_available_to_context_audit": False,
            "synthetic_external_evidence_available_only_to_external_stage": True,
        },
    }
    write_json(run_dir / "run_manifest.json", manifest)
    summary = [
        "# DREAM4 Full-Framework Synthetic Ground-Truth Assets", "",
        f"- Status: `PREPARED`", f"- Run ID: `{args.run_id}`",
        f"- Samples: `{len(expression)}`", f"- Genes: `{len(gene_order)}`",
        f"- Synthetic conditions/subtypes: `5`", f"- Directed truth rows: `{len(truth)}`",
        f"- Pair-universe rows: `{len(universe)}`", f"- External condition: `{args.external_condition}`", "",
        "## Architecture boundary", "",
        "Network methods and native/context audit stages receive only expression, labels and gene names. "
        "The gold standard remains under `90_ground_truth_private`. Controlled synthetic external evidence "
        "is frozen before candidate generation and is exposed only through the external-validation interface.", "",
        "## Next", "",
        "Run `42_validate_sgt_full_assets.py`, then the correlation pilot. Do not start all six methods before both checks pass.", "",
    ]
    (run_dir / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"[PREPARED] {run_dir}")
    print(f"[SAMPLES] {len(expression)}")
    print(f"[GENES] {len(gene_order)}")
    print(f"[TRUTH] {truth_path}")
    print(f"[EXTERNAL] {ext_dir / 'synthetic_pair_external_evidence.parquet'}")
    print(f"[MANIFEST] {run_dir / 'run_manifest.json'}")

if __name__ == "__main__":
    main()