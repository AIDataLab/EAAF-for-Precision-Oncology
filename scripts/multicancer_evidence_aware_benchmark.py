#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_STEP126F = (
    DEFAULT_ROOT / "runs/multicancer_portability/126F_expression_supported_universe_v1_0"
)
DEFAULT_BIOGRID = (
    DEFAULT_ROOT
    / "resources/benchmark_reference/evidence_aware_pilot_v0_1/raw/biogrid_5.0.261/"
      "BIOGRID-ORGANISM-Homo_sapiens-5.0.261.tab3.txt"
)
DEFAULT_REACTOME = (
    DEFAULT_ROOT
    / "resources/benchmark_reference/evidence_aware_pilot_v0_1/raw/reactome_v97/"
      "ReactomePathways.gmt"
)

FROZEN_BIOGRID_SHA256 = "563ee338d16849bd91c8909404e9bc9aabd268165d5f9b2be1f391e2a2033327"
FROZEN_REACTOME_SHA256 = "89983d5c1f0af11c52edfeee7323eb425580ac6281d387a528562ab1787ce56b"

FORMAL_METHODS = [
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion", "giraffe",
]
TREE_METHODS = {"genie3", "grnboost2"}
CONDITIONAL_METHODS = {"grnformer", "giraffe"}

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

INFORMATION_CONDITION = {
    "pearson": "target_expression_only",
    "spearman": "target_expression_only",
    "wgcna": "target_expression_only",
    "genie3": "target_expression_only",
    "grnboost2": "target_expression_only",
    "gesubnet": "learned_graph_model_target_data",
    "dagma": "expression_only_observational",
    "grnformer": "external_supervised_pretraining_plus_target_expression",
    "regdiffusion": "target_expression_only",
    "giraffe": "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
}

HIGH_STATUS = "HIGH_NATIVE_RELIABILITY"
ALLOWED_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
    "OUT_OF_AUDIT_UNIVERSE",
    "AUDIT_FAILED",
}


# ----------------------------- generic utilities -----------------------------

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def norm_gene(x: Any) -> str:
    return str(x).strip().upper()


def pair_key(a: Any, b: Any) -> str:
    x, y = sorted([norm_gene(a), norm_gene(b)])
    if not x or not y or x == y:
        raise ValueError(f"Invalid unordered gene pair: {a!r}, {b!r}")
    return x + "__PAIR__" + y


def safe_fraction(num: int | float, den: int | float) -> float:
    return float(num) / float(den) if den else float("nan")


def bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return s.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def to_bool_scalar(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def stable_method_seed(method: str, base_seed: int) -> int:
    digest = hashlib.sha256(method.encode("utf-8")).hexdigest()
    return int(base_seed + int(digest[:8], 16) % 1_000_000_000)


def archive_dir(path: Path) -> None:
    if not path.exists():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = path.parent / (path.name + "__archived_" + stamp)
    shutil.move(str(path), str(dst))
    print(f"[ARCHIVED] {path} -> {dst}", flush=True)


# ----------------------------- dataset contract ------------------------------

def load_dataset_contract(step126f_root: Path, dataset: str) -> dict[str, Any]:
    manifest_path = step126f_root / "run_manifest.json"
    registry_path = step126f_root / "analysis_universe_registry.csv"
    if not manifest_path.is_file() or not registry_path.is_file():
        raise FileNotFoundError(
            f"Step126F contract missing: {manifest_path} / {registry_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY":
        raise RuntimeError(f"Step126F status={manifest.get('status')!r}")
    reg = pd.read_csv(registry_path)
    hit = reg[reg["dataset"].astype(str).str.upper().eq(dataset.upper())]
    if len(hit) != 1:
        raise RuntimeError(f"Expected one Step126F registry row for {dataset}; got {len(hit)}")
    row = hit.iloc[0]
    expression = Path(row["expression_path"]).resolve()
    labels = Path(row["labels_path"]).resolve()
    genes_path = Path(row["gene_universe_path"]).resolve()
    for p in [expression, labels, genes_path]:
        if not p.is_file():
            raise FileNotFoundError(p)
    genes = [norm_gene(x) for x in genes_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    expr = pd.read_csv(expression, nrows=5)
    actual_genes = [norm_gene(c) for c in expr.columns if str(c) != "sample_id"]
    if actual_genes != genes:
        raise RuntimeError(f"{dataset}: expression columns != frozen gene universe")
    lab = pd.read_csv(labels)
    subtypes = sorted(pd.to_numeric(lab["subtype"], errors="raise").astype(int).unique().tolist())
    return {
        "dataset": dataset.upper(),
        "genes": genes,
        "gene_count": len(genes),
        "subtypes": subtypes,
        "expression": expression,
        "labels": labels,
        "gene_universe_path": genes_path,
        "step126f_manifest": manifest_path,
        "analysis_registry": registry_path,
    }


# --------------------------- Reference Evidence Map ---------------------------

def resolve_col(columns: Iterable[str], candidates: list[str], label: str) -> str:
    columns = list(columns)
    lower = {str(c).strip().lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    raise KeyError(f"Cannot resolve {label}; candidates={candidates}; columns={columns[:80]}")


def parse_biogrid_physical(path: Path, genes: set[str], chunksize: int) -> tuple[dict[str, int], dict[str, set[str]], set[str], dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, sep="\t", nrows=0)
    a_col = resolve_col(
        header.columns,
        ["Official Symbol Interactor A", "Official Symbol Interactor A ", "Symbol Interactor A"],
        "BioGRID official symbol A",
    )
    b_col = resolve_col(
        header.columns,
        ["Official Symbol Interactor B", "Official Symbol Interactor B ", "Symbol Interactor B"],
        "BioGRID official symbol B",
    )
    type_col = resolve_col(
        header.columns,
        ["Experimental System Type", "Experimental System Type "],
        "BioGRID experimental-system type",
    )
    pub_col = None
    for candidate in ["Pubmed ID", "Pubmed ID ", "Publication Source"]:
        if candidate in header.columns:
            pub_col = candidate
            break
    usecols = [a_col, b_col, type_col] + ([pub_col] if pub_col else [])
    counts: dict[str, int] = Counter()
    pubs: dict[str, set[str]] = defaultdict(set)
    mapped: set[str] = set()
    stats = {"rows_total": 0, "rows_physical": 0, "rows_physical_in_universe": 0}
    for chunk in pd.read_csv(path, sep="\t", dtype=str, usecols=usecols, chunksize=chunksize, low_memory=False):
        stats["rows_total"] += len(chunk)
        phys = chunk[chunk[type_col].astype(str).str.strip().str.lower().eq("physical")].copy()
        stats["rows_physical"] += len(phys)
        if phys.empty:
            continue
        phys["_a"] = phys[a_col].map(norm_gene)
        phys["_b"] = phys[b_col].map(norm_gene)
        phys = phys[phys["_a"].isin(genes) & phys["_b"].isin(genes) & phys["_a"].ne(phys["_b"])]
        stats["rows_physical_in_universe"] += len(phys)
        if pub_col:
            iterator = zip(phys["_a"], phys["_b"], phys[pub_col])
            for a_raw, b_raw, pub_raw in iterator:
                a, b = norm_gene(a_raw), norm_gene(b_raw)
                k = pair_key(a, b)
                counts[k] += 1
                mapped.update([a, b])
                pub_value = str(pub_raw).strip()
                if pub_value and pub_value.lower() != "nan":
                    pubs[k].add(pub_value)
        else:
            for a_raw, b_raw in zip(phys["_a"], phys["_b"]):
                a, b = norm_gene(a_raw), norm_gene(b_raw)
                k = pair_key(a, b)
                counts[k] += 1
                mapped.update([a, b])
    return dict(counts), pubs, mapped, stats


def parse_reactome(path: Path, genes: set[str]) -> tuple[dict[str, dict[str, Any]], set[str], dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    support: dict[str, dict[str, Any]] = {}
    mapped: set[str] = set()
    stats = {"gmt_lines_total": 0, "human_pathways": 0}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line:
                continue
            stats["gmt_lines_total"] += 1
            fields = line.split("\t")
            if len(fields) < 4:
                continue
            # Frozen BRCA manifest contract: pathway_name,stable_id,type,gene_symbols...
            pathway_name, stable_id = fields[0], fields[1]
            members_all = []
            seen = set()
            for raw in fields[3:]:
                g = norm_gene(raw)
                if g and g not in seen:
                    members_all.append(g)
                    seen.add(g)
            if not members_all:
                continue
            stats["human_pathways"] += 1
            psize = len(members_all)
            members = sorted(set(members_all).intersection(genes))
            mapped.update(members)
            if len(members) < 2:
                continue
            pid = stable_id.strip() or pathway_name.strip()
            for a, b in itertools.combinations(members, 2):
                k = pair_key(a, b)
                rec = support.setdefault(k, {
                    "count": 0,
                    "min_size": None,
                    "pathway_ids": [],
                })
                rec["count"] += 1
                if rec["min_size"] is None or psize < rec["min_size"]:
                    rec["min_size"] = int(psize)
                if len(rec["pathway_ids"]) < 25 and pid not in rec["pathway_ids"]:
                    rec["pathway_ids"].append(pid)
    return support, mapped, stats


def build_reference_map(genes: list[str], biogrid_path: Path, reactome_path: Path, chunksize: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    gene_set = set(genes)
    bg_counts, bg_pubs, bg_mapped, bg_stats = parse_biogrid_physical(biogrid_path, gene_set, chunksize)
    react, react_mapped, react_stats = parse_reactome(reactome_path, gene_set)
    rows = []
    for a, b in itertools.combinations(sorted(genes), 2):
        k = pair_key(a, b)
        rr = react.get(k, {})
        bg = int(bg_counts.get(k, 0))
        rcount = int(rr.get("count", 0))
        min_size = rr.get("min_size")
        le25 = bool(min_size is not None and int(min_size) <= 25)
        le50 = bool(min_size is not None and int(min_size) <= 50)
        le100 = bool(min_size is not None and int(min_size) <= 100)
        physical = bg > 0
        any50 = physical or le50
        rows.append({
            "gene_a": a,
            "gene_b": b,
            "pair_key": k,
            "biogrid_physical": bool(physical),
            "biogrid_record_count": bg,
            "biogrid_publication_count": len(bg_pubs.get(k, set())),
            "reactome_shared_any": bool(rcount > 0),
            "reactome_shared_pathway_count": rcount,
            "reactome_min_shared_pathway_size": float(min_size) if min_size is not None else np.nan,
            "reactome_shared_le25": le25,
            "reactome_shared_le50": le50,
            "reactome_shared_le100": le100,
            "reactome_shared_pathway_ids": json.dumps(rr.get("pathway_ids", []), ensure_ascii=False),
            "primary_physical_support": bool(physical),
            "primary_specific_pathway_support": bool(le50),
            "primary_any_specific_support": bool(any50),
            "primary_multi_source_support": bool(physical and le50),
            "primary_reference_unmatched": bool(not any50),
        })
    ref = pd.DataFrame(rows)
    if len(ref) != len(genes) * (len(genes) - 1) // 2:
        raise RuntimeError("Reference pair-universe cardinality mismatch")

    # Frozen Step67 degree definition: degree in primary any-specific union graph.
    degree = {g: 0 for g in genes}
    for r in ref[ref["primary_any_specific_support"]].itertuples(index=False):
        degree[r.gene_a] += 1
        degree[r.gene_b] += 1
    dser = pd.Series(degree, dtype=float).sort_index()
    try:
        bins = pd.qcut(dser, q=5, labels=False, duplicates="drop")
        if bins.isna().all():
            raise ValueError("all degree bins missing")
        bins = bins.fillna(0).astype(int)
    except Exception:
        bins = pd.Series(0, index=dser.index, dtype=int)
    degree_bin = {g: int(bins.loc[g]) for g in bins.index}
    ref["gene_a_primary_reference_degree"] = ref["gene_a"].map(degree).astype(int)
    ref["gene_b_primary_reference_degree"] = ref["gene_b"].map(degree).astype(int)
    ref["gene_a_degree_bin"] = ref["gene_a"].map(degree_bin).astype(int)
    ref["gene_b_degree_bin"] = ref["gene_b"].map(degree_bin).astype(int)
    ref["degree_bin_stratum"] = [
        f"{min(a,b)}::{max(a,b)}"
        for a, b in zip(ref["gene_a_degree_bin"], ref["gene_b_degree_bin"])
    ]
    meta = {
        "biogrid_stats": bg_stats,
        "reactome_stats": react_stats,
        "biogrid_mapped_gene_count": len(bg_mapped),
        "reactome_mapped_gene_count": len(react_mapped),
        "requested_degree_bins": 5,
        "actual_degree_bins": int(bins.nunique()),
        "pair_counts": {
            "physical": int(ref["primary_physical_support"].sum()),
            "reactome_any": int(ref["reactome_shared_any"].sum()),
            "reactome_le25": int(ref["reactome_shared_le25"].sum()),
            "reactome_le50": int(ref["reactome_shared_le50"].sum()),
            "reactome_le100": int(ref["reactome_shared_le100"].sum()),
            "any_specific": int(ref["primary_any_specific_support"].sum()),
            "multi_source": int(ref["primary_multi_source_support"].sum()),
            "reference_unmatched": int(ref["primary_reference_unmatched"].sum()),
        },
        "degree_by_gene": degree,
        "degree_bin_by_gene": degree_bin,
    }
    return ref, meta


def assign_degree_bins(
    ref: pd.DataFrame,
    degree_by_gene: dict[str, int],
    requested_bins: int,
) -> tuple[pd.DataFrame, dict[str, int], int]:
    """Assign deterministic quantile bins to the frozen primary-reference degree.

    This does not alter any reference support label.  It only defines the
    nuisance-matching strata used by the degree-matched null.
    """
    out = ref.copy()
    dser = pd.Series(degree_by_gene, dtype=float).sort_index()
    if requested_bins <= 1:
        bins = pd.Series(0, index=dser.index, dtype=int)
    else:
        try:
            bins = pd.qcut(
                dser, q=int(requested_bins), labels=False, duplicates="drop"
            )
            if bins.isna().all():
                raise ValueError("all degree bins missing")
            bins = bins.fillna(0).astype(int)
        except Exception:
            bins = pd.Series(0, index=dser.index, dtype=int)
    degree_bin = {g: int(bins.loc[g]) for g in bins.index}
    out["gene_a_degree_bin"] = out["gene_a"].map(degree_bin).astype(int)
    out["gene_b_degree_bin"] = out["gene_b"].map(degree_bin).astype(int)
    out["degree_bin_stratum"] = [
        f"{min(a,b)}::{max(a,b)}"
        for a, b in zip(out["gene_a_degree_bin"], out["gene_b_degree_bin"])
    ]
    return out, degree_bin, int(bins.nunique())


def degree_matching_feasibility(
    ref: pd.DataFrame,
    topk: pd.DataFrame,
    requested_bins: int,
    degree_by_gene: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Use the finest <= requested binning for which every Top-K unit can be
    sampled exactly without replacement after excluding its observed pairs.

    The fallback is deterministic and feasibility-only: 5 -> 4 -> ... -> 1.
    It never looks at Known-support outcomes and never changes Top-K membership.
    """
    attempts: list[dict[str, Any]] = []
    last_detail = pd.DataFrame()
    for q in range(int(requested_bins), 0, -1):
        trial, degree_bin, actual_bins = assign_degree_bins(ref, degree_by_gene, q)
        pair_to_stratum = trial.set_index("pair_key")["degree_bin_stratum"].to_dict()
        total_by_stratum = trial["degree_bin_stratum"].astype(str).value_counts().to_dict()
        details = []
        all_ok = True
        for (method, subtype), g in topk.groupby(["method", "subtype"], sort=True):
            observed_keys = g["skeleton_edge_key"].astype(str).tolist()
            strata = [str(pair_to_stratum[k]) for k in observed_keys]
            need = Counter(strata)
            for stratum, required in sorted(need.items()):
                total = int(total_by_stratum.get(stratum, 0))
                pool_after_exclusion = int(total - required)
                feasible = bool(pool_after_exclusion >= int(required))
                all_ok = all_ok and feasible
                details.append({
                    "requested_degree_bins": int(requested_bins),
                    "attempted_quantile_bins": int(q),
                    "actual_degree_bins": int(actual_bins),
                    "method": str(method),
                    "subtype": int(subtype),
                    "degree_bin_stratum": str(stratum),
                    "observed_required": int(required),
                    "stratum_total_pairs": int(total),
                    "pool_after_observed_exclusion": int(pool_after_exclusion),
                    "exact_without_replacement_feasible": feasible,
                })
        detail = pd.DataFrame(details)
        last_detail = detail
        attempts.append({
            "attempted_quantile_bins": int(q),
            "actual_degree_bins": int(actual_bins),
            "feasible": bool(all_ok),
            "failing_strata": int((~detail["exact_without_replacement_feasible"]).sum()) if len(detail) else 0,
        })
        if all_ok:
            meta = {
                "requested_degree_bins": int(requested_bins),
                "selected_quantile_bins": int(q),
                "actual_degree_bins": int(actual_bins),
                "adaptive_feasibility_fallback_used": bool(q != int(requested_bins)),
                "fallback_rule": "deterministic 5->4->3->2->1 until every available method×subtype exact-stratum null is feasible",
                "selection_uses_reference_support_outcome": False,
                "selection_changes_topk": False,
                "attempts": attempts,
            }
            return trial, meta, detail
    # q=1 should be feasible for the present cancer universes unless a Top-K unit
    # consumes more than half of the complete pair universe.  Keep a hard guard.
    raise RuntimeError(
        "Degree-matched null remains infeasible even with one degree bin. "
        "Do not switch to replacement sampling or pad/drop observed edges.\n"
        + last_detail.loc[
            ~last_detail["exact_without_replacement_feasible"]
        ].head(30).to_string(index=False)
    )


# ------------------------------- Top-K freeze --------------------------------

def build_skeleton_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not {"source_gene", "target_gene"}.issubset(out.columns):
        raise KeyError("Unified registry must contain source_gene,target_gene")
    out["source_gene"] = out["source_gene"].map(norm_gene)
    out["target_gene"] = out["target_gene"].map(norm_gene)
    out["skeleton_edge_key"] = [pair_key(a, b) for a, b in zip(out["source_gene"], out["target_gene"])]
    parts = out["skeleton_edge_key"].str.split("__PAIR__", n=1, expand=True)
    out["skeleton_gene_a"] = parts[0]
    out["skeleton_gene_b"] = parts[1]
    return out


def freeze_unit_topk(unit: pd.DataFrame, method: str, requested_k: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    x = build_skeleton_columns(unit)

    # Unified Registry intentionally preserves method-native schemas.  Because the
    # tables are concatenated with sort=False, a column such as candidate_rank can
    # exist globally while being NA for a method that uses a different native rank.
    # GRNFormer is exactly such a case: its frozen model-native skeleton ranking is
    # skeleton_rank (or equivalently descending skeleton_score + lexical key), not
    # the generic candidate_rank field.  Do not fabricate candidate_rank values.
    if "base_edge_score" in x.columns:
        x["_base_score_num"] = pd.to_numeric(x["base_edge_score"], errors="coerce")
    else:
        x["_base_score_num"] = np.nan

    ranking_source_column = ""

    if method == "grnformer":
        rank_col = None
        for col in ("skeleton_rank", "native_full_rank"):
            if col in x.columns:
                vals = pd.to_numeric(x[col], errors="coerce")
                if vals.notna().all():
                    rank_col = col
                    x["_grnformer_rank_num"] = vals
                    break

        if rank_col is not None:
            if (x["_grnformer_rank_num"] <= 0).any():
                raise RuntimeError(
                    f"grnformer: {rank_col} must be positive for frozen model-native ranking"
                )
            x = x.sort_values(
                ["_grnformer_rank_num", "skeleton_edge_key"],
                ascending=[True, True], kind="mergesort",
            )
            ranking_rule = "GRNFORMER_NATIVE_SKELETON_RANK_ASC"
            ranking_source_column = rank_col
        elif "skeleton_score" in x.columns:
            score = pd.to_numeric(x["skeleton_score"], errors="coerce")
            if score.notna().all():
                x["_grnformer_score_num"] = score
                x = x.sort_values(
                    ["_grnformer_score_num", "skeleton_edge_key"],
                    ascending=[False, True], kind="mergesort",
                )
                ranking_rule = "GRNFORMER_SKELETON_SCORE_DESC_LEXICAL_TIEBREAK"
                ranking_source_column = "skeleton_score"
            elif x["_base_score_num"].notna().all():
                # Frozen BRCA GRNFormer registry harmonization defines
                # base_edge_score as max GRNFormer probability over reciprocal
                # directions for the skeleton audit unit.  The multi-cancer
                # registry can preserve this harmonized score while omitting the
                # source skeleton_rank/skeleton_score columns.  Sorting this score
                # descending with lexical skeleton tie-break exactly reproduces
                # the frozen model-native skeleton ordering; it does NOT invent a
                # candidate rank.
                x = x.sort_values(
                    ["_base_score_num", "skeleton_edge_key"],
                    ascending=[False, True], kind="mergesort",
                )
                ranking_rule = "GRNFORMER_HARMONIZED_BASE_EDGE_SCORE_DESC_LEXICAL_TIEBREAK"
                ranking_source_column = "base_edge_score"
            else:
                raise RuntimeError(
                    "grnformer: incomplete skeleton_score and no complete harmonized "
                    "base_edge_score; frozen model-native ordering cannot be recovered"
                )
        elif x["_base_score_num"].notna().all():
            # See comment above: for GRNFormer only, base_edge_score is a frozen
            # registry alias for max_grnformer_probability_over_directions.
            x = x.sort_values(
                ["_base_score_num", "skeleton_edge_key"],
                ascending=[False, True], kind="mergesort",
            )
            ranking_rule = "GRNFORMER_HARMONIZED_BASE_EDGE_SCORE_DESC_LEXICAL_TIEBREAK"
            ranking_source_column = "base_edge_score"
        else:
            candidates = [
                c for c in ("candidate_rank", "skeleton_rank", "native_full_rank",
                            "skeleton_score", "base_edge_score") if c in x.columns
            ]
            nonnull = {c: int(x[c].notna().sum()) for c in candidates}
            raise RuntimeError(
                "grnformer: frozen benchmark requires model-native skeleton_rank, "
                "skeleton_score, or the frozen harmonized base_edge_score alias; "
                "no complete ranking field was found. "
                f"Available ranking-like columns/non-null counts={nonnull}"
            )

    elif method in TREE_METHODS:
        if "candidate_rank" not in x.columns:
            raise KeyError(f"{method}: candidate_rank absent; cannot perform frozen Tree-GRN Top-K")
        x["_candidate_rank_num"] = pd.to_numeric(x["candidate_rank"], errors="coerce")
        if x["_candidate_rank_num"].isna().any():
            raise RuntimeError(f"{method}: candidate_rank contains missing/non-numeric values")
        if x["_base_score_num"].isna().any():
            raise RuntimeError(
                f"{method}: frozen benchmark requires base_edge_score for global Tree-GRN ranking"
            )
        # Frozen BRCA tree policy: target-normalized importance descending,
        # lower target-local rank, deterministic genes, then reciprocal collapse.
        x = x.sort_values(
            ["_base_score_num", "_candidate_rank_num", "source_gene", "target_gene"],
            ascending=[False, True, True, True], kind="mergesort",
        )
        ranking_rule = "TREE_GLOBAL_BASE_EDGE_SCORE_DESC_THEN_NATIVE_RANK_RECIPROCAL_COLLAPSE"
        ranking_source_column = "base_edge_score+candidate_rank"

    else:
        if "candidate_rank" not in x.columns:
            raise KeyError(f"{method}: candidate_rank absent; cannot perform non-circular Top-K freeze")
        x["_candidate_rank_num"] = pd.to_numeric(x["candidate_rank"], errors="coerce")
        if x["_candidate_rank_num"].isna().any():
            raise RuntimeError(
                f"{method}: candidate_rank contains missing/non-numeric values; "
                "do not invent ranks in Benchmark mode"
            )
        # Other formal methods expose model-condition global skeleton/candidate rank.
        # Preserve rank; for reciprocal/tie rows use higher |base score| only as a
        # deterministic within-rank representative, never across ranks.
        x["_abs_base"] = x["_base_score_num"].abs().fillna(-np.inf)
        x = x.sort_values(
            ["_candidate_rank_num", "_abs_base", "source_gene", "target_gene"],
            ascending=[True, False, True, True], kind="mergesort",
        )
        ranking_rule = "MODEL_NATIVE_CANDIDATE_RANK_ASC_RECIPROCAL_COLLAPSE"
        ranking_source_column = "candidate_rank"

    x = x.drop_duplicates("skeleton_edge_key", keep="first").copy()
    x["benchmark_global_rank"] = np.arange(1, len(x) + 1, dtype=int)
    effective_k = min(int(requested_k), int(len(x)))
    top = x.head(effective_k).copy()
    top["requested_k"] = int(requested_k)
    top["effective_k"] = int(effective_k)
    top["capacity_limited_benchmark_unit"] = bool(effective_k < requested_k)
    return top, {
        "ranking_rule": ranking_rule,
        "ranking_source_column": ranking_source_column,
        "unique_skeleton_capacity": int(len(x)),
        "requested_k": int(requested_k),
        "effective_k": int(effective_k),
        "capacity_limited": bool(effective_k < requested_k),
    }


def freeze_topk(registry: pd.DataFrame, availability: pd.DataFrame, subtypes: list[int], requested_k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = build_skeleton_columns(registry)
    all_top = []
    qc = []
    for method in FORMAL_METHODS:
        a = availability[availability["method"].astype(str).str.lower().eq(method)]
        if len(a) != 1:
            raise RuntimeError(f"Availability inventory must contain one row for {method}; got {len(a)}")
        ar = a.iloc[0]
        available = to_bool_scalar(ar.get("method_available", False))
        status = str(ar.get("availability_status", ""))
        if not available:
            for subtype in subtypes:
                qc.append({
                    "method": method, "subtype": subtype,
                    "availability_status": status, "method_available": False,
                    "requested_k": requested_k, "effective_k": 0,
                    "unique_skeleton_capacity": 0, "capacity_limited": False,
                    "ranking_rule": "NOT_APPLICABLE_METHOD_UNAVAILABLE",
                })
            continue
        m = registry[registry["method"].astype(str).str.lower().eq(method)].copy()
        for subtype in subtypes:
            unit = m[pd.to_numeric(m["subtype"], errors="raise").astype(int).eq(subtype)].copy()
            if unit.empty:
                raise RuntimeError(f"{method} subtype {subtype}: registry unit unexpectedly empty")
            top, rec = freeze_unit_topk(unit, method, requested_k)
            if len(top) == 0:
                raise RuntimeError(f"{method} subtype {subtype}: zero benchmark candidates")
            top["method"] = method
            top["subtype"] = int(subtype)
            all_top.append(top)
            qc.append({
                "method": method, "subtype": int(subtype),
                "availability_status": status, "method_available": True,
                **rec,
            })
    if not all_top:
        raise RuntimeError("No available benchmark Top-K units")
    topk = pd.concat(all_top, ignore_index=True, sort=False)
    unit_qc = pd.DataFrame(qc)
    dup = topk.duplicated(["method", "subtype", "skeleton_edge_key"], keep=False)
    if dup.any():
        raise RuntimeError(f"Top-K freeze contains {int(dup.sum())} duplicate method/subtype skeleton rows")
    return topk, unit_qc


# --------------------------- Known + robust tracks ----------------------------

def join_reference(topk: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    ref_cols = [
        "pair_key", "biogrid_physical", "reactome_shared_any",
        "reactome_shared_le25", "reactome_shared_le50", "reactome_shared_le100",
        "primary_physical_support", "primary_specific_pathway_support",
        "primary_any_specific_support", "primary_multi_source_support",
        "primary_reference_unmatched", "degree_bin_stratum",
    ]
    joined = topk.merge(
        ref[ref_cols], left_on="skeleton_edge_key", right_on="pair_key",
        how="left", validate="many_to_one", indicator=True,
    )
    if (joined["_merge"] != "both").any():
        bad = joined.loc[joined["_merge"] != "both", ["method", "subtype", "skeleton_edge_key"]].head(20)
        raise RuntimeError("Top-K pair absent from frozen reference universe:\n" + bad.to_string(index=False))
    joined = joined.drop(columns=["_merge", "pair_key"])
    status = joined["native_status"].astype(str)
    unknown = sorted(set(status.dropna()) - ALLOWED_STATUSES)
    if unknown:
        raise RuntimeError(f"Unrecognized Native status in Top-K: {unknown}")
    joined["native_high"] = status.eq(HIGH_STATUS)
    joined["edge_profile_class"] = np.select(
        [
            bool_series(joined["primary_any_specific_support"]) & joined["native_high"],
            bool_series(joined["primary_any_specific_support"]) & ~joined["native_high"],
            bool_series(joined["primary_reference_unmatched"]) & joined["native_high"],
            bool_series(joined["primary_reference_unmatched"]) & ~joined["native_high"],
        ],
        ["K1_KNOWN_SUPPORTED_NATIVE_HIGH", "K2_KNOWN_SUPPORTED_NOT_HIGH", "N1_REFERENCE_UNMATCHED_NATIVE_HIGH", "N2_REFERENCE_UNMATCHED_NOT_HIGH"],
        default="UNCLASSIFIED",
    )
    if (joined["edge_profile_class"] == "UNCLASSIFIED").any():
        raise RuntimeError("Known/unmatched profile failed to partition Top-K rows")
    joined["primary_n1"] = joined["edge_profile_class"].eq("N1_REFERENCE_UNMATCHED_NATIVE_HIGH")
    return joined


def known_unit_summary(x: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, subtype), g in x.groupby(["method", "subtype"], sort=True):
        n = len(g)
        unmatched = int(bool_series(g["primary_reference_unmatched"]).sum())
        n1 = int(g["primary_n1"].sum())
        rows.append({
            "method": method, "subtype": int(subtype), "effective_k": n,
            "physical_fraction": safe_fraction(int(bool_series(g["primary_physical_support"]).sum()), n),
            "specific_pathway_fraction": safe_fraction(int(bool_series(g["primary_specific_pathway_support"]).sum()), n),
            "any_specific_fraction": safe_fraction(int(bool_series(g["primary_any_specific_support"]).sum()), n),
            "multi_source_fraction": safe_fraction(int(bool_series(g["primary_multi_source_support"]).sum()), n),
            "reference_unmatched_fraction": safe_fraction(unmatched, n),
            "native_high_fraction": safe_fraction(int(g["native_high"].sum()), n),
            "primary_n1_fraction": safe_fraction(n1, n),
            "robust_among_unmatched": safe_fraction(n1, unmatched),
            "reactome_le25_any_fraction": safe_fraction(int((bool_series(g["primary_physical_support"]) | bool_series(g["reactome_shared_le25"])).sum()), n),
            "reactome_le100_any_fraction": safe_fraction(int((bool_series(g["primary_physical_support"]) | bool_series(g["reactome_shared_le100"])).sum()), n),
        })
    return pd.DataFrame(rows)


def reduce_method_context(method_edge: pd.DataFrame) -> pd.DataFrame:
    m = build_skeleton_columns(method_edge)
    needed = [
        "method", "subtype", "skeleton_edge_key",
        "eligible_independent_cross_family_supported",
        "conditional_external_cross_family_supported",
        "same_family_positive_replication",
        "local_topology_status", "focal_context_profile",
        "eligible_independent_family_support_count",
    ]
    missing = [c for c in needed if c not in m.columns]
    if missing:
        raise RuntimeError("Step150 method_edge_context missing benchmark fields: " + ", ".join(missing))
    rows = []
    for key, g in m.groupby(["method", "subtype", "skeleton_edge_key"], sort=False):
        consistency_cols = [
            "eligible_independent_cross_family_supported",
            "conditional_external_cross_family_supported",
            "same_family_positive_replication",
            "local_topology_status", "focal_context_profile",
            "eligible_independent_family_support_count",
        ]
        rec = {"method": key[0], "subtype": int(key[1]), "skeleton_edge_key": key[2]}
        for c in consistency_cols:
            vals = g[c].astype(str).drop_duplicates().tolist()
            if len(vals) != 1:
                raise RuntimeError(f"Step150 focal-context inconsistency for {key}, column={c}: {vals}")
            rec[c] = g[c].iloc[0]
        rows.append(rec)
    return pd.DataFrame(rows)


def attach_n1_context(profile_edges: pd.DataFrame, method_context: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reduced = reduce_method_context(method_context)
    joined = profile_edges.merge(
        reduced, on=["method", "subtype", "skeleton_edge_key"],
        how="left", validate="many_to_one", indicator=True,
    )
    if (joined["_merge"] != "both").any():
        bad = joined.loc[joined["_merge"] != "both", ["method", "subtype", "skeleton_edge_key"]].head(20)
        raise RuntimeError("Benchmark Top-K rows missing Step150 focal context:\n" + bad.to_string(index=False))
    joined = joined.drop(columns="_merge")
    joined["n1_cf"] = joined["primary_n1"] & bool_series(joined["eligible_independent_cross_family_supported"])
    joined["n1_context_profile"] = np.where(
        ~joined["primary_n1"], "NOT_PRIMARY_N1",
        np.where(
            bool_series(joined["eligible_independent_cross_family_supported"]), "N1-CF",
            np.where(
                bool_series(joined["conditional_external_cross_family_supported"]), "N1-CE",
                np.where(
                    bool_series(joined["same_family_positive_replication"]), "N1-SF",
                    np.where(
                        joined["local_topology_status"].astype(str).isin({"HIGH_LOCAL_TOPOLOGY_SUPPORT", "MODERATE_LOCAL_TOPOLOGY_SUPPORT"}),
                        "N1-SE",
                        np.where(joined["local_topology_status"].notna(), "N1-SL", "N1-NC"),
                    ),
                ),
            ),
        ),
    )
    n1 = joined[joined["primary_n1"]].copy()
    return joined, n1


# --------------------------- degree-matched control ---------------------------
METRICS = {
    "physical": "primary_physical_support",
    "specific_pathway": "primary_specific_pathway_support",
    "any_specific": "primary_any_specific_support",
    "multi_source": "primary_multi_source_support",
}


def matched_sample(ref: pd.DataFrame, observed: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    observed_keys = set(observed["skeleton_edge_key"].astype(str))
    need = Counter(observed["degree_bin_stratum"].astype(str))
    pieces = []
    for stratum, count in sorted(need.items()):
        pool = ref[
            ref["degree_bin_stratum"].astype(str).eq(stratum)
            & ~ref["pair_key"].astype(str).isin(observed_keys)
        ]
        if len(pool) < count:
            raise RuntimeError(
                f"Degree-match stratum {stratum}: pool={len(pool)} < required={count}; "
                "cannot preserve frozen exact-stratum null without replacement."
            )
        idx = rng.choice(pool.index.to_numpy(), size=int(count), replace=False)
        pieces.append(ref.loc[idx])
    sampled = pd.concat(pieces, ignore_index=True)
    if len(sampled) != len(observed) or sampled["pair_key"].duplicated().any():
        raise RuntimeError("Degree-matched replicate cardinality/uniqueness failure")
    return sampled


def degree_control(profile_edges: pd.DataFrame, ref: pd.DataFrame, n_random: int, base_seed: int) -> pd.DataFrame:
    rows = []
    methods = sorted(profile_edges["method"].unique().tolist())
    for method in methods:
        mx = profile_edges[profile_edges["method"].eq(method)]
        units = [(int(s), g.copy()) for s, g in mx.groupby("subtype", sort=True)]
        # Frozen expanded-method benchmark convention: one deterministic
        # random stream per subtype, seed = base_seed + subtype*10007.
        # Step74B then aggregates the same replicate index across subtypes
        # to form a model-level null statistic.
        rng_by_subtype = {
            int(subtype): np.random.default_rng(int(base_seed + int(subtype) * 10007))
            for subtype, _ in units
        }
        observed = {
            name: float(np.mean([bool_series(g[col]).mean() for _, g in units]))
            for name, col in METRICS.items()
        }
        null = {name: np.empty(n_random, dtype=float) for name in METRICS}
        for rep in range(n_random):
            unit_metric_values = {name: [] for name in METRICS}
            for subtype, g in units:
                sample = matched_sample(ref, g, rng_by_subtype[int(subtype)])
                for name, col in METRICS.items():
                    unit_metric_values[name].append(float(bool_series(sample[col]).mean()))
            for name in METRICS:
                null[name][rep] = float(np.mean(unit_metric_values[name]))
        for name in METRICS:
            arr = null[name]
            obs = observed[name]
            rows.append({
                "method": method,
                "metric": name,
                "n_subtypes": len(units),
                "requested_k": int(profile_edges["requested_k"].iloc[0]),
                "effective_k_min": int(min(len(g) for _, g in units)),
                "effective_k_max": int(max(len(g) for _, g in units)),
                "n_random": int(n_random),
                "observed_fraction": obs,
                "null_mean": float(np.mean(arr)),
                "null_sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "null_q025": float(np.quantile(arr, 0.025)),
                "null_median": float(np.median(arr)),
                "null_q975": float(np.quantile(arr, 0.975)),
                "enrichment_ratio": float(obs / np.mean(arr)) if np.mean(arr) > 0 else np.nan,
                "empirical_p_one_sided": float((1 + np.sum(arr >= obs)) / (n_random + 1)),
                "model_statistic": "mean subtype support fraction",
                "matching": "exact unordered endpoint primary-reference-degree-bin-pair stratum counts",
            })
    return pd.DataFrame(rows)


# ------------------------------ model profiles --------------------------------

def aggregate_profile(profile_edges: pd.DataFrame, unit_summary: pd.DataFrame, degree: pd.DataFrame, availability: pd.DataFrame, requested_k: int) -> pd.DataFrame:
    rows = []
    for method in FORMAL_METHODS:
        a = availability[availability["method"].astype(str).str.lower().eq(method)]
        if len(a) != 1:
            raise RuntimeError(f"Method availability missing {method}")
        ar = a.iloc[0]
        available = to_bool_scalar(ar.get("method_available", False))
        row = {
            "method": method,
            "method_family": METHOD_FAMILY[method],
            "information_condition": INFORMATION_CONDITION[method],
            "conditional_external_information": method in CONDITIONAL_METHODS,
            "availability_status": str(ar.get("availability_status", "")),
            "method_available": available,
            "requested_k": int(requested_k),
        }
        if not available:
            row.update({
                "n_subtypes": 0, "effective_k_min": 0, "effective_k_mean": np.nan,
                "capacity_limited_unit_count": 0,
                "known_any_specific_mean": np.nan, "known_any_specific_sd": np.nan,
                "reference_unmatched_mean": np.nan,
                "degree_enrichment_ratio": np.nan, "degree_empirical_p": np.nan,
                "native_high_mean": np.nan, "primary_n1_mean": np.nan,
                "primary_n1_occurrences": 0, "final_n1_cf_count": 0,
                "final_n1_cf_fraction": np.nan,
            })
            rows.append(row)
            continue
        u = unit_summary[unit_summary["method"].eq(method)].sort_values("subtype")
        e = profile_edges[profile_edges["method"].eq(method)]
        d = degree[(degree["method"].eq(method)) & (degree["metric"].eq("any_specific"))]
        if len(d) != 1:
            raise RuntimeError(f"Degree control expected one any_specific row for {method}; got {len(d)}")
        n1 = e[e["primary_n1"]]
        cf = int(n1["n1_cf"].sum()) if len(n1) else 0
        row.update({
            "n_subtypes": int(len(u)),
            "effective_k_min": int(u["effective_k"].min()),
            "effective_k_mean": float(u["effective_k"].mean()),
            "capacity_limited_unit_count": int((u["effective_k"] < requested_k).sum()),
            "known_any_specific_mean": float(u["any_specific_fraction"].mean()),
            "known_any_specific_sd": float(u["any_specific_fraction"].std(ddof=1)) if len(u) > 1 else 0.0,
            "reference_unmatched_mean": float(u["reference_unmatched_fraction"].mean()),
            "degree_enrichment_ratio": float(d.iloc[0]["enrichment_ratio"]),
            "degree_empirical_p": float(d.iloc[0]["empirical_p_one_sided"]),
            "native_high_mean": float(u["native_high_fraction"].mean()),
            "primary_n1_mean": float(u["primary_n1_fraction"].mean()),
            "primary_n1_occurrences": int(e["primary_n1"].sum()),
            "final_n1_cf_count": cf,
            "final_n1_cf_fraction": safe_fraction(cf, int(e["primary_n1"].sum())),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def common_k_sensitivity(profile_edges: pd.DataFrame, requested_k: int) -> tuple[int, pd.DataFrame]:
    counts = profile_edges.groupby(["method", "subtype"]).size()
    common_k = int(counts.min())
    rows = []
    if common_k >= requested_k:
        return common_k, pd.DataFrame()
    pref = profile_edges[profile_edges["benchmark_global_rank"] <= common_k].copy()
    for method, g in pref.groupby("method", sort=True):
        by = known_unit_summary(g)
        n1 = g[g["primary_n1"]]
        cf = int(n1["n1_cf"].sum()) if len(n1) else 0
        rows.append({
            "method": method, "common_k": common_k,
            "known_any_specific_mean": float(by["any_specific_fraction"].mean()),
            "reference_unmatched_mean": float(by["reference_unmatched_fraction"].mean()),
            "native_high_mean": float(by["native_high_fraction"].mean()),
            "primary_n1_mean": float(by["primary_n1_fraction"].mean()),
            "primary_n1_occurrences": int(g["primary_n1"].sum()),
            "n1_cf_count": cf,
            "n1_cf_fraction": safe_fraction(cf, int(g["primary_n1"].sum())),
            "note": "Matched-budget sensitivity only; primary benchmark remains capacity-aware requested Top-30.",
        })
    return common_k, pd.DataFrame(rows)


# --------------------------------- reporting ----------------------------------

def write_reference_outputs(out: Path, dataset: str, contract: dict[str, Any], ref: pd.DataFrame, meta: dict[str, Any], biogrid: Path, reactome: Path) -> None:
    d = out / "01_reference_map"
    d.mkdir(parents=True, exist_ok=True)
    ref_path = d / "reference_evidence_map_v0_2.parquet"
    ref.to_parquet(ref_path, index=False)
    pc = meta["pair_counts"]
    lines = [
        f"# {dataset} Reference Evidence Map v0.2", "",
        f"- Gene universe: `{contract['gene_count']}`",
        f"- Pair universe: `{len(ref)}` unordered pairs",
        "- Reference is Gold Standard: `False`",
        "- Reference-unmatched is negative: `False`",
        "- Primary functional evidence: `Reactome minimum shared pathway size <= 50`",
        "- Primary known support: `BioGRID physical OR Reactome<=50`", "",
        "| Evidence | Supported pairs | Fraction |",
        "|---|---:|---:|",
        f"| BioGRID physical | {pc['physical']} | {pc['physical']/len(ref):.2%} |",
        f"| Reactome any | {pc['reactome_any']} | {pc['reactome_any']/len(ref):.2%} |",
        f"| Reactome <=25 | {pc['reactome_le25']} | {pc['reactome_le25']/len(ref):.2%} |",
        f"| Reactome <=50 | {pc['reactome_le50']} | {pc['reactome_le50']/len(ref):.2%} |",
        f"| Reactome <=100 | {pc['reactome_le100']} | {pc['reactome_le100']/len(ref):.2%} |",
        f"| Primary any-specific | {pc['any_specific']} | {pc['any_specific']/len(ref):.2%} |",
        f"| Primary multi-source | {pc['multi_source']} | {pc['multi_source']/len(ref):.2%} |",
        f"| Primary reference-unmatched | {pc['reference_unmatched']} | {pc['reference_unmatched']/len(ref):.2%} |",
        "", "## Interpretation boundary", "",
        "BioGRID physical is direct physical-interaction reference evidence. Reactome is pathway-context evidence, not proof of direct molecular interaction. Database absence is not a negative biological label.",
    ]
    (d / "reference_evidence_summary.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "protocol": "MULTICANCER_REFERENCE_POLICY_V0_2_PORT",
        "dataset": dataset,
        "created_utc": now_utc(),
        "gene_universe_size": contract["gene_count"],
        "pair_universe_size": len(ref),
        "pair_semantics": "unordered_gene_pair",
        "reference_is_gold_standard": False,
        "reference_unmatched_is_negative": False,
        "resource_firewall": True,
        "reference_used_for_candidate_selection": False,
        "reference_used_for_native_audit": False,
        "reference_used_for_graph_context": False,
        "primary_policy": {
            "biogrid": "physical",
            "reactome_specific": "minimum shared pathway size <= 50",
            "any_specific": "BioGRID physical OR Reactome<=50",
            "multi_source": "BioGRID physical AND Reactome<=50",
        },
        "biogrid": {"release": "5.0.261", "path": str(biogrid), "sha256": sha256(biogrid)},
        "reactome": {"release": "97", "path": str(reactome), "sha256": sha256(reactome)},
        "mapping": {
            "biogrid_mapped_gene_count": meta["biogrid_mapped_gene_count"],
            "reactome_mapped_gene_count": meta["reactome_mapped_gene_count"],
        },
        "degree_matching": {
            "requested_bins": int(meta.get("requested_degree_bins", 5)),
            "actual_bins": int(meta["actual_degree_bins"]),
            "selected_quantile_bins": int(
                meta.get("degree_matching_feasibility", {}).get(
                    "selected_quantile_bins", meta.get("requested_degree_bins", 5)
                )
            ),
            "adaptive_feasibility_fallback_used": bool(
                meta.get("degree_matching_feasibility", {}).get(
                    "adaptive_feasibility_fallback_used", False
                )
            ),
            "degree_graph": "primary_any_specific_reference_graph",
            "matching": "exact unordered endpoint degree-bin-pair stratum counts; observed Top-K excluded; sampling without replacement",
        },
        "pair_counts": meta["pair_counts"],
        "outputs": {"reference_map": str(ref_path), "reference_map_sha256": sha256(ref_path)},
    }
    write_json(manifest, d / "reference_evidence_manifest.json")


def build_summary(dataset: str, contract: dict[str, Any], profile: pd.DataFrame, unit_qc: pd.DataFrame, common_k: int, n_random: int, ref_meta: dict[str, Any]) -> str:
    display = profile.copy()
    cols = [
        "method", "availability_status", "effective_k_min",
        "known_any_specific_mean", "degree_enrichment_ratio", "degree_empirical_p",
        "native_high_mean", "primary_n1_mean", "primary_n1_occurrences",
        "final_n1_cf_count", "final_n1_cf_fraction", "conditional_external_information",
    ]
    display = display[cols]
    lines = [
        f"# {dataset} 10-Method Evidence-Aware Benchmark v1.0.3", "",
        "This is a multidimensional evidence profile, not a scalar model score or ranking.", "",
        "## Frozen benchmark contract", "",
        f"- Dataset: `{dataset}`",
        f"- Gene universe: `{contract['gene_count']}`",
        f"- Subtypes: `{contract['subtypes']}`",
        "- Primary requested K: `30` per available method × subtype",
        f"- Common-K sensitivity: `{common_k}`",
        f"- Degree-matched random replicates: `{n_random}`",
        f"- Degree bins requested / selected / actual: `5 / {ref_meta.get('degree_matching_feasibility', {}).get('selected_quantile_bins', 5)} / {ref_meta.get('actual_degree_bins')}`",
        f"- Adaptive degree-bin feasibility fallback used: `{ref_meta.get('degree_matching_feasibility', {}).get('adaptive_feasibility_fallback_used', False)}`",
        "- Reference policy: `BioGRID physical OR Reactome minimum shared pathway size <=50`",
        "- Reference is Gold Standard: `False`",
        "- Reference-unmatched is negative: `False`",
        "- Overall composite score: `False`",
        "- Step160/170 read by Benchmark: `False`", "",
        "## Reference density", "",
        pd.DataFrame([ref_meta["pair_counts"]]).to_markdown(index=False), "",
        "## Final model evidence profile", "",
        display.to_markdown(index=False), "",
    ]
    cap = unit_qc[bool_series(unit_qc["capacity_limited"])] if "capacity_limited" in unit_qc.columns else pd.DataFrame()
    if not cap.empty:
        lines += [
            "## Capacity-limited benchmark units", "",
            cap[["method", "subtype", "requested_k", "effective_k", "unique_skeleton_capacity"]].to_markdown(index=False), "",
            "No edges were padded or invented. The primary view remains requested Top-30 with method-native effective K; common-K is reported only as a matched-budget sensitivity.", "",
        ]
    lines += [
        "## Interpretation boundary", "",
        "- Known support fraction is not Precision@K because the Reference Map is not a Gold Standard.",
        "- Reference-unmatched does not mean false.",
        "- Native-HIGH does not mean biological truth.",
        "- Primary N1 is a putative robust reference-unmatched relation, not confirmed novel biology.",
        "- N1-CF is strict eligible cross-family computational convergence, not independent biological validation.",
        "- GRNFormer and GIRAFFE are conditional external-information methods; their own families do not contribute strict independent-family votes.",
        "- OV-WGCNA or any future scientific-gate-unavailable method remains in the 10-method inventory with no fabricated Benchmark edges.",
        "- Final A-F tiers are mechanism-mode outputs and are intentionally not benchmark metrics.",
    ]
    return "\n".join(lines)


# ----------------------------------- main -------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--step126f-root", type=Path, default=DEFAULT_STEP126F)
    ap.add_argument("--dataset", required=True, choices=["GBM", "LGG", "OV"])
    ap.add_argument("--biogrid", type=Path, default=DEFAULT_BIOGRID)
    ap.add_argument("--reactome-gmt", type=Path, default=DEFAULT_REACTOME)
    ap.add_argument("--requested-k", type=int, default=30)
    ap.add_argument("--degree-bins", type=int, default=5, help="Frozen primary protocol requires 5; other values are rejected.")
    ap.add_argument("--n-random", type=int, default=1000)
    ap.add_argument("--base-seed", type=int, default=2024)
    ap.add_argument("--biogrid-chunksize", type=int, default=200000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-provenance-drift", action="store_true", help="Exploratory only; do not use for formal cross-dataset comparison without documenting the change.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    dataset = args.dataset.upper()
    if args.requested_k != 30:
        raise RuntimeError("Formal Step180 v1.0.3 freezes requested K=30. Use a separate sensitivity run rather than changing primary K.")
    if args.degree_bins != 5:
        raise RuntimeError("Formal Step180 v1.0.3 freezes requested degree bins=5.")
    if args.n_random < 100:
        raise RuntimeError("Formal degree-matched control requires at least 100 random replicates; default/frozen comparison uses 1000.")

    contract = load_dataset_contract(args.step126f_root.resolve(), dataset)
    run_root = root / "runs" / f"{dataset}_results_expanded_v1"
    registry_dir = run_root / "02_unified_registry"
    graph_dir = run_root / "03_graph_context"
    registry_path = registry_dir / "unified_audited_edges.parquet"
    availability_path = registry_dir / "method_availability.csv"
    registry_manifest = registry_dir / "run_manifest.json"
    method_context_path = graph_dir / "method_edge_context.parquet"
    graph_manifest = graph_dir / "run_manifest.json"
    for p in [registry_path, availability_path, registry_manifest, method_context_path, graph_manifest, args.biogrid.resolve(), args.reactome_gmt.resolve()]:
        if not p.is_file():
            raise FileNotFoundError(p)
    rm = json.loads(registry_manifest.read_text(encoding="utf-8"))
    gm = json.loads(graph_manifest.read_text(encoding="utf-8"))
    if rm.get("status") != "UNIFIED_NATIVE_REGISTRY_PASS":
        raise RuntimeError(f"Step180 blocked: Step140 status={rm.get('status')}")
    if gm.get("status") != "GRAPH_CONTEXT_AUDIT_PASS":
        raise RuntimeError(f"Step180 blocked: Step150 status={gm.get('status')}")
    if not args.allow_provenance_drift:
        observed_bg = sha256(args.biogrid.resolve())
        observed_re = sha256(args.reactome_gmt.resolve())
        if observed_bg != FROZEN_BIOGRID_SHA256:
            raise RuntimeError(f"Frozen BioGRID SHA256 mismatch: {observed_bg} != {FROZEN_BIOGRID_SHA256}")
        if observed_re != FROZEN_REACTOME_SHA256:
            raise RuntimeError(f"Frozen Reactome SHA256 mismatch: {observed_re} != {FROZEN_REACTOME_SHA256}")

    out = run_root / "06_evidence_aware_benchmark"
    manifest_path = out / "run_manifest.json"
    if args.resume and manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "EVIDENCE_AWARE_BENCHMARK_PASS":
            expected_hashes = old.get("inputs", {})
            if (
                expected_hashes.get("unified_registry_sha256") == sha256(registry_path)
                and expected_hashes.get("method_edge_context_sha256") == sha256(method_context_path)
                and expected_hashes.get("biogrid_sha256") == sha256(args.biogrid.resolve())
                and expected_hashes.get("reactome_sha256") == sha256(args.reactome_gmt.resolve())
            ):
                print(f"[SKIP] {dataset} Step180 benchmark already complete: {out}", flush=True)
                return
    if out.exists():
        if args.force or args.resume:
            archive_dir(out)
        else:
            raise FileExistsError(f"Benchmark output exists: {out}; use --resume or --force")
    out.mkdir(parents=True, exist_ok=True)

    print(f"[REFERENCE] {dataset}: build dataset-specific BioGRID/Reactome reference map", flush=True)
    ref, ref_meta = build_reference_map(
        contract["genes"], args.biogrid.resolve(), args.reactome_gmt.resolve(), args.biogrid_chunksize
    )

    print(f"[TOPK] {dataset}: freeze capacity-aware requested Top-{args.requested_k}", flush=True)
    registry = pd.read_parquet(registry_path)
    availability = pd.read_csv(availability_path)
    topk, unit_qc = freeze_topk(registry, availability, contract["subtypes"], args.requested_k)
    top_dir = out / "02_topk"
    top_dir.mkdir(parents=True, exist_ok=True)
    topk.to_parquet(top_dir / "topk_occurrences.parquet", index=False)
    unit_qc.to_csv(top_dir / "topk_unit_qc.csv", index=False)

    print(
        f"[DEGREE MATCH PREFLIGHT] {dataset}: test exact no-replacement strata, "
        f"requested bins={args.degree_bins}",
        flush=True,
    )
    ref, degree_match_meta, degree_feasibility = degree_matching_feasibility(
        ref, topk, args.degree_bins, ref_meta["degree_by_gene"]
    )
    # Reconstruct the selected gene->bin map directly from reference rows.
    selected_degree_bins = {}
    for g in ref_meta["degree_by_gene"]:
        a_hit = ref.loc[ref["gene_a"].eq(g), "gene_a_degree_bin"]
        b_hit = ref.loc[ref["gene_b"].eq(g), "gene_b_degree_bin"]
        hit = a_hit if len(a_hit) else b_hit
        selected_degree_bins[str(g)] = int(hit.iloc[0]) if len(hit) else 0
    ref_meta["degree_bin_by_gene"] = selected_degree_bins
    ref_meta["requested_degree_bins"] = int(args.degree_bins)
    ref_meta["actual_degree_bins"] = int(degree_match_meta["actual_degree_bins"])
    ref_meta["degree_matching_feasibility"] = degree_match_meta
    degree_feasibility.to_csv(top_dir / "degree_matching_feasibility.csv", index=False)
    if degree_match_meta["adaptive_feasibility_fallback_used"]:
        print(
            f"[DEGREE MATCH FALLBACK] {dataset}: requested {args.degree_bins} bins -> "
            f"selected quantile bins={degree_match_meta['selected_quantile_bins']} "
            f"(actual={degree_match_meta['actual_degree_bins']}) solely for exact-null feasibility",
            flush=True,
        )
    else:
        print(
            f"[DEGREE MATCH PREFLIGHT PASS] {dataset}: actual bins="
            f"{degree_match_meta['actual_degree_bins']}",
            flush=True,
        )
    write_reference_outputs(
        out, dataset, contract, ref, ref_meta,
        args.biogrid.resolve(), args.reactome_gmt.resolve()
    )

    print(f"[KNOWN] {dataset}: join frozen Reference Policy v0.2", flush=True)
    prof = join_reference(topk, ref)
    unit_summary = known_unit_summary(prof)
    known_dir = out / "03_known_recovery"
    known_dir.mkdir(parents=True, exist_ok=True)
    unit_summary.to_csv(known_dir / "known_recovery_by_unit.csv", index=False)

    print(f"[CONTEXT] {dataset}: attach strict focal N1-CF context", flush=True)
    method_context = pd.read_parquet(method_context_path)
    prof, n1 = attach_n1_context(prof, method_context)
    robust_dir = out / "05_robust_novel"
    robust_dir.mkdir(parents=True, exist_ok=True)
    prof.to_parquet(robust_dir / "edge_evidence_profile.parquet", index=False)
    n1.to_parquet(robust_dir / "primary_n1_context.parquet", index=False)

    print(f"[NULL] {dataset}: {args.n_random} exact degree-bin matched model-level replicates", flush=True)
    deg = degree_control(prof, ref, args.n_random, args.base_seed)
    degree_dir = out / "04_degree_control"
    degree_dir.mkdir(parents=True, exist_ok=True)
    deg.to_csv(degree_dir / "model_level_degree_matched_control.csv", index=False)

    # Recompute unit summary after context attachment (numeric known metrics unchanged).
    unit_summary = known_unit_summary(prof)
    profile = aggregate_profile(prof, unit_summary, deg, availability, args.requested_k)
    common_k, common = common_k_sensitivity(prof, args.requested_k)
    profile.to_csv(out / "model_evidence_profile.csv", index=False)
    if not common.empty:
        common.to_csv(out / "common_k_sensitivity_profile.csv", index=False)

    profile_counts = (
        n1.groupby(["method", "n1_context_profile"]).size().reset_index(name="occurrence_count")
        if len(n1) else pd.DataFrame(columns=["method", "n1_context_profile", "occurrence_count"])
    )
    profile_counts.to_csv(robust_dir / "n1_context_profile_counts.csv", index=False)

    # Reference threshold sensitivity: no post-hoc threshold selection.
    sens_rows = []
    for (method, subtype), g in prof.groupby(["method", "subtype"], sort=True):
        n = len(g)
        physical = bool_series(g["primary_physical_support"])
        for cutoff, col in [(25, "reactome_shared_le25"), (50, "reactome_shared_le50"), (100, "reactome_shared_le100")]:
            any_support = physical | bool_series(g[col])
            sens_rows.append({
                "method": method, "subtype": int(subtype), "reactome_cutoff": cutoff,
                "effective_k": n, "any_specific_fraction": float(any_support.mean()),
            })
    pd.DataFrame(sens_rows).to_csv(out / "reference_threshold_sensitivity.csv", index=False)

    summary = build_summary(dataset, contract, profile, unit_qc, common_k, args.n_random, ref_meta)
    (out / "summary.md").write_text(summary, encoding="utf-8")

    manifest = {
        "step": "180_MULTICANCER_EVIDENCE_AWARE_BENCHMARK_V1_0_3",
        "status": "EVIDENCE_AWARE_BENCHMARK_PASS",
        "created_utc": now_utc(),
        "dataset": dataset,
        "protocol": {
            "reference_policy": "BRCA_reference_policy_v0_2_port",
            "requested_k": 30,
            "capacity_aware": True,
            "edge_padding_allowed": False,
            "pair_semantics": "unordered_skeleton",
            "tree_grn_ranking": "base_edge_score desc, target-local candidate rank tie-break, reciprocal collapse",
            "grnformer_ranking": "model-native skeleton_rank asc; fallback skeleton_score desc; if Step140 retained only frozen harmonized base_edge_score=max GRNFormer probability over directions, use base_edge_score desc; lexical skeleton tie-break",
            "other_method_ranking": "model-native candidate_rank asc, reciprocal collapse",
            "primary_n1": "primary_reference_unmatched AND native_status == HIGH_NATIVE_RELIABILITY",
            "n1_cf": "Primary N1 AND eligible_independent_cross_family_supported from Step150 focal context",
            "degree_control": {
                "requested_bins": 5,
                "actual_bins": ref_meta["actual_degree_bins"],
                "n_random": args.n_random,
                "base_seed": args.base_seed,
                "subtype_seed_rule": "base_seed + subtype*10007",
                "matching": "exact unordered endpoint degree-bin-pair stratum counts",
                "model_statistic": "mean subtype support fraction",
                "observed_topk_excluded": True,
                "adaptive_bin_feasibility_policy": degree_match_meta,
            },
            "common_k_sensitivity": common_k,
            "overall_scalar_score": False,
        },
        "resource_firewall": {
            "reference_is_gold_standard": False,
            "reference_unmatched_is_negative": False,
            "reference_used_for_candidate_selection": False,
            "reference_used_for_native_audit": False,
            "reference_used_for_graph_context": False,
            "step160_external_validation_read": False,
            "step170_final_integration_read": False,
            "reactome_resource_overlap_with_mechanism_external_validation": True,
            "overlap_boundary": "Benchmark does not evaluate A-F tiers; shared Reactome resource must not be interpreted as independent evidence for A-F performance.",
        },
        "conditional_information_methods": {
            "grnformer": INFORMATION_CONDITION["grnformer"],
            "giraffe": INFORMATION_CONDITION["giraffe"],
        },
        "inputs": {
            "step126f_manifest": str(contract["step126f_manifest"]),
            "step126f_manifest_sha256": sha256(contract["step126f_manifest"]),
            "unified_registry": str(registry_path),
            "unified_registry_sha256": sha256(registry_path),
            "method_availability": str(availability_path),
            "method_availability_sha256": sha256(availability_path),
            "method_edge_context": str(method_context_path),
            "method_edge_context_sha256": sha256(method_context_path),
            "biogrid": str(args.biogrid.resolve()),
            "biogrid_sha256": sha256(args.biogrid.resolve()),
            "reactome": str(args.reactome_gmt.resolve()),
            "reactome_sha256": sha256(args.reactome_gmt.resolve()),
        },
        "counts": {
            "gene_count": contract["gene_count"],
            "pair_universe": len(ref),
            "available_method_count": int(bool_series(availability.get("method_available", pd.Series(dtype=object))).sum()),
            "topk_occurrences": int(len(prof)),
            "primary_n1_occurrences": int(prof["primary_n1"].sum()),
            "n1_cf_occurrences": int(prof["n1_cf"].sum()),
            "capacity_limited_unit_count": int(bool_series(unit_qc.get("capacity_limited", pd.Series(dtype=object))).sum()),
        },
        "outputs": {
            "reference_map": str(out / "01_reference_map/reference_evidence_map_v0_2.parquet"),
            "topk_occurrences": str(top_dir / "topk_occurrences.parquet"),
            "degree_matching_feasibility": str(top_dir / "degree_matching_feasibility.csv"),
            "edge_evidence_profile": str(robust_dir / "edge_evidence_profile.parquet"),
            "primary_n1_context": str(robust_dir / "primary_n1_context.parquet"),
            "degree_control": str(degree_dir / "model_level_degree_matched_control.csv"),
            "model_evidence_profile": str(out / "model_evidence_profile.csv"),
            "summary": str(out / "summary.md"),
        },
    }
    write_json(manifest, manifest_path)
    print("=" * 96, flush=True)
    print(f"[PASS] {dataset} Step180 Evidence-Aware Benchmark", flush=True)
    print(f"[OUT] {out}", flush=True)
    print(f"[TOPK OCCURRENCES] {len(prof)}", flush=True)
    print(f"[PRIMARY N1] {int(prof['primary_n1'].sum())}", flush=True)
    print(f"[N1-CF] {int(prof['n1_cf'].sum())}", flush=True)
    print(f"[COMMON-K] {common_k}", flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
