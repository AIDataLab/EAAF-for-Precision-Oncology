#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Annotate graph-context edges with external biological evidence.

Formal outputs:
    <run_dir>/04_biological_validation/
        summary.md
        biological_evidence.parquet

Cache outputs:
    <run_dir>/cache/04_biological_validation/
        biological_validation.json
        source_inventory.json
        group_enrichment.parquet
        string_relevant_physical_edges.parquet
        reactome_relevant_membership.parquet

Evidence semantics:
- STRING physical links provide direct database physical-association evidence.
- Reactome shared pathways provide functional co-membership evidence.
- Absence from either resource is not evidence that an edge is false.
- No calibrated biological score or final mechanism conclusion is produced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


REQUIRED_CONTEXT_COLUMNS = {
    "run_id",
    "dataset",
    "subtype",
    "skeleton_gene_a",
    "skeleton_gene_b",
    "skeleton_edge_key",
    "context_status",
    "supporting_methods",
    "positive_native_methods",
    "positive_native_families",
    "context_warning_codes",
}

BIOLOGICAL_STATUSES = [
    "MULTI_SOURCE_EXTERNAL_SUPPORT",
    "STRING_PHYSICAL_SUPPORT_ONLY",
    "REACTOME_COPATHWAY_SUPPORT_ONLY",
    "NO_EXTERNAL_DATABASE_MATCH",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "modified_at": datetime.fromtimestamp(
            stat.st_mtime
        ).isoformat(timespec="seconds"),
        "sha256": sha256_file(path),
    }


def write_json(payload: Any, path: Path) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def normalize_pair(left: str, right: str) -> tuple[str, str, str]:
    gene_a, gene_b = sorted([str(left), str(right)])
    return gene_a, gene_b, gene_a + "__PAIR__" + gene_b


def read_string_info(
    path: Path,
) -> pd.DataFrame:
    table = pd.read_csv(
        path,
        sep="\t",
        compression="infer",
        dtype=str,
        low_memory=False,
    )
    columns = {
        str(column).lstrip("#"): str(column)
        for column in table.columns
    }

    protein_column = None
    name_column = None
    for normalized, original in columns.items():
        if normalized in {
            "string_protein_id",
            "protein_external_id",
            "protein_id",
        }:
            protein_column = original
        if normalized in {
            "preferred_name",
            "preferredname",
            "gene_name",
        }:
            name_column = original

    if protein_column is None or name_column is None:
        raise ValueError(
            "STRING info file must contain string_protein_id "
            "and preferred_name columns."
        )

    result = table[
        [protein_column, name_column]
    ].rename(
        columns={
            protein_column: "string_protein_id",
            name_column: "gene_symbol",
        }
    )
    result["string_protein_id"] = (
        result["string_protein_id"].astype(str)
    )
    result["gene_symbol"] = (
        result["gene_symbol"].astype(str).str.strip()
    )
    result = result[
        result["gene_symbol"].ne("")
    ].drop_duplicates(
        ["string_protein_id", "gene_symbol"]
    )
    return result


def find_string_link_columns(
    columns: list[str],
) -> tuple[str, str, str]:
    normalized = {
        str(column).lstrip("#"): str(column)
        for column in columns
    }
    protein1 = normalized.get("protein1")
    protein2 = normalized.get("protein2")
    score = (
        normalized.get("combined_score")
        or normalized.get("physical_combined_score")
        or normalized.get("score")
    )
    if protein1 is None or protein2 is None or score is None:
        raise ValueError(
            "STRING physical-links file must contain "
            "protein1, protein2 and combined_score/score."
        )
    return protein1, protein2, score


def load_relevant_string_edges(
    *,
    links_path: Path,
    info_path: Path,
    relevant_genes: set[str],
    chunksize: int,
) -> tuple[
    pd.DataFrame,
    set[str],
    dict[str, list[str]],
]:
    info = read_string_info(info_path)
    relevant_info = info[
        info["gene_symbol"].isin(relevant_genes)
    ].copy()

    protein_to_gene = dict(
        zip(
            relevant_info["string_protein_id"],
            relevant_info["gene_symbol"],
        )
    )
    gene_to_proteins: dict[str, list[str]] = defaultdict(list)
    for protein, gene in protein_to_gene.items():
        gene_to_proteins[gene].append(protein)

    relevant_proteins = set(protein_to_gene)
    if not relevant_proteins:
        raise ValueError(
            "None of the context genes map through STRING info."
        )

    retained: list[pd.DataFrame] = []
    first = True
    for chunk in pd.read_csv(
        links_path,
        sep=r"\s+",
        compression="infer",
        chunksize=chunksize,
        dtype=str,
        low_memory=False,
    ):
        if first:
            protein1_col, protein2_col, score_col = (
                find_string_link_columns(
                    list(map(str, chunk.columns))
                )
            )
            first = False

        mask = (
            chunk[protein1_col].isin(relevant_proteins)
            & chunk[protein2_col].isin(relevant_proteins)
        )
        if not mask.any():
            continue

        selected = chunk.loc[
            mask,
            [protein1_col, protein2_col, score_col],
        ].copy()
        selected["gene_a_raw"] = selected[
            protein1_col
        ].map(protein_to_gene)
        selected["gene_b_raw"] = selected[
            protein2_col
        ].map(protein_to_gene)
        selected["string_score"] = pd.to_numeric(
            selected[score_col],
            errors="coerce",
        )
        selected = selected.dropna(
            subset=["gene_a_raw", "gene_b_raw", "string_score"]
        )
        selected = selected[
            selected["gene_a_raw"].ne(
                selected["gene_b_raw"]
            )
        ]
        retained.append(
            selected[
                ["gene_a_raw", "gene_b_raw", "string_score"]
            ]
        )

    if retained:
        edges = pd.concat(
            retained,
            ignore_index=True,
        )
        normalized = edges.apply(
            lambda row: normalize_pair(
                row["gene_a_raw"],
                row["gene_b_raw"],
            ),
            axis=1,
            result_type="expand",
        )
        normalized.columns = [
            "gene_a",
            "gene_b",
            "skeleton_edge_key",
        ]
        edges = pd.concat(
            [edges, normalized],
            axis=1,
        )
        edges = (
            edges.groupby(
                ["gene_a", "gene_b", "skeleton_edge_key"],
                as_index=False,
            )
            .agg(
                string_physical_score_max=(
                    "string_score",
                    "max",
                ),
                string_physical_record_count=(
                    "string_score",
                    "size",
                ),
            )
        )
    else:
        edges = pd.DataFrame(
            columns=[
                "gene_a",
                "gene_b",
                "skeleton_edge_key",
                "string_physical_score_max",
                "string_physical_record_count",
            ]
        )

    mapped_genes = set(relevant_info["gene_symbol"])
    return edges, mapped_genes, dict(gene_to_proteins)


def read_reactome_gmt(
    path: Path,
    relevant_genes: set[str],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
]:
    gene_to_pathways: dict[str, set[str]] = defaultdict(set)
    pathway_to_genes: dict[str, set[str]] = defaultdict(set)

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                raise ValueError(
                    f"Invalid GMT line {line_number}: "
                    "expected pathway, description and genes."
                )
            pathway_name = fields[0].strip()
            genes = {
                value.strip()
                for value in fields[2:]
                if value.strip()
            }
            relevant = genes.intersection(relevant_genes)
            if not relevant:
                continue
            pathway_to_genes[pathway_name].update(relevant)
            for gene in relevant:
                gene_to_pathways[gene].add(pathway_name)

    return dict(gene_to_pathways), dict(pathway_to_genes)


def string_confidence(
    score: float | None,
) -> str:
    if score is None or pd.isna(score):
        return "NO_MATCH"
    if score >= 700:
        return "HIGH_CONFIDENCE"
    if score >= 400:
        return "MEDIUM_CONFIDENCE"
    return "LOW_CONFIDENCE"


def bh_adjust(
    p_values: pd.Series,
) -> pd.Series:
    values = pd.to_numeric(
        p_values,
        errors="coerce",
    ).to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        return pd.Series(result, index=p_values.index)

    valid_indices = np.where(valid)[0]
    order = valid_indices[
        np.argsort(values[valid_indices])
    ]
    m = len(order)
    adjusted = np.empty(m, dtype=float)
    running = 1.0

    for reverse_rank, index in enumerate(
        order[::-1],
        start=1,
    ):
        rank = m - reverse_rank + 1
        candidate = values[index] * m / rank
        running = min(running, candidate)
        adjusted[m - reverse_rank] = min(
            running,
            1.0,
        )

    for position, index in enumerate(order):
        result[index] = adjusted[position]

    return pd.Series(result, index=p_values.index)


def group_enrichment(
    table: pd.DataFrame,
    group_column: str,
    evidence_column: str,
) -> pd.DataFrame:
    rows = []
    total_positive = int(table[evidence_column].sum())
    total_negative = int(
        len(table) - total_positive
    )

    for group_value, group in table.groupby(
        group_column,
        dropna=False,
        sort=True,
    ):
        in_positive = int(group[evidence_column].sum())
        in_negative = int(len(group) - in_positive)
        out_positive = total_positive - in_positive
        out_negative = total_negative - in_negative

        odds_ratio, p_value = fisher_exact(
            [
                [in_positive, in_negative],
                [out_positive, out_negative],
            ],
            alternative="greater",
        )
        rows.append({
            "group_column": group_column,
            "group_value": str(group_value),
            "evidence_column": evidence_column,
            "group_edge_count": int(len(group)),
            "group_evidence_count": in_positive,
            "group_evidence_rate": (
                in_positive / len(group)
                if len(group)
                else np.nan
            ),
            "other_edge_count": int(
                out_positive + out_negative
            ),
            "other_evidence_count": out_positive,
            "other_evidence_rate": (
                out_positive
                / (out_positive + out_negative)
                if (out_positive + out_negative)
                else np.nan
            ),
            "odds_ratio": float(odds_ratio),
            "fisher_p": float(p_value),
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        result["fisher_fdr_bh"] = bh_adjust(
            result["fisher_p"]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--context_parquet",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--string_physical_links",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--string_protein_info",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--reactome_gmt",
        type=Path,
        required=True,
        help=(
            "Reactome pathway GMT whose member identifiers are "
            "gene symbols."
        ),
    )
    parser.add_argument(
        "--string_chunksize",
        type=int,
        default=2_000_000,
    )
    parser.add_argument(
        "--max_shared_pathways",
        type=int,
        default=25,
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    context_path = (
        args.context_parquet.resolve()
        if args.context_parquet is not None
        else (
            run_dir
            / "03_graph_context"
            / "context_audited_edges.parquet"
        )
    )
    links_path = args.string_physical_links.resolve()
    info_path = args.string_protein_info.resolve()
    reactome_path = args.reactome_gmt.resolve()

    for path in [
        context_path,
        links_path,
        info_path,
        reactome_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    formal_dir = run_dir / "04_biological_validation"
    cache_dir = (
        run_dir
        / "cache"
        / "04_biological_validation"
    )
    formal_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    context = pd.read_parquet(context_path)
    missing = sorted(
        REQUIRED_CONTEXT_COLUMNS.difference(
            context.columns
        )
    )
    if missing:
        raise ValueError(
            "Context table missing fields: "
            + ", ".join(missing)
        )

    genes = (
        set(context["skeleton_gene_a"].astype(str))
        | set(context["skeleton_gene_b"].astype(str))
    )

    string_edges, string_mapped_genes, gene_to_proteins = (
        load_relevant_string_edges(
            links_path=links_path,
            info_path=info_path,
            relevant_genes=genes,
            chunksize=args.string_chunksize,
        )
    )
    string_edges.to_parquet(
        cache_dir
        / "string_relevant_physical_edges.parquet",
        index=False,
    )

    gene_to_pathways, pathway_to_genes = (
        read_reactome_gmt(
            reactome_path,
            genes,
        )
    )

    membership_rows = []
    for pathway, members in sorted(
        pathway_to_genes.items()
    ):
        for gene in sorted(members):
            membership_rows.append({
                "pathway_name": pathway,
                "gene_symbol": gene,
            })
    pd.DataFrame(
        membership_rows,
        columns=["pathway_name", "gene_symbol"],
    ).to_parquet(
        cache_dir
        / "reactome_relevant_membership.parquet",
        index=False,
    )

    string_lookup = (
        string_edges.set_index(
            "skeleton_edge_key"
        ).to_dict("index")
        if not string_edges.empty
        else {}
    )

    biological_rows = []
    for row in context.itertuples(index=False):
        gene_a = str(row.skeleton_gene_a)
        gene_b = str(row.skeleton_gene_b)
        edge_key = str(row.skeleton_edge_key)

        string_record = string_lookup.get(edge_key)
        string_match = string_record is not None
        string_score = (
            float(
                string_record[
                    "string_physical_score_max"
                ]
            )
            if string_match
            else np.nan
        )
        string_records = (
            int(
                string_record[
                    "string_physical_record_count"
                ]
            )
            if string_match
            else 0
        )

        pathways_a = gene_to_pathways.get(
            gene_a,
            set(),
        )
        pathways_b = gene_to_pathways.get(
            gene_b,
            set(),
        )
        shared_pathways = sorted(
            pathways_a & pathways_b
        )
        reactome_match = len(shared_pathways) > 0

        if string_match and reactome_match:
            biological_status = (
                "MULTI_SOURCE_EXTERNAL_SUPPORT"
            )
        elif string_match:
            biological_status = (
                "STRING_PHYSICAL_SUPPORT_ONLY"
            )
        elif reactome_match:
            biological_status = (
                "REACTOME_COPATHWAY_SUPPORT_ONLY"
            )
        else:
            biological_status = (
                "NO_EXTERNAL_DATABASE_MATCH"
            )

        warnings = []
        if gene_a not in string_mapped_genes:
            warnings.append("GENE_A_NOT_MAPPED_TO_STRING")
        if gene_b not in string_mapped_genes:
            warnings.append("GENE_B_NOT_MAPPED_TO_STRING")
        if gene_a not in gene_to_pathways:
            warnings.append("GENE_A_NOT_IN_REACTOME_GMT")
        if gene_b not in gene_to_pathways:
            warnings.append("GENE_B_NOT_IN_REACTOME_GMT")
        if biological_status == "NO_EXTERNAL_DATABASE_MATCH":
            warnings.append(
                "NO_EXTERNAL_MATCH_NOT_NEGATIVE_EVIDENCE"
            )

        record = row._asdict()
        record.update({
            "string_gene_a_mapped":
                gene_a in string_mapped_genes,
            "string_gene_b_mapped":
                gene_b in string_mapped_genes,
            "string_gene_a_protein_ids":
                sorted(gene_to_proteins.get(gene_a, [])),
            "string_gene_b_protein_ids":
                sorted(gene_to_proteins.get(gene_b, [])),
            "string_physical_match": bool(string_match),
            "string_physical_score_max": string_score,
            "string_physical_record_count":
                int(string_records),
            "string_confidence":
                string_confidence(string_score),
            "reactome_gene_a_present":
                gene_a in gene_to_pathways,
            "reactome_gene_b_present":
                gene_b in gene_to_pathways,
            "reactome_shared_pathway_match":
                bool(reactome_match),
            "reactome_shared_pathway_count":
                int(len(shared_pathways)),
            "reactome_shared_pathways":
                shared_pathways[
                    : args.max_shared_pathways
                ],
            "reactome_shared_pathways_truncated":
                len(shared_pathways)
                > args.max_shared_pathways,
            "any_external_support":
                bool(string_match or reactome_match),
            "multi_source_external_support":
                bool(string_match and reactome_match),
            "biological_status": biological_status,
            "biological_warning_codes":
                sorted(set(warnings)),
            "biological_score": np.nan,
            "biological_score_calibrated": False,
            "final_reliability_conclusion": False,
        })
        biological_rows.append(record)

    biological = pd.DataFrame(
        biological_rows
    ).sort_values(
        [
            "subtype",
            "multi_source_external_support",
            "string_physical_match",
            "reactome_shared_pathway_count",
            "positive_native_family_count",
            "positive_native_method_count",
            "skeleton_gene_a",
            "skeleton_gene_b",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            False,
            False,
            True,
            True,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    formal_parquet = (
        formal_dir / "biological_evidence.parquet"
    )
    formal_summary = formal_dir / "summary.md"
    biological.to_parquet(
        formal_parquet,
        index=False,
    )

    enrichment_tables = []
    for group_column in [
        "context_status",
        "subtype",
        "direction_status",
        "local_topology_status",
    ]:
        for evidence_column in [
            "string_physical_match",
            "reactome_shared_pathway_match",
            "any_external_support",
            "multi_source_external_support",
        ]:
            enrichment_tables.append(
                group_enrichment(
                    biological,
                    group_column,
                    evidence_column,
                )
            )
    enrichment = pd.concat(
        enrichment_tables,
        ignore_index=True,
    )
    enrichment.to_parquet(
        cache_dir / "group_enrichment.parquet",
        index=False,
    )

    source_inventory = {
        "context_parquet": source_record(context_path),
        "string_physical_links": source_record(
            links_path
        ),
        "string_protein_info": source_record(
            info_path
        ),
        "reactome_gmt": source_record(
            reactome_path
        ),
    }
    write_json(
        source_inventory,
        cache_dir / "source_inventory.json",
    )

    status_counts = (
        biological["biological_status"]
        .value_counts()
        .rename_axis("biological_status")
        .reset_index(name="edge_count")
    )
    status_by_context = (
        biological.groupby(
            ["context_status", "biological_status"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    mapping_summary = pd.DataFrame([
        {
            "resource": "STRING",
            "context_gene_count": len(genes),
            "mapped_gene_count": len(
                string_mapped_genes
            ),
            "unmapped_gene_count": len(
                genes.difference(string_mapped_genes)
            ),
        },
        {
            "resource": "Reactome GMT",
            "context_gene_count": len(genes),
            "mapped_gene_count": len(
                set(gene_to_pathways)
            ),
            "unmapped_gene_count": len(
                genes.difference(gene_to_pathways)
            ),
        },
    ])

    top_external = biological[
        biological["any_external_support"]
    ].head(40)[
        [
            "subtype",
            "skeleton_gene_a",
            "skeleton_gene_b",
            "context_status",
            "positive_native_families",
            "string_physical_score_max",
            "string_confidence",
            "reactome_shared_pathway_count",
            "biological_status",
        ]
    ]

    significant_enrichment = enrichment[
        enrichment["fisher_fdr_bh"].le(0.05)
    ].sort_values(
        [
            "fisher_fdr_bh",
            "odds_ratio",
        ],
        ascending=[True, False],
        kind="mergesort",
    ).head(30)

    lines = [
        "# External Biological Validation",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Source context table: `{context_path}`",
        f"- Context skeleton edges: `{len(biological)}`",
        f"- Context genes: `{len(genes)}`",
        "- STRING evidence type: `physical association`",
        "- Reactome evidence type: `shared pathway membership`",
        "- Biological score calibrated: `False`",
        "- Final reliability conclusion produced: `False`",
        "",
        "## Resource mapping",
        "",
        mapping_summary.to_markdown(index=False),
        "",
        "## Biological evidence status",
        "",
        status_counts.to_markdown(index=False),
        "",
        "## Evidence status by graph context",
        "",
        status_by_context.to_markdown(index=False),
        "",
        "## Top externally supported edges",
        "",
        (
            top_external.to_markdown(index=False)
            if not top_external.empty
            else "No external matches were found."
        ),
        "",
        "## Descriptive enrichment signals",
        "",
        (
            significant_enrichment.to_markdown(index=False)
            if not significant_enrichment.empty
            else (
                "No group enrichment passed Fisher-test "
                "Benjamini-Hochberg FDR <= 0.05."
            )
        ),
        "",
        "## Evidence semantics",
        "",
        (
            "A STRING physical match supports a documented physical "
            "association between the mapped proteins. Reactome shared "
            "pathway membership supports functional co-participation, "
            "not direct interaction or causal regulation."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "Database absence is not negative evidence: interactions "
            "may be uncurated, context-specific or unmapped. External "
            "support does not overwrite native or graph-context status."
        ),
        "",
        "## Not included",
        "",
        (
            "No calibrated biological score, synthetic truth, "
            "false-edge injection, causal direction claim or final "
            "subtype mechanism conclusion is included."
        ),
        "",
    ]
    formal_summary.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    validation = {
        "status": "PASSED",
        "run_id": run_dir.name,
        "source_context": str(context_path),
        "source_context_sha256": sha256_file(
            context_path
        ),
        "context_edges": int(len(biological)),
        "context_genes": int(len(genes)),
        "string_mapped_genes": int(
            len(string_mapped_genes)
        ),
        "reactome_mapped_genes": int(
            len(gene_to_pathways)
        ),
        "biological_status_distribution": {
            str(key): int(value)
            for key, value in biological[
                "biological_status"
            ].value_counts().items()
        },
        "formal_outputs": {
            "summary": str(formal_summary),
            "biological_evidence": str(
                formal_parquet
            ),
        },
        "cache_outputs": {
            "source_inventory": str(
                cache_dir / "source_inventory.json"
            ),
            "group_enrichment": str(
                cache_dir / "group_enrichment.parquet"
            ),
            "string_relevant_physical_edges": str(
                cache_dir
                / "string_relevant_physical_edges.parquet"
            ),
            "reactome_relevant_membership": str(
                cache_dir
                / "reactome_relevant_membership.parquet"
            ),
        },
        "biological_score_calibrated": False,
        "final_reliability_conclusion": False,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }
    write_json(
        validation,
        cache_dir / "biological_validation.json",
    )

    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    else:
        manifest = {
            "run_id": run_dir.name,
            "stages": {},
        }
    manifest.setdefault("stages", {})[
        "04_biological_validation"
    ] = {
        "status": "COMPLETED",
        "summary": str(formal_summary),
        "biological_evidence": str(
            formal_parquet
        ),
        "edge_count": int(len(biological)),
        "completed_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }
    manifest["updated_at"] = datetime.now().isoformat(
        timespec="seconds"
    )
    write_json(manifest, manifest_path)

    print("=" * 80)
    print("[OK] Biological validation completed.")
    print(f"[OUTPUT] {formal_summary}")
    print(f"[OUTPUT] {formal_parquet}")
    print(
        "[CACHE] "
        + str(
            cache_dir / "biological_validation.json"
        )
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
