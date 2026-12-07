#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Refine external biological evidence specificity without rerunning STRING.

The script reads the completed biological evidence table, re-parses Reactome
with full pathway sizes, and overwrites the same formal stage outputs.

Raw evidence is preserved:
- raw STRING physical match;
- raw Reactome shared-pathway match;
- raw biological status.

Qualified evidence adds:
- STRING score threshold;
- Reactome pathway-size eligibility;
- pathway specificity weights;
- pair-level pathway Jaccard;
- refined biological status.

No native, graph-context or final reliability field is overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


REFINED_STATUSES = [
    "MULTI_SOURCE_EXTERNAL_SUPPORT",
    "STRING_PHYSICAL_SUPPORT_ONLY",
    "REACTOME_COPATHWAY_SUPPORT_ONLY",
    "BROAD_OR_LOW_CONFIDENCE_EXTERNAL_MATCH",
    "NO_EXTERNAL_DATABASE_MATCH",
]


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


def bh_adjust(p_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(
        p_values,
        errors="coerce",
    ).to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        return pd.Series(result, index=p_values.index)

    indices = np.where(valid)[0]
    ordered = indices[np.argsort(values[indices])]
    m = len(ordered)
    running = 1.0

    for reverse_position in range(m - 1, -1, -1):
        index = ordered[reverse_position]
        rank = reverse_position + 1
        candidate = values[index] * m / rank
        running = min(running, candidate)
        result[index] = min(running, 1.0)

    return pd.Series(result, index=p_values.index)


def parse_reactome(
    path: Path,
    relevant_genes: set[str],
    min_size: int,
    max_size: int,
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, int],
    dict[str, float],
    int,
]:
    gene_to_all: dict[str, set[str]] = defaultdict(set)
    gene_to_eligible: dict[str, set[str]] = defaultdict(set)
    pathway_sizes: dict[str, int] = {}
    all_resource_genes: set[str] = set()

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(
                    f"Invalid GMT line {line_number}."
                )
            pathway = fields[0].strip()
            full_members = {
                str(value).strip()
                for value in fields[2:]
                if str(value).strip()
            }
            if not pathway or not full_members:
                continue

            size = len(full_members)
            pathway_sizes[pathway] = size
            all_resource_genes.update(full_members)

            relevant = full_members.intersection(
                relevant_genes
            )
            if not relevant:
                continue

            for gene in relevant:
                gene_to_all[gene].add(pathway)
                if min_size <= size <= max_size:
                    gene_to_eligible[gene].add(pathway)

    resource_gene_count = len(all_resource_genes)
    pathway_specificity = {
        pathway: math.log2(
            (resource_gene_count + 1)
            / (size + 1)
        )
        for pathway, size in pathway_sizes.items()
    }

    return (
        dict(gene_to_all),
        dict(gene_to_eligible),
        pathway_sizes,
        pathway_specificity,
        resource_gene_count,
    )


def enrichment(
    table: pd.DataFrame,
    group_column: str,
    evidence_column: str,
) -> pd.DataFrame:
    rows = []
    total_positive = int(
        table[evidence_column].astype(bool).sum()
    )
    total_negative = int(
        len(table) - total_positive
    )

    for group_value, group in table.groupby(
        group_column,
        dropna=False,
        sort=True,
    ):
        in_positive = int(
            group[evidence_column].astype(bool).sum()
        )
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
        "--reactome_gmt",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--biological_parquet",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--string_min_score",
        type=float,
        default=400.0,
    )
    parser.add_argument(
        "--reactome_min_pathway_size",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--reactome_max_pathway_size",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--max_shared_pathways",
        type=int,
        default=25,
    )
    args = parser.parse_args()

    if (
        args.reactome_min_pathway_size < 2
        or args.reactome_max_pathway_size
        < args.reactome_min_pathway_size
    ):
        raise ValueError(
            "Invalid Reactome pathway-size range."
        )

    run_dir = args.run_dir.resolve()
    formal_dir = (
        run_dir / "04_biological_validation"
    )
    cache_dir = (
        run_dir / "cache" / "04_biological_validation"
    )
    biological_path = (
        args.biological_parquet.resolve()
        if args.biological_parquet is not None
        else formal_dir / "biological_evidence.parquet"
    )
    reactome_path = args.reactome_gmt.resolve()

    for path in [biological_path, reactome_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    biological = pd.read_parquet(
        biological_path
    )
    required = {
        "subtype",
        "skeleton_gene_a",
        "skeleton_gene_b",
        "context_status",
        "direction_status",
        "local_topology_status",
        "string_physical_match",
        "string_physical_score_max",
        "reactome_shared_pathway_match",
        "reactome_shared_pathway_count",
        "biological_status",
    }
    missing = sorted(
        required.difference(biological.columns)
    )
    if missing:
        raise ValueError(
            "Biological table missing fields: "
            + ", ".join(missing)
        )

    genes = (
        set(
            biological[
                "skeleton_gene_a"
            ].astype(str)
        )
        | set(
            biological[
                "skeleton_gene_b"
            ].astype(str)
        )
    )

    (
        gene_to_all,
        gene_to_eligible,
        pathway_sizes,
        pathway_specificity,
        resource_gene_count,
    ) = parse_reactome(
        reactome_path,
        genes,
        args.reactome_min_pathway_size,
        args.reactome_max_pathway_size,
    )

    refined_rows = []
    for row in biological.itertuples(
        index=False
    ):
        record = row._asdict()
        gene_a = str(row.skeleton_gene_a)
        gene_b = str(row.skeleton_gene_b)

        all_a = gene_to_all.get(
            gene_a,
            set(),
        )
        all_b = gene_to_all.get(
            gene_b,
            set(),
        )
        eligible_a = gene_to_eligible.get(
            gene_a,
            set(),
        )
        eligible_b = gene_to_eligible.get(
            gene_b,
            set(),
        )

        shared_all = sorted(all_a & all_b)
        shared_eligible = sorted(
            eligible_a & eligible_b
        )
        union_eligible = eligible_a | eligible_b

        specificity_values = [
            pathway_specificity[pathway]
            for pathway in shared_eligible
        ]
        pathway_size_values = [
            pathway_sizes[pathway]
            for pathway in shared_eligible
        ]

        string_raw = bool(
            row.string_physical_match
        )
        string_score = (
            float(
                row.string_physical_score_max
            )
            if not pd.isna(
                row.string_physical_score_max
            )
            else np.nan
        )
        string_qualified = bool(
            string_raw
            and np.isfinite(string_score)
            and string_score
            >= args.string_min_score
        )
        string_high = bool(
            string_raw
            and np.isfinite(string_score)
            and string_score >= 700
        )

        reactome_raw = len(shared_all) > 0
        reactome_qualified = (
            len(shared_eligible) > 0
        )

        if (
            string_qualified
            and reactome_qualified
        ):
            refined_status = (
                "MULTI_SOURCE_EXTERNAL_SUPPORT"
            )
        elif string_qualified:
            refined_status = (
                "STRING_PHYSICAL_SUPPORT_ONLY"
            )
        elif reactome_qualified:
            refined_status = (
                "REACTOME_COPATHWAY_SUPPORT_ONLY"
            )
        elif string_raw or reactome_raw:
            refined_status = (
                "BROAD_OR_LOW_CONFIDENCE_EXTERNAL_MATCH"
            )
        else:
            refined_status = (
                "NO_EXTERNAL_DATABASE_MATCH"
            )

        warnings = []
        if (
            reactome_raw
            and not reactome_qualified
        ):
            warnings.append(
                "REACTOME_MATCH_ONLY_IN_BROAD_OR_TINY_PATHWAYS"
            )
        if (
            string_raw
            and not string_qualified
        ):
            warnings.append(
                "STRING_MATCH_BELOW_QUALIFIED_THRESHOLD"
            )
        if refined_status == (
            "NO_EXTERNAL_DATABASE_MATCH"
        ):
            warnings.append(
                "NO_EXTERNAL_MATCH_NOT_NEGATIVE_EVIDENCE"
            )

        record["biological_status_raw"] = str(
            row.biological_status
        )
        record[
            "reactome_raw_shared_pathway_match"
        ] = bool(reactome_raw)
        record[
            "reactome_raw_shared_pathway_count"
        ] = int(len(shared_all))
        record[
            "reactome_specific_shared_pathway_match"
        ] = bool(reactome_qualified)
        record[
            "reactome_specific_shared_pathway_count"
        ] = int(len(shared_eligible))
        record[
            "reactome_specific_shared_pathways"
        ] = shared_eligible[
            : args.max_shared_pathways
        ]
        record[
            "reactome_specific_pathways_truncated"
        ] = (
            len(shared_eligible)
            > args.max_shared_pathways
        )
        record[
            "reactome_min_shared_pathway_size"
        ] = (
            int(min(pathway_size_values))
            if pathway_size_values
            else np.nan
        )
        record[
            "reactome_max_shared_pathway_specificity"
        ] = (
            float(max(specificity_values))
            if specificity_values
            else np.nan
        )
        record[
            "reactome_sum_shared_pathway_specificity"
        ] = float(sum(specificity_values))
        record[
            "reactome_pair_pathway_jaccard"
        ] = (
            len(shared_eligible)
            / len(union_eligible)
            if union_eligible
            else np.nan
        )
        record[
            "string_physical_qualified_match"
        ] = string_qualified
        record[
            "string_physical_high_confidence_match"
        ] = string_high
        record[
            "qualified_any_external_support"
        ] = bool(
            string_qualified
            or reactome_qualified
        )
        record[
            "qualified_multi_source_external_support"
        ] = bool(
            string_qualified
            and reactome_qualified
        )
        record["biological_status"] = (
            refined_status
        )
        record[
            "biological_specificity_warning_codes"
        ] = sorted(set(warnings))
        record[
            "biological_specificity_parameters_json"
        ] = json.dumps(
            {
                "string_min_score":
                    args.string_min_score,
                "reactome_min_pathway_size":
                    args.reactome_min_pathway_size,
                "reactome_max_pathway_size":
                    args.reactome_max_pathway_size,
                "reactome_resource_gene_count":
                    resource_gene_count,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        record["biological_score"] = np.nan
        record[
            "biological_score_calibrated"
        ] = False
        record[
            "final_reliability_conclusion"
        ] = False
        refined_rows.append(record)

    refined = pd.DataFrame(
        refined_rows
    ).sort_values(
        [
            "subtype",
            "qualified_multi_source_external_support",
            "string_physical_qualified_match",
            "reactome_max_shared_pathway_specificity",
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
        na_position="last",
    ).reset_index(drop=True)

    refined.to_parquet(
        biological_path,
        index=False,
    )

    status_counts = (
        refined["biological_status"]
        .value_counts()
        .rename_axis("biological_status")
        .reset_index(name="edge_count")
    )
    raw_status_counts = (
        refined["biological_status_raw"]
        .value_counts()
        .rename_axis(
            "biological_status_raw"
        )
        .reset_index(name="edge_count")
    )
    status_by_context = (
        refined.groupby(
            [
                "context_status",
                "biological_status",
            ]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    enrichment_tables = []
    for group_column in [
        "context_status",
        "subtype",
        "direction_status",
        "local_topology_status",
    ]:
        for evidence_column in [
            "string_physical_qualified_match",
            "reactome_specific_shared_pathway_match",
            "qualified_any_external_support",
            "qualified_multi_source_external_support",
        ]:
            enrichment_tables.append(
                enrichment(
                    refined,
                    group_column,
                    evidence_column,
                )
            )
    enrichment_table = pd.concat(
        enrichment_tables,
        ignore_index=True,
    )
    enrichment_path = (
        cache_dir
        / "biological_specificity_enrichment.parquet"
    )
    enrichment_table.to_parquet(
        enrichment_path,
        index=False,
    )

    pathway_rows = [
        {
            "pathway_name": pathway,
            "full_member_count": int(size),
            "eligible_by_size": bool(
                args.reactome_min_pathway_size
                <= size
                <= args.reactome_max_pathway_size
            ),
            "specificity_weight": float(
                pathway_specificity[pathway]
            ),
        }
        for pathway, size in sorted(
            pathway_sizes.items()
        )
    ]
    pathway_table_path = (
        cache_dir
        / "reactome_pathway_specificity.parquet"
    )
    pd.DataFrame(
        pathway_rows
    ).to_parquet(
        pathway_table_path,
        index=False,
    )

    significant = enrichment_table[
        enrichment_table[
            "fisher_fdr_bh"
        ].le(0.05)
    ].sort_values(
        ["fisher_fdr_bh", "odds_ratio"],
        ascending=[True, False],
        kind="mergesort",
    ).head(30)

    top_edges = refined[
        refined[
            "qualified_any_external_support"
        ]
    ].head(40)[
        [
            "subtype",
            "skeleton_gene_a",
            "skeleton_gene_b",
            "context_status",
            "positive_native_families",
            "string_physical_score_max",
            "string_physical_qualified_match",
            "reactome_specific_shared_pathway_count",
            "reactome_max_shared_pathway_specificity",
            "reactome_pair_pathway_jaccard",
            "biological_status",
        ]
    ]

    summary_path = (
        formal_dir / "summary.md"
    )
    lines = [
        "# External Biological Validation",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Context skeleton edges: `{len(refined)}`",
        f"- Context genes: `{len(genes)}`",
        (
            "- Qualified STRING threshold: "
            f"`score >= {args.string_min_score:g}`"
        ),
        (
            "- Qualified Reactome pathway-size range: "
            f"`{args.reactome_min_pathway_size}-"
            f"{args.reactome_max_pathway_size}`"
        ),
        (
            "- Reactome resource gene universe: "
            f"`{resource_gene_count}`"
        ),
        "- Biological score calibrated: `False`",
        "- Final reliability conclusion produced: `False`",
        "",
        "## Raw biological evidence status",
        "",
        raw_status_counts.to_markdown(
            index=False
        ),
        "",
        "## Specificity-qualified biological status",
        "",
        status_counts.to_markdown(
            index=False
        ),
        "",
        "## Qualified status by graph context",
        "",
        status_by_context.to_markdown(
            index=False
        ),
        "",
        "## Top specificity-qualified edges",
        "",
        (
            top_edges.to_markdown(index=False)
            if not top_edges.empty
            else "No qualified external support."
        ),
        "",
        "## Qualified descriptive enrichment",
        "",
        (
            significant.to_markdown(
                index=False
            )
            if not significant.empty
            else (
                "No qualified enrichment passed "
                "Benjamini-Hochberg FDR <= 0.05."
            )
        ),
        "",
        "## Why raw and qualified evidence differ",
        "",
        (
            "Raw Reactome co-membership can be frequent when genes "
            "participate in broad or highly overlapping pathways. "
            "Qualified Reactome evidence retains only pathways within "
            "the configured size range and reports inverse-size "
            "specificity and pair-level pathway Jaccard. Raw matches "
            "remain available for traceability."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "The qualification thresholds are explicit policy "
            "parameters, not calibrated biological truth. Database "
            "absence remains non-negative evidence, and qualified "
            "support does not overwrite native or graph-context status."
        ),
        "",
        "## Not included",
        "",
        (
            "No final score, causal direction, synthetic truth, "
            "false-edge injection or final subtype mechanism conclusion "
            "is included."
        ),
        "",
    ]
    summary_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    validation_path = (
        cache_dir
        / "biological_validation.json"
    )
    if validation_path.exists():
        validation = json.loads(
            validation_path.read_text(
                encoding="utf-8"
            )
        )
    else:
        validation = {
            "status": "PASSED",
            "run_id": run_dir.name,
        }

    validation.update({
        "status": "PASSED",
        "specificity_refinement_applied": True,
        "string_min_score": float(
            args.string_min_score
        ),
        "reactome_min_pathway_size": int(
            args.reactome_min_pathway_size
        ),
        "reactome_max_pathway_size": int(
            args.reactome_max_pathway_size
        ),
        "reactome_resource_gene_count": int(
            resource_gene_count
        ),
        "raw_biological_status_distribution": {
            str(key): int(value)
            for key, value in refined[
                "biological_status_raw"
            ].value_counts().items()
        },
        "qualified_biological_status_distribution": {
            str(key): int(value)
            for key, value in refined[
                "biological_status"
            ].value_counts().items()
        },
        "specificity_cache_outputs": {
            "biological_specificity_enrichment":
                str(enrichment_path),
            "reactome_pathway_specificity":
                str(pathway_table_path),
        },
        "biological_score_calibrated": False,
        "final_reliability_conclusion": False,
        "specificity_refined_at":
            datetime.now().isoformat(
                timespec="seconds"
            ),
    })
    write_json(
        validation,
        validation_path,
    )

    print("=" * 80)
    print(
        "[OK] Biological specificity refinement completed."
    )
    print(f"[OUTPUT] {summary_path}")
    print(f"[OUTPUT] {biological_path}")
    print(f"[VALIDATION] {validation_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
