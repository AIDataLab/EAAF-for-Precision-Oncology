"""
Common edge normalization utilities.
"""

from __future__ import annotations

import hashlib
from typing import Any


def clean_gene_name(value: Any) -> str:
    if value is None:
        raise ValueError("Gene name cannot be None.")

    gene = str(value).strip()

    if not gene:
        raise ValueError("Gene name cannot be empty.")

    return gene


def canonical_edge(
    gene_a: Any,
    gene_b: Any,
    directed: bool = False,
) -> tuple[str, str, str]:
    a = clean_gene_name(gene_a)
    b = clean_gene_name(gene_b)

    if a == b:
        raise ValueError(
            f"Self-loop is not allowed in the candidate audit table: {a}"
        )

    if directed:
        edge_key = f"{a}->{b}"
        return a, b, edge_key

    left, right = sorted((a, b))
    edge_key = f"{left}--{right}"

    return left, right, edge_key


def stable_record_id(
    run_id: str,
    dataset: str,
    subtype: int | str,
    method: str,
    edge_key: str,
) -> str:
    raw = "|".join(
        [
            str(run_id),
            str(dataset),
            str(subtype),
            str(method),
            str(edge_key),
        ]
    )

    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
