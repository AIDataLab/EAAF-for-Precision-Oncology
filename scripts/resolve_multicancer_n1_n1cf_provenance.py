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
from pandas.testing import assert_frame_equal


PROTOCOL = "MULTICANCER_N1_N1CF_PROVENANCE_RESOLUTION_V1_1"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

STEP380A_V10_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "380A_n1_n1cf_provenance_preflight_v1_0"
)

OUT0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "380A_n1_n1cf_provenance_resolution_v1_1"
)

DATASETS = ["GBM", "LGG", "OV"]

KEY_COLS = [
    "dataset",
    "method",
    "subtype",
    "edge_key",
]

CORE_COMPARE_COLS = [
    "dataset",
    "method",
    "method_family",
    "subtype",
    "source_gene",
    "target_gene",
    "edge_key",
    "native_status",
    "independent_evidence_eligibility",
    "primary_reference_unmatched",
    "native_high",
    "edge_profile_class",
    "primary_n1",
    "eligible_independent_cross_family_supported",
    "conditional_external_cross_family_supported",
    "same_family_positive_replication",
    "local_topology_status",
    "focal_context_profile",
    "eligible_independent_family_support_count",
    "n1_cf",
    "n1_context_profile",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def as_bool_series(s: pd.Series) -> pd.Series:
    """
    Strict-ish bool normalization for frozen tables.
    NA remains pandas NA.
    """
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")

    out = []
    for x in s:
        if pd.isna(x):
            out.append(pd.NA)
            continue

        if isinstance(x, (bool, np.bool_)):
            out.append(bool(x))
            continue

        if isinstance(x, (int, np.integer)):
            if int(x) in (0, 1):
                out.append(bool(int(x)))
                continue

        if isinstance(x, (float, np.floating)):
            if float(x) in (0.0, 1.0):
                out.append(bool(int(x)))
                continue

        t = str(x).strip().lower()

        if t in {
            "true",
            "t",
            "yes",
            "y",
            "1",
        }:
            out.append(True)
        elif t in {
            "false",
            "f",
            "no",
            "n",
            "0",
        }:
            out.append(False)
        else:
            raise RuntimeError(
                f"Cannot parse boolean value: {x!r}"
            )

    return pd.Series(
        out,
        index=s.index,
        dtype="boolean",
    )


def normalize_scalar(x: Any) -> Any:
    """
    Normalize values for robust provenance comparison while preserving semantics.
    """
    if pd.isna(x):
        return "<NA>"

    if isinstance(x, (bool, np.bool_)):
        return "true" if bool(x) else "false"

    if isinstance(x, (int, np.integer)):
        return str(int(x))

    if isinstance(x, (float, np.floating)):
        v = float(x)
        if np.isfinite(v):
            return format(v, ".17g")
        return str(v)

    if isinstance(x, (list, tuple, set)):
        return json.dumps(
            sorted(
                str(v)
                for v in x
            ),
            ensure_ascii=False,
        )

    if isinstance(x, dict):
        return json.dumps(
            x,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

    return str(x).strip()


def normalized_compare_frame(
    df: pd.DataFrame,
    cols: list[str],
) -> pd.DataFrame:
    out = pd.DataFrame(
        index=df.index
    )

    for c in cols:
        out[c] = df[c].map(
            normalize_scalar
        )

    return out


def require_columns(
    df: pd.DataFrame,
    cols: list[str],
    label: str,
) -> None:
    missing = [
        c for c in cols
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"{label}: missing required columns: {missing}"
        )


def find_pair_from_v10(
    candidates: pd.DataFrame,
    ds: str,
) -> tuple[Path, Path, pd.DataFrame]:
    q = candidates[
        candidates[
            "dataset_path_hint"
        ].astype(
            str
        ).eq(
            ds
        )
        & candidates[
            "schema_score"
        ].eq(
            19
        )
        & candidates[
            "artifact_class"
        ].astype(
            str
        ).eq(
            "EDGE_LEVEL_N1_N1CF_CANDIDATE"
        )
    ].copy()

    if len(q) != 2:
        raise RuntimeError(
            f"{ds}: expected exactly two v1.0 top N1/N1-CF candidates, observed={len(q)}"
        )

    edge = q[
        q[
            "path"
        ].astype(
            str
        ).str.endswith(
            "/edge_evidence_profile.parquet"
        )
    ]

    primary = q[
        q[
            "path"
        ].astype(
            str
        ).str.endswith(
            "/primary_n1_context.parquet"
        )
    ]

    if len(edge) != 1 or len(primary) != 1:
        raise RuntimeError(
            f"{ds}: v1.0 top pair does not contain exactly one broad edge profile "
            "and one Primary-N1 context table."
        )

    return (
        Path(
            edge.iloc[0][
                "path"
            ]
        ),
        Path(
            primary.iloc[0][
                "path"
            ]
        ),
        q,
    )


def compare_dataset(
    ds: str,
    edge_path: Path,
    primary_path: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
]:
    if not edge_path.is_file():
        raise FileNotFoundError(
            edge_path
        )
    if not primary_path.is_file():
        raise FileNotFoundError(
            primary_path
        )

    edge = pd.read_parquet(
        edge_path
    )
    primary = pd.read_parquet(
        primary_path
    )

    require_columns(
        edge,
        CORE_COMPARE_COLS,
        f"{ds}:edge_evidence_profile",
    )
    require_columns(
        primary,
        CORE_COMPARE_COLS,
        f"{ds}:primary_n1_context",
    )
    require_columns(
        edge,
        KEY_COLS,
        f"{ds}:edge_evidence_profile",
    )
    require_columns(
        primary,
        KEY_COLS,
        f"{ds}:primary_n1_context",
    )

    edge_primary_flag = as_bool_series(
        edge[
            "primary_n1"
        ]
    )
    primary_primary_flag = as_bool_series(
        primary[
            "primary_n1"
        ]
    )

    if primary_primary_flag.isna().any():
        raise RuntimeError(
            f"{ds}: primary_n1_context contains NA Primary-N1 flags"
        )

    primary_all_true = bool(
        primary_primary_flag.all()
    )

    if not primary_all_true:
        raise RuntimeError(
            f"{ds}: primary_n1_context contains non-Primary-N1 rows"
        )

    edge_filtered = edge.loc[
        edge_primary_flag.fillna(
            False
        ).astype(
            bool
        )
    ].copy()

    if edge_filtered[
        KEY_COLS
    ].duplicated().any():
        dup = edge_filtered.loc[
            edge_filtered[
                KEY_COLS
            ].duplicated(
                keep=False
            ),
            KEY_COLS,
        ].head(
            20
        )
        raise RuntimeError(
            f"{ds}: filtered edge_evidence_profile has duplicate occurrence keys:\n"
            + dup.to_string(
                index=False
            )
        )

    if primary[
        KEY_COLS
    ].duplicated().any():
        dup = primary.loc[
            primary[
                KEY_COLS
            ].duplicated(
                keep=False
            ),
            KEY_COLS,
        ].head(
            20
        )
        raise RuntimeError(
            f"{ds}: primary_n1_context has duplicate occurrence keys:\n"
            + dup.to_string(
                index=False
            )
        )

    edge_keyset = set(
        map(
            tuple,
            normalized_compare_frame(
                edge_filtered,
                KEY_COLS,
            ).to_numpy()
        )
    )
    primary_keyset = set(
        map(
            tuple,
            normalized_compare_frame(
                primary,
                KEY_COLS,
            ).to_numpy()
        )
    )

    key_equal = bool(
        edge_keyset
        == primary_keyset
    )

    edge_cmp = normalized_compare_frame(
        edge_filtered,
        CORE_COMPARE_COLS,
    )
    primary_cmp = normalized_compare_frame(
        primary,
        CORE_COMPARE_COLS,
    )

    edge_cmp = edge_cmp.sort_values(
        KEY_COLS,
        kind="mergesort",
    ).reset_index(
        drop=True
    )
    primary_cmp = primary_cmp.sort_values(
        KEY_COLS,
        kind="mergesort",
    ).reset_index(
        drop=True
    )

    row_count_equal = bool(
        len(
            edge_filtered
        )
        == len(
            primary
        )
    )

    core_fields_equal = False
    compare_error = ""

    if row_count_equal and key_equal:
        try:
            assert_frame_equal(
                edge_cmp,
                primary_cmp,
                check_dtype=False,
                check_exact=True,
            )
            core_fields_equal = True
        except AssertionError as exc:
            compare_error = str(
                exc
            )[:2000]

    primary_cf = as_bool_series(
        primary[
            "n1_cf"
        ]
    )
    primary_strict_cf = as_bool_series(
        primary[
            "eligible_independent_cross_family_supported"
        ]
    )

    both_non_na = (
        primary_cf.notna()
        & primary_strict_cf.notna()
    )

    cf_semantics_equal = bool(
        (
            primary_cf[
                both_non_na
            ].astype(
                bool
            )
            == primary_strict_cf[
                both_non_na
            ].astype(
                bool
            )
        ).all()
    )

    cf_na_alignment = bool(
        (
            primary_cf.isna()
            == primary_strict_cf.isna()
        ).all()
    )

    schema_equal = bool(
        list(
            edge.columns
        )
        == list(
            primary.columns
        )
    )

    all_pass = bool(
        schema_equal
        and primary_all_true
        and row_count_equal
        and key_equal
        and core_fields_equal
        and cf_semantics_equal
        and cf_na_alignment
    )

    qc = {
        "dataset":
            ds,
        "edge_evidence_profile_path":
            str(
                edge_path.resolve()
            ),
        "edge_evidence_profile_sha256":
            sha256(
                edge_path
            ),
        "edge_evidence_profile_rows":
            int(
                len(
                    edge
                )
            ),
        "edge_evidence_profile_primary_n1_rows":
            int(
                len(
                    edge_filtered
                )
            ),
        "primary_n1_context_path":
            str(
                primary_path.resolve()
            ),
        "primary_n1_context_sha256":
            sha256(
                primary_path
            ),
        "primary_n1_context_rows":
            int(
                len(
                    primary
                )
            ),
        "full_schema_column_order_equal":
            schema_equal,
        "primary_context_all_primary_n1_true":
            primary_all_true,
        "filtered_row_count_equals_primary_context":
            row_count_equal,
        "occurrence_key_set_equal":
            key_equal,
        "provenance_critical_fields_equal":
            core_fields_equal,
        "n1_cf_equals_strict_eligible_cross_family_support":
            cf_semantics_equal,
        "n1_cf_na_alignment_with_strict_support":
            cf_na_alignment,
        "compare_error":
            compare_error,
        "semantic_equivalence_pass":
            all_pass,
    }

    source = {
        "dataset":
            ds,
        "resolution_status": (
            "RESOLVED_SEMANTIC_PRIMARY_N1_SUBSET_EQUIVALENCE"
            if all_pass
            else "BLOCKED_SEMANTIC_EQUIVALENCE_FAILED"
        ),
        "canonical_posthoc_n1_n1cf_source":
            str(
                primary_path.resolve()
            )
            if all_pass
            else "",
        "canonical_source_sha256":
            sha256(
                primary_path
            )
            if all_pass
            else "",
        "broad_parent_edge_evidence_source":
            str(
                edge_path.resolve()
            ),
        "broad_parent_sha256":
            sha256(
                edge_path
            ),
        "canonical_row_count":
            int(
                len(
                    primary
                )
            )
            if all_pass
            else 0,
        "selection_reason": (
            "primary_n1_context is selected only after proving exact semantic "
            "equivalence to edge_evidence_profile filtered by primary_n1=True."
            if all_pass
            else "No source selected because semantic-equivalence QC failed."
        ),
    }

    return qc, source


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT0,
    )
    ap.add_argument(
        "--step380a-v10-dir",
        type=Path,
        default=STEP380A_V10_DIR0,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=OUT0,
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    v10 = args.step380a_v10_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cand_path = (
        v10
        / "03_edge_level_candidates.csv"
    )
    res_path = (
        v10
        / "04_dataset_resolution.csv"
    )
    v10_manifest_path = (
        v10
        / "run_manifest.json"
    )

    for p in [
        cand_path,
        res_path,
        v10_manifest_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(
                p
            )

    candidates = pd.read_csv(
        cand_path
    )
    old_resolution = pd.read_csv(
        res_path
    )
    old_manifest = json.loads(
        v10_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if old_manifest.get(
        "status"
    ) != "BLOCKED_PROVENANCE_AMBIGUOUS":
        raise RuntimeError(
            "Step380A v1.1 is intended to resolve the specific "
            "BLOCKED_PROVENANCE_AMBIGUOUS result from v1.0. "
            f"Observed v1.0 status={old_manifest.get('status')}"
        )

    expected_old = {
        "GBM":
            "AMBIGUOUS_NON_EQUIVALENT_TOP_SOURCES",
        "LGG":
            "AMBIGUOUS_NON_EQUIVALENT_TOP_SOURCES",
        "OV":
            "AMBIGUOUS_NON_EQUIVALENT_TOP_SOURCES",
    }

    for ds in DATASETS:
        q = old_resolution[
            old_resolution[
                "dataset"
            ].astype(
                str
            ).eq(
                ds
            )
        ]

        if len(
            q
        ) != 1:
            raise RuntimeError(
                f"{ds}: missing/duplicate old resolution row"
            )

        obs = str(
            q.iloc[
                0
            ][
                "resolution_status"
            ]
        )

        if obs != expected_old[
            ds
        ]:
            raise RuntimeError(
                f"{ds}: unexpected v1.0 resolution status={obs}"
            )

    input_qc = pd.DataFrame([
        {
            "item":
                "step380a_v1_0_candidates",
            "path":
                str(
                    cand_path
                ),
            "sha256":
                sha256(
                    cand_path
                ),
            "status":
                "PASS",
        },
        {
            "item":
                "step380a_v1_0_resolution",
            "path":
                str(
                    res_path
                ),
            "sha256":
                sha256(
                    res_path
                ),
            "status":
                "PASS",
        },
        {
            "item":
                "step380a_v1_0_manifest",
            "path":
                str(
                    v10_manifest_path
                ),
            "sha256":
                sha256(
                    v10_manifest_path
                ),
            "status":
                "PASS",
        },
    ])

    qc_rows = []
    source_rows = []
    schema_rows = []

    for ds in DATASETS:
        edge_path, primary_path, q = find_pair_from_v10(
            candidates,
            ds,
        )

        qc, source = compare_dataset(
            ds,
            edge_path,
            primary_path,
        )

        qc_rows.append(
            qc
        )
        source_rows.append(
            source
        )

        primary = pd.read_parquet(
            primary_path
        )

        schema_rows.append({
            "dataset":
                ds,
            "canonical_candidate_path":
                str(
                    primary_path.resolve()
                ),
            "column_count":
                int(
                    len(
                        primary.columns
                    )
                ),
            "columns":
                "|".join(
                    primary.columns
                ),
            "contains_primary_n1":
                "primary_n1"
                in primary.columns,
            "contains_n1_cf":
                "n1_cf"
                in primary.columns,
            "contains_strict_cross_family_support":
                "eligible_independent_cross_family_supported"
                in primary.columns,
            "contains_conditional_external_cross_family_support":
                "conditional_external_cross_family_supported"
                in primary.columns,
            "contains_n1_context_profile":
                "n1_context_profile"
                in primary.columns,
        })

        print(
            f"[{ds}] "
            f"edge_rows={qc['edge_evidence_profile_rows']} "
            f"filtered_primary={qc['edge_evidence_profile_primary_n1_rows']} "
            f"primary_context_rows={qc['primary_n1_context_rows']} "
            f"semantic_equivalence={qc['semantic_equivalence_pass']}"
        )

    equivalence = pd.DataFrame(
        qc_rows
    )
    canonical = pd.DataFrame(
        source_rows
    )
    schema = pd.DataFrame(
        schema_rows
    )

    all_pass = bool(
        equivalence[
            "semantic_equivalence_pass"
        ].all()
        and canonical[
            "resolution_status"
        ].eq(
            "RESOLVED_SEMANTIC_PRIMARY_N1_SUBSET_EQUIVALENCE"
        ).all()
    )

    overall_status = (
        "PASS_RESOLVED"
        if all_pass
        else "BLOCKED_SEMANTIC_EQUIVALENCE_FAILED"
    )

    input_qc.to_csv(
        outdir
        / "00_input_qc.csv",
        index=False,
    )
    equivalence.to_csv(
        outdir
        / "01_semantic_equivalence_qc.csv",
        index=False,
    )
    canonical.to_csv(
        outdir
        / "02_canonical_n1_n1cf_sources.csv",
        index=False,
    )
    schema.to_csv(
        outdir
        / "03_selected_source_schema.csv",
        index=False,
    )

    summary_lines = [
        "# Step380A Multi-Cancer N1/N1-CF Provenance Resolution v1.1",
        "",
        f"- Status: **{overall_status}**",
        "- Primary N1 recomputed: **False**",
        "- N1-CF recomputed: **False**",
        "- Mechanism module boundaries modified: **False**",
        "- Step340 mechanism classes modified: **False**",
        "",
        "## Why v1.0 was ambiguous",
        "",
        (
            "For each cancer, v1.0 found both the broad "
            "`edge_evidence_profile.parquet` and the narrower "
            "`primary_n1_context.parquet`. Their SHA256 values are expected to "
            "differ because they contain different row scopes. v1.1 resolves "
            "this by semantic subset equivalence rather than by filename or hash."
        ),
        "",
        "## Semantic-equivalence QC",
        "",
        equivalence[
            [
                "dataset",
                "edge_evidence_profile_rows",
                "edge_evidence_profile_primary_n1_rows",
                "primary_n1_context_rows",
                "full_schema_column_order_equal",
                "primary_context_all_primary_n1_true",
                "filtered_row_count_equals_primary_context",
                "occurrence_key_set_equal",
                "provenance_critical_fields_equal",
                "n1_cf_equals_strict_eligible_cross_family_support",
                "semantic_equivalence_pass",
            ]
        ].to_markdown(
            index=False
        ),
        "",
        "## Canonical frozen sources",
        "",
        canonical.to_markdown(
            index=False
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "The selected Primary-N1 context table is used only as a post-hoc "
            "computational context source for frozen mechanism modules. N1 is "
            "not confirmed novelty, and N1-CF is not independent biological "
            "validation."
        ),
        "",
        "## Next step",
        "",
        (
            "Proceed to Step380B only if all three datasets are PASS_RESOLVED. "
            "Step380B will map these frozen Primary-N1/N1-CF occurrences to the "
            "already-frozen mechanism modules without changing module boundaries."
        ),
        "",
    ]

    (
        outdir
        / "summary.md"
    ).write_text(
        "\n".join(
            summary_lines
        ),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol":
                PROTOCOL,
            "created_at_utc":
                utc_now(),
            "status":
                overall_status,
            "upstream": {
                "step380a_v1_0_dir":
                    str(
                        v10
                    ),
                "step380a_v1_0_candidates_sha256":
                    sha256(
                        cand_path
                    ),
                "step380a_v1_0_resolution_sha256":
                    sha256(
                        res_path
                    ),
                "step380a_v1_0_manifest_sha256":
                    sha256(
                        v10_manifest_path
                    ),
            },
            "resolution":
                canonical.to_dict(
                    orient="records"
                ),
            "scientific_firewall": {
                "primary_n1_recomputed":
                    False,
                "n1_cf_recomputed":
                    False,
                "fei_read":
                    False,
                "synthetic_truth_read":
                    False,
                "mechanism_module_boundaries_modified":
                    False,
                "step340_mechanism_class_modified":
                    False,
                "selection_by_filename_only":
                    False,
                "selection_requires_semantic_subset_equivalence":
                    True,
                "n1_n1cf_role":
                    "POST_HOC_CONTEXT_ONLY",
                "n1_is_confirmed_novelty":
                    False,
                "n1cf_is_biological_validation":
                    False,
            },
            "next_step": (
                "STEP380B_POSTHOC_N1_N1CF_MODULE_CONTEXT"
                if all_pass
                else "REVIEW_SEMANTIC_EQUIVALENCE_FAILURE"
            ),
        },
        outdir
        / "run_manifest.json",
    )

    print("=" * 110)
    print(
        f"[STEP380A v1.1] {overall_status}"
    )
    print(
        canonical.to_string(
            index=False
        )
    )
    print(
        f"[OUTPUT] {outdir}"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
