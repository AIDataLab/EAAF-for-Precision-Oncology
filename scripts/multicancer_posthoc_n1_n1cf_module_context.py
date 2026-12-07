#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_POSTHOC_N1_N1CF_MODULE_CONTEXT_V1_1"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

STEP340_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "340_rule_based_mechanism_classification_v1_0"
)

STEP355_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "355_reactome_hallmark_corroboration_v1_1"
)

STEP380A_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "380A_n1_n1cf_provenance_resolution_v1_1"
)

OUT0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "380B_posthoc_n1_n1cf_module_context_v1_1"
)

DATASETS = ["GBM", "LGG", "OV"]

EXPECTED_MODULE_COUNTS = {
    ("GBM", 0): 5,
    ("GBM", 1): 5,
    ("GBM", 2): 5,
    ("GBM", 3): 5,
    ("GBM", 4): 4,
    ("LGG", 0): 6,
    ("LGG", 1): 6,
    ("LGG", 2): 6,
    ("OV", 0): 5,
    ("OV", 1): 4,
    ("OV", 2): 4,
    ("OV", 3): 3,
}

EXPECTED_TOTAL_MODULES = sum(EXPECTED_MODULE_COUNTS.values())
EXPECTED_FROZEN_CANDIDATES = 12

RELATION_ORDER = [
    "AUDIT_CORE_OVERLAP",
    "INTRA_MODULE_ADDITION",
    "MODULE_EXTENSION",
    "INTER_MODULE_BRIDGE",
    "N1CF_ONLY_COMPONENT",
]

FINAL_AUDIT_PATHS = {
    ds: (
        ROOT0
        / "runs"
        / f"{ds}_results_expanded_v1"
        / "05_final_integration"
        / "final_audited_edges.parquet"
    )
    for ds in DATASETS
}

AUDIT_PRIMARY = "PRIMARY_MECHANISM_CANDIDATE"
AUDIT_SECONDARY = "SECONDARY_MECHANISM_CANDIDATE"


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


def parse_bool(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)

    if pd.isna(x):
        return False

    if isinstance(x, (int, np.integer)):
        if int(x) in (0, 1):
            return bool(int(x))

    if isinstance(x, (float, np.floating)):
        if float(x) in (0.0, 1.0):
            return bool(int(x))

    t = str(x).strip().lower()

    if t in {"true", "t", "yes", "y", "1"}:
        return True
    if t in {"false", "f", "no", "n", "0", ""}:
        return False

    raise RuntimeError(f"Cannot parse boolean value: {x!r}")


def parse_genes(x: Any) -> list[str]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []

    return sorted(
        {
            str(g).strip().upper()
            for g in str(x).split("|")
            if str(g).strip()
        }
    )


def skeleton_key(a: Any, b: Any) -> str:
    aa = str(a).strip().upper()
    bb = str(b).strip().upper()

    if not aa or not bb:
        raise RuntimeError(
            f"Empty skeleton endpoint: {a!r}, {b!r}"
        )

    x, y = sorted([aa, bb])
    return f"{x}__PAIR__{y}"


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")

    raise RuntimeError(
        f"Unsupported table extension: {path}"
    )


def normalized_module_table(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    required = [
        "dataset",
        "subtype",
        "module_instance_id",
        "genes",
    ]

    if not all(
        c in colmap
        for c in required
    ):
        raise RuntimeError(
            "Module table missing required columns"
        )

    out = pd.DataFrame({
        "dataset":
            df[
                colmap["dataset"]
            ].astype(
                str
            ).str.strip(),
        "subtype":
            pd.to_numeric(
                df[
                    colmap["subtype"]
                ],
                errors="raise",
            ).astype(int),
        "module_instance_id":
            df[
                colmap["module_instance_id"]
            ].astype(
                str
            ).str.strip(),
        "genes":
            df[
                colmap["genes"]
            ].astype(
                str
            ),
    })

    if "module_id" in colmap:
        out["module_id"] = (
            df[
                colmap["module_id"]
            ].astype(
                str
            ).str.strip()
        )
    else:
        out["module_id"] = (
            out[
                "module_instance_id"
            ].str.split(
                ":",
                n=1,
            ).str[-1]
        )

    if "gene_count" in colmap:
        out["gene_count"] = pd.to_numeric(
            df[
                colmap["gene_count"]
            ],
            errors="raise",
        ).astype(int)
    else:
        out["gene_count"] = out[
            "genes"
        ].map(
            lambda x: len(
                parse_genes(x)
            )
        )

    out["genes"] = out[
        "genes"
    ].map(
        lambda x: "|".join(
            parse_genes(x)
        )
    )

    return out


def module_registry_signature(
    df: pd.DataFrame,
) -> str:
    q = df[
        [
            "dataset",
            "subtype",
            "module_instance_id",
            "genes",
        ]
    ].copy()

    q = q.sort_values(
        [
            "dataset",
            "subtype",
            "module_instance_id",
        ],
        kind="mergesort",
    )

    payload = q.to_csv(
        index=False
    ).encode(
        "utf-8"
    )

    return hashlib.sha256(
        payload
    ).hexdigest()


def validate_module_registry(
    modules: pd.DataFrame,
) -> None:
    if len(modules) != EXPECTED_TOTAL_MODULES:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_MODULES} frozen modules, observed={len(modules)}"
        )

    if modules[
        [
            "dataset",
            "subtype",
            "module_instance_id",
        ]
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate module_instance_id within dataset/subtype"
        )

    observed = (
        modules.groupby(
            [
                "dataset",
                "subtype",
            ]
        ).size().to_dict()
    )

    if observed != EXPECTED_MODULE_COUNTS:
        raise RuntimeError(
            f"Frozen module-count regression failed.\n"
            f"Observed={observed}\n"
            f"Expected={EXPECTED_MODULE_COUNTS}"
        )

    for _, r in modules.iterrows():
        genes = parse_genes(
            r["genes"]
        )

        if len(genes) != int(
            r[
                "gene_count"
            ]
        ):
            raise RuntimeError(
                f"{r['dataset']} {r['module_instance_id']}: gene_count mismatch"
            )

    # Audit community membership must be a partition of genes within subtype.
    for (
        ds,
        st,
    ), q in modules.groupby(
        [
            "dataset",
            "subtype",
        ]
    ):
        owner = {}

        for _, r in q.iterrows():
            for g in parse_genes(
                r["genes"]
            ):
                if g in owner:
                    raise RuntimeError(
                        f"{ds} subtype={st}: gene {g} belongs to multiple frozen modules: "
                        f"{owner[g]} and {r['module_instance_id']}"
                    )

                owner[g] = r[
                    "module_instance_id"
                ]


def discover_frozen_module_registry(
    step340_dir: Path,
) -> tuple[
    pd.DataFrame,
    Path,
    str,
    pd.DataFrame,
]:
    """
    Resolve the frozen 58-module registry by semantic content, not filename.
    Equivalent copies are allowed if their normalized module registry signature
    is identical.
    """
    rows = []
    candidates = []

    for p in step340_dir.rglob("*"):
        if (
            not p.is_file()
            or p.suffix.lower()
            not in {
                ".csv",
                ".tsv",
                ".parquet",
            }
        ):
            continue

        try:
            raw = read_table(
                p
            )
        except Exception as exc:
            rows.append({
                "path":
                    str(
                        p.resolve()
                    ),
                "status":
                    f"READ_FAIL:{type(exc).__name__}:{exc}",
                "module_candidate":
                    False,
                "normalized_signature":
                    "",
            })
            continue

        try:
            norm = normalized_module_table(
                raw
            )
            validate_module_registry(
                norm
            )
            sig = module_registry_signature(
                norm
            )

            rows.append({
                "path":
                    str(
                        p.resolve()
                    ),
                "status":
                    "PASS_58_MODULE_REGISTRY",
                "module_candidate":
                    True,
                "normalized_signature":
                    sig,
            })

            candidates.append(
                (
                    p,
                    norm,
                    sig,
                )
            )

        except Exception as exc:
            rows.append({
                "path":
                    str(
                        p.resolve()
                    ),
                "status":
                    f"NOT_FROZEN_58_MODULE_REGISTRY:{type(exc).__name__}",
                "module_candidate":
                    False,
                "normalized_signature":
                    "",
            })

    scan = pd.DataFrame(
        rows
    )

    if not candidates:
        raise RuntimeError(
            f"No frozen 58-module registry found under {step340_dir}"
        )

    signatures = {
        x[2]
        for x in candidates
    }

    if len(signatures) != 1:
        detail = "\n".join(
            f"{p}: {sig}"
            for p, _, sig in candidates
        )

        raise RuntimeError(
            "Multiple non-equivalent 58-module registries detected under Step340:\n"
            + detail
        )

    # Deterministic representative: shortest path then lexical path.
    candidates = sorted(
        candidates,
        key=lambda x: (
            len(
                str(
                    x[0]
                )
            ),
            str(
                x[0]
            ),
        ),
    )

    p, norm, sig = candidates[
        0
    ]

    return (
        norm,
        p,
        sig,
        scan,
    )


def detect_endpoint_columns(
    df: pd.DataFrame,
) -> tuple[
    str,
    str,
]:
    lower = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    # Final-integration audited-edge tables are skeleton-level and the
    # canonical endpoint fields are typically `skeleton_gene_a` /
    # `skeleton_gene_b`.  v1.0 omitted this schema and therefore failed before
    # any N1/N1-CF mapping was performed.
    # Keep additional historical/native aliases for compatibility, but prefer
    # the explicit skeleton-level representation when available.
    pairs = [
        (
            "skeleton_gene_a",
            "skeleton_gene_b",
        ),
        (
            "pair_gene_a",
            "pair_gene_b",
        ),
        (
            "pair_gene1",
            "pair_gene2",
        ),
        (
            "source_gene",
            "target_gene",
        ),
        (
            "gene_i",
            "gene_j",
        ),
        (
            "source",
            "target",
        ),
        (
            "src",
            "dst",
        ),
        (
            "gene_a",
            "gene_b",
        ),
        (
            "gene1",
            "gene2",
        ),
        (
            "regulator",
            "target",
        ),
        (
            "from",
            "to",
        ),
    ]

    for a, b in pairs:
        if a in lower and b in lower:
            return (
                lower[a],
                lower[b],
            )

    raise RuntimeError(
        "Cannot detect endpoint columns. "
        f"Available columns={list(df.columns)}"
    )


def audit_core_skeletons(
    final_audit_path: Path,
) -> tuple[
    dict[int, set[str]],
    pd.DataFrame,
]:
    df = pd.read_parquet(
        final_audit_path
    )

    lower = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    if "subtype" not in lower:
        raise RuntimeError(
            f"{final_audit_path}: subtype column missing"
        )

    if "mechanism_use_recommendation" not in lower:
        raise RuntimeError(
            f"{final_audit_path}: mechanism_use_recommendation missing"
        )

    a_col, b_col = detect_endpoint_columns(
        df
    )

    subtype_col = lower[
        "subtype"
    ]
    rec_col = lower[
        "mechanism_use_recommendation"
    ]

    q = df[
        df[
            rec_col
        ].astype(
            str
        ).isin(
            [
                AUDIT_PRIMARY,
                AUDIT_SECONDARY,
            ]
        )
    ].copy()

    q["_subtype"] = pd.to_numeric(
        q[
            subtype_col
        ],
        errors="raise",
    ).astype(int)

    q["_skeleton"] = [
        skeleton_key(
            a,
            b,
        )
        for a, b in zip(
            q[
                a_col
            ],
            q[
                b_col
            ],
        )
    ]

    if q[
        [
            "_subtype",
            "_skeleton",
        ]
    ].duplicated().any():
        dup = q.loc[
            q[
                [
                    "_subtype",
                    "_skeleton",
                ]
            ].duplicated(
                keep=False
            ),
            [
                "_subtype",
                "_skeleton",
            ],
        ].head(
            30
        )

        raise RuntimeError(
            f"{final_audit_path}: duplicate Audit-Core subtype skeletons:\n"
            + dup.to_string(
                index=False
            )
        )

    out = {
        int(st): set(
            z[
                "_skeleton"
            ]
        )
        for st, z in q.groupby(
            "_subtype"
        )
    }

    diag = (
        q.groupby(
            "_subtype"
        )
        .agg(
            audit_core_edges=(
                "_skeleton",
                "nunique",
            ),
        )
        .reset_index()
        .rename(
            columns={
                "_subtype":
                    "subtype",
            }
        )
    )

    # Preserve the exact endpoint schema used for provenance/debugging.
    diag["endpoint_gene_a_column"] = str(a_col)
    diag["endpoint_gene_b_column"] = str(b_col)

    return (
        out,
        diag,
    )


def module_owner_maps(
    modules: pd.DataFrame,
) -> dict[
    tuple[str, int],
    dict[str, str],
]:
    out = {}

    for (
        ds,
        st,
    ), q in modules.groupby(
        [
            "dataset",
            "subtype",
        ]
    ):
        m = {}

        for _, r in q.iterrows():
            for g in parse_genes(
                r[
                    "genes"
                ]
            ):
                if g in m:
                    raise RuntimeError(
                        f"{ds} subtype={st}: duplicated module membership for {g}"
                    )

                m[g] = str(
                    r[
                        "module_instance_id"
                    ]
                )

        out[
            (
                str(
                    ds
                ),
                int(
                    st
                ),
            )
        ] = m

    return out


def aggregate_primary_n1(
    df: pd.DataFrame,
    ds: str,
) -> pd.DataFrame:
    required = [
        "dataset",
        "method",
        "subtype",
        "source_gene",
        "target_gene",
        "primary_n1",
        "n1_cf",
        "eligible_independent_cross_family_supported",
        "eligible_independent_family_support_count",
        "n1_context_profile",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"{ds}: canonical N1 table missing columns: {missing}"
        )

    q = df.copy()

    q[
        "dataset"
    ] = q[
        "dataset"
    ].astype(
        str
    )

    if not q[
        "dataset"
    ].eq(
        ds
    ).all():
        raise RuntimeError(
            f"{ds}: canonical N1 source contains unexpected dataset values "
            f"{sorted(q['dataset'].unique().tolist())}"
        )

    q[
        "subtype"
    ] = pd.to_numeric(
        q[
            "subtype"
        ],
        errors="raise",
    ).astype(int)

    q[
        "_primary_n1"
    ] = q[
        "primary_n1"
    ].map(
        parse_bool
    )

    if not q[
        "_primary_n1"
    ].all():
        raise RuntimeError(
            f"{ds}: canonical Primary-N1 context contains non-Primary-N1 rows"
        )

    q[
        "_n1_cf"
    ] = q[
        "n1_cf"
    ].map(
        parse_bool
    )

    q[
        "_strict_cf"
    ] = q[
        "eligible_independent_cross_family_supported"
    ].map(
        parse_bool
    )

    if not (
        q[
            "_n1_cf"
        ]
        == q[
            "_strict_cf"
        ]
    ).all():
        raise RuntimeError(
            f"{ds}: n1_cf semantic regression failed"
        )

    q[
        "source_gene"
    ] = q[
        "source_gene"
    ].astype(
        str
    ).str.strip().str.upper()

    q[
        "target_gene"
    ] = q[
        "target_gene"
    ].astype(
        str
    ).str.strip().str.upper()

    q[
        "_skeleton"
    ] = [
        skeleton_key(
            a,
            b,
        )
        for a, b in zip(
            q[
                "source_gene"
            ],
            q[
                "target_gene"
            ],
        )
    ]

    rows = []

    for (
        st,
        sk,
    ), g in q.groupby(
        [
            "subtype",
            "_skeleton",
        ],
        sort=True,
    ):
        endpoints = sk.split(
            "__PAIR__"
        )

        cf = g[
            g[
                "_n1_cf"
            ]
        ].copy()

        family_count_vals = pd.to_numeric(
            g[
                "eligible_independent_family_support_count"
            ],
            errors="coerce",
        )

        rows.append({
            "dataset":
                ds,
            "subtype":
                int(
                    st
                ),
            "skeleton_key":
                sk,
            "skeleton_gene_a":
                endpoints[
                    0
                ],
            "skeleton_gene_b":
                endpoints[
                    1
                ],
            "primary_n1_occurrence_count":
                int(
                    len(
                        g
                    )
                ),
            "primary_n1_methods":
                "|".join(
                    sorted(
                        set(
                            g[
                                "method"
                            ].astype(
                                str
                            )
                        )
                    )
                ),
            "strict_n1cf":
                bool(
                    g[
                        "_n1_cf"
                    ].any()
                ),
            "strict_n1cf_occurrence_count":
                int(
                    g[
                        "_n1_cf"
                    ].sum()
                ),
            "strict_n1cf_focal_methods":
                "|".join(
                    sorted(
                        set(
                            cf[
                                "method"
                            ].astype(
                                str
                            )
                        )
                    )
                )
                if len(
                    cf
                )
                else "",
            "max_eligible_independent_family_support_count":
                (
                    float(
                        family_count_vals.max()
                    )
                    if family_count_vals.notna().any()
                    else np.nan
                ),
            "n1_context_profiles":
                "|".join(
                    sorted(
                        set(
                            g[
                                "n1_context_profile"
                            ].dropna().astype(
                                str
                            )
                        )
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def relation_for_skeleton(
    ds: str,
    subtype: int,
    gene_a: str,
    gene_b: str,
    sk: str,
    owner_map: dict[str, str],
    audit_core_set: set[str],
) -> tuple[
    str,
    str,
    str,
]:
    ma = owner_map.get(
        gene_a
    )
    mb = owner_map.get(
        gene_b
    )

    touched = sorted(
        {
            x
            for x in [
                ma,
                mb,
            ]
            if x is not None
        }
    )

    outside = sorted(
        {
            g
            for g, m in [
                (
                    gene_a,
                    ma,
                ),
                (
                    gene_b,
                    mb,
                ),
            ]
            if m is None
        }
    )

    if sk in audit_core_set:
        relation = (
            "AUDIT_CORE_OVERLAP"
        )

    elif (
        ma is not None
        and mb is not None
        and ma == mb
    ):
        relation = (
            "INTRA_MODULE_ADDITION"
        )

    elif (
        (
            ma is not None
            and mb is None
        )
        or (
            ma is None
            and mb is not None
        )
    ):
        relation = (
            "MODULE_EXTENSION"
        )

    elif (
        ma is not None
        and mb is not None
        and ma != mb
    ):
        relation = (
            "INTER_MODULE_BRIDGE"
        )

    elif (
        ma is None
        and mb is None
    ):
        relation = (
            "N1CF_ONLY_COMPONENT"
        )

    else:
        raise RuntimeError(
            f"Unhandled N1-CF relation state: {ds} subtype={subtype} {sk}"
        )

    return (
        relation,
        "|".join(
            touched
        ),
        "|".join(
            outside
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT0,
    )
    ap.add_argument(
        "--step340-dir",
        type=Path,
        default=STEP340_DIR0,
    )
    ap.add_argument(
        "--step355-dir",
        type=Path,
        default=STEP355_DIR0,
    )
    ap.add_argument(
        "--step380a-dir",
        type=Path,
        default=STEP380A_DIR0,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=OUT0,
    )

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step340_dir = args.step340_dir.expanduser().resolve()
    step355_dir = args.step355_dir.expanduser().resolve()
    step380a_dir = args.step380a_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    canonical_path = (
        step380a_dir
        / "02_canonical_n1_n1cf_sources.csv"
    )
    step380a_manifest_path = (
        step380a_dir
        / "run_manifest.json"
    )
    profile_path = (
        step355_dir
        / "04_fourcancer_reactome_hallmark_profile.csv"
    )

    for p in [
        canonical_path,
        step380a_manifest_path,
        profile_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(
                p
            )

    step380a_manifest = json.loads(
        step380a_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if step380a_manifest.get(
        "status"
    ) != "PASS_RESOLVED":
        raise RuntimeError(
            "Step380A v1.1 is not PASS_RESOLVED"
        )

    canonical = pd.read_csv(
        canonical_path
    )

    if set(
        canonical[
            "dataset"
        ].astype(
            str
        )
    ) != set(
        DATASETS
    ):
        raise RuntimeError(
            "Canonical N1/N1-CF source registry does not contain exactly GBM/LGG/OV"
        )

    if not canonical[
        "resolution_status"
    ].eq(
        "RESOLVED_SEMANTIC_PRIMARY_N1_SUBSET_EQUIVALENCE"
    ).all():
        raise RuntimeError(
            "Not all canonical N1/N1-CF sources are semantically resolved"
        )

    # ---- resolve frozen all-module registry ----
    (
        modules,
        module_registry_path,
        module_registry_signature,
        module_scan,
    ) = discover_frozen_module_registry(
        step340_dir
    )

    validate_module_registry(
        modules
    )

    # ---- frozen mechanism candidates ----
    profile_all = pd.read_csv(
        profile_path
    )

    candidates = profile_all[
        profile_all[
            "dataset"
        ].astype(
            str
        ).isin(
            DATASETS
        )
    ].copy()

    if len(
        candidates
    ) != EXPECTED_FROZEN_CANDIDATES:
        raise RuntimeError(
            f"Expected 12 frozen new-cancer mechanism candidates, observed={len(candidates)}"
        )

    required_candidate_cols = [
        "dataset",
        "subtype",
        "module_instance_id",
        "genes",
        "frozen_mechanism_class",
        "effect_direction",
    ]

    missing_candidate_cols = [
        c
        for c in required_candidate_cols
        if c not in candidates.columns
    ]

    if missing_candidate_cols:
        raise RuntimeError(
            f"Step355 profile missing candidate columns: {missing_candidate_cols}"
        )

    candidates[
        "subtype"
    ] = pd.to_numeric(
        candidates[
            "subtype"
        ],
        errors="raise",
    ).astype(int)

    # Module membership and gene sets must be identical between Step340 and Step355.
    module_lookup = modules.set_index(
        [
            "dataset",
            "subtype",
            "module_instance_id",
        ]
    )

    for _, r in candidates.iterrows():
        key = (
            str(
                r[
                    "dataset"
                ]
            ),
            int(
                r[
                    "subtype"
                ]
            ),
            str(
                r[
                    "module_instance_id"
                ]
            ),
        )

        if key not in module_lookup.index:
            raise RuntimeError(
                f"Frozen candidate missing from 58-module registry: {key}"
            )

        a = set(
            parse_genes(
                r[
                    "genes"
                ]
            )
        )
        b = set(
            parse_genes(
                module_lookup.loc[
                    key,
                    "genes",
                ]
            )
        )

        if a != b:
            raise RuntimeError(
                f"Frozen candidate module gene drift for {key}: "
                f"Step355={sorted(a)} Step340={sorted(b)}"
            )

    owner_maps = module_owner_maps(
        modules
    )

    # ---- frozen clean Audit-Core skeletons ----
    audit_core_by_dataset = {}
    audit_diag_frames = []
    final_audit_hashes = {}

    for ds in DATASETS:
        p = Path(
            str(
                FINAL_AUDIT_PATHS[
                    ds
                ]
            ).replace(
                str(
                    ROOT0
                ),
                str(
                    root
                ),
                1,
            )
        )

        if not p.is_file():
            raise FileNotFoundError(
                p
            )

        (
            audit_sets,
            diag,
        ) = audit_core_skeletons(
            p
        )

        audit_core_by_dataset[
            ds
        ] = audit_sets

        diag.insert(
            0,
            "dataset",
            ds,
        )

        audit_diag_frames.append(
            diag
        )

        final_audit_hashes[
            ds
        ] = {
            "path":
                str(
                    p.resolve()
                ),
            "sha256":
                sha256(
                    p
                ),
        }

    audit_diag = pd.concat(
        audit_diag_frames,
        ignore_index=True,
    )

    # Regression against frozen module-stage Audit-Core edge counts.
    # These are edge counts from the clean Primary+Secondary graph, before any
    # N1/N1-CF post-hoc mapping.
    expected_audit_core_edges = {
        ("GBM", 0): 209,
        ("GBM", 1): 205,
        ("GBM", 2): 220,
        ("GBM", 3): 245,
        ("GBM", 4): 210,
        ("LGG", 0): 211,
        ("LGG", 1): 206,
        ("LGG", 2): 191,
        ("OV", 0): 116,
        ("OV", 1): 120,
        ("OV", 2): 125,
        ("OV", 3): 108,
    }

    observed_audit_core_edges = {
        (
            str(
                r.dataset
            ),
            int(
                r.subtype
            ),
        ):
            int(
                r.audit_core_edges
            )
        for r in audit_diag.itertuples(
            index=False
        )
    }

    if observed_audit_core_edges != expected_audit_core_edges:
        raise RuntimeError(
            "Clean Audit-Core edge-count regression failed.\n"
            f"Observed={observed_audit_core_edges}\n"
            f"Expected={expected_audit_core_edges}"
        )

    # ---- aggregate frozen Primary N1 occurrences to unique skeletons ----
    primary_frames = []
    canonical_hash_qc = []

    for ds in DATASETS:
        r = canonical[
            canonical[
                "dataset"
            ].astype(
                str
            ).eq(
                ds
            )
        ]

        if len(
            r
        ) != 1:
            raise RuntimeError(
                f"{ds}: missing/duplicate canonical source row"
            )

        source_path = Path(
            r.iloc[
                0
            ][
                "canonical_posthoc_n1_n1cf_source"
            ]
        )

        expected_sha = str(
            r.iloc[
                0
            ][
                "canonical_source_sha256"
            ]
        )

        if not source_path.is_file():
            raise FileNotFoundError(
                source_path
            )

        observed_sha = sha256(
            source_path
        )

        if observed_sha != expected_sha:
            raise RuntimeError(
                f"{ds}: canonical N1/N1-CF source hash mismatch: "
                f"{observed_sha} != {expected_sha}"
            )

        raw = pd.read_parquet(
            source_path
        )

        agg = aggregate_primary_n1(
            raw,
            ds,
        )

        primary_frames.append(
            agg
        )

        canonical_hash_qc.append({
            "dataset":
                ds,
            "canonical_source_path":
                str(
                    source_path.resolve()
                ),
            "expected_sha256":
                expected_sha,
            "observed_sha256":
                observed_sha,
            "sha256_pass":
                True,
            "raw_primary_n1_occurrences":
                int(
                    len(
                        raw
                    )
                ),
            "unique_primary_n1_skeletons":
                int(
                    len(
                        agg
                    )
                ),
            "unique_strict_n1cf_skeletons":
                int(
                    agg[
                        "strict_n1cf"
                    ].sum()
                ),
        })

    primary = pd.concat(
        primary_frames,
        ignore_index=True,
    )

    # ---- classify UNIQUE strict N1-CF skeletons against frozen Audit modules ----
    strict = primary[
        primary[
            "strict_n1cf"
        ]
    ].copy()

    relation_rows = []

    for _, r in strict.iterrows():
        ds = str(
            r[
                "dataset"
            ]
        )
        st = int(
            r[
                "subtype"
            ]
        )

        owner = owner_maps.get(
            (
                ds,
                st,
            )
        )

        if owner is None:
            raise RuntimeError(
                f"Missing frozen module owner map for {ds} subtype={st}"
            )

        audit_set = audit_core_by_dataset[
            ds
        ].get(
            st,
            set(),
        )

        (
            relation,
            touched,
            outside,
        ) = relation_for_skeleton(
            ds,
            st,
            str(
                r[
                    "skeleton_gene_a"
                ]
            ),
            str(
                r[
                    "skeleton_gene_b"
                ]
            ),
            str(
                r[
                    "skeleton_key"
                ]
            ),
            owner,
            audit_set,
        )

        relation_rows.append({
            **r.to_dict(),
            "n1cf_relation_to_audit_core":
                relation,
            "audit_modules_touched":
                touched,
            "new_genes_outside_audit_modules":
                outside,
            "audit_core_skeleton_overlap":
                bool(
                    str(
                        r[
                            "skeleton_key"
                        ]
                    )
                    in audit_set
                ),
        })

    relation = pd.DataFrame(
        relation_rows
    )

    # Every strict skeleton must map to exactly one frozen category.
    if len(
        relation
    ) != len(
        strict
    ):
        raise RuntimeError(
            "Strict N1-CF skeleton count changed during relation mapping"
        )

    if not set(
        relation[
            "n1cf_relation_to_audit_core"
        ]
    ).issubset(
        set(
            RELATION_ORDER
        )
    ):
        raise RuntimeError(
            "Unexpected N1-CF relation category"
        )

    # ---- subtype-level landscape ----
    subtype_relation = (
        relation.groupby(
            [
                "dataset",
                "subtype",
                "n1cf_relation_to_audit_core",
            ]
        ).size()
        .rename(
            "count"
        )
        .reset_index()
    )

    subtype_relation[
        "n1cf_relation_to_audit_core"
    ] = pd.Categorical(
        subtype_relation[
            "n1cf_relation_to_audit_core"
        ],
        categories=RELATION_ORDER,
        ordered=True,
    )

    subtype_relation = subtype_relation.sort_values(
        [
            "dataset",
            "subtype",
            "n1cf_relation_to_audit_core",
        ]
    ).reset_index(
        drop=True
    )

    subtype_relation[
        "n1cf_relation_to_audit_core"
    ] = subtype_relation[
        "n1cf_relation_to_audit_core"
    ].astype(
        str
    )

    # ---- candidate-level all Primary-N1 context ----
    candidate_primary_rows = []
    candidate_n1cf_rows = []
    incident_rows = []
    extension_rows = []
    bridge_rows = []

    for _, c in candidates.iterrows():
        ds = str(
            c[
                "dataset"
            ]
        )
        st = int(
            c[
                "subtype"
            ]
        )
        mid = str(
            c[
                "module_instance_id"
            ]
        )
        genes = set(
            parse_genes(
                c[
                    "genes"
                ]
            )
        )

        psub = primary[
            primary[
                "dataset"
            ].astype(
                str
            ).eq(
                ds
            )
            & primary[
                "subtype"
            ].eq(
                st
            )
        ].copy()

        pinc = psub[
            psub[
                "skeleton_gene_a"
            ].isin(
                genes
            )
            | psub[
                "skeleton_gene_b"
            ].isin(
                genes
            )
        ].copy()

        candidate_primary_rows.append({
            "dataset":
                ds,
            "subtype":
                st,
            "module_instance_id":
                mid,
            "frozen_mechanism_class":
                str(
                    c[
                        "frozen_mechanism_class"
                    ]
                ),
            "effect_direction":
                str(
                    c[
                        "effect_direction"
                    ]
                ),
            "module_gene_count":
                len(
                    genes
                ),
            "module_genes":
                "|".join(
                    sorted(
                        genes
                    )
                ),
            "incident_primary_n1_unique_skeleton_count":
                int(
                    len(
                        pinc
                    )
                ),
            "incident_primary_n1_occurrence_count":
                int(
                    pinc[
                        "primary_n1_occurrence_count"
                    ].sum()
                )
                if len(
                    pinc
                )
                else 0,
            "incident_primary_n1_methods":
                "|".join(
                    sorted(
                        {
                            m
                            for x in pinc[
                                "primary_n1_methods"
                            ].dropna().astype(
                                str
                            )
                            for m in x.split(
                                "|"
                            )
                            if m
                        }
                    )
                ),
            "incident_strict_n1cf_unique_skeleton_count":
                int(
                    pinc[
                        "strict_n1cf"
                    ].sum()
                )
                if len(
                    pinc
                )
                else 0,
        })

        rsub = relation[
            relation[
                "dataset"
            ].astype(
                str
            ).eq(
                ds
            )
            & relation[
                "subtype"
            ].eq(
                st
            )
        ].copy()

        rinc = rsub[
            rsub[
                "audit_modules_touched"
            ].fillna(
                ""
            ).map(
                lambda x: (
                    mid
                    in {
                        v
                        for v in str(
                            x
                        ).split(
                            "|"
                        )
                        if v
                    }
                )
            )
        ].copy()

        counts = {
            rel: int(
                (
                    rinc[
                        "n1cf_relation_to_audit_core"
                    ]
                    == rel
                ).sum()
            )
            for rel in RELATION_ORDER
        }

        # By construction an N1CF_ONLY_COMPONENT cannot touch an Audit module.
        if counts[
            "N1CF_ONLY_COMPONENT"
        ] != 0:
            raise RuntimeError(
                f"{mid}: N1CF_ONLY_COMPONENT cannot be incident to an Audit module"
            )

        outside_genes = sorted(
            {
                g
                for x in rinc.loc[
                    rinc[
                        "n1cf_relation_to_audit_core"
                    ].eq(
                        "MODULE_EXTENSION"
                    ),
                    "new_genes_outside_audit_modules",
                ].dropna().astype(
                    str
                )
                for g in x.split(
                    "|"
                )
                if g
            }
        )

        bridge_modules = sorted(
            {
                mod
                for x in rinc.loc[
                    rinc[
                        "n1cf_relation_to_audit_core"
                    ].eq(
                        "INTER_MODULE_BRIDGE"
                    ),
                    "audit_modules_touched",
                ].dropna().astype(
                    str
                )
                for mod in x.split(
                    "|"
                )
                if mod
                and mod != mid
            }
        )

        methods = sorted(
            {
                m
                for x in rinc[
                    "strict_n1cf_focal_methods"
                ].dropna().astype(
                    str
                )
                for m in x.split(
                    "|"
                )
                if m
            }
        )

        candidate_n1cf_rows.append({
            "dataset":
                ds,
            "subtype":
                st,
            "module_instance_id":
                mid,
            "frozen_mechanism_class":
                str(
                    c[
                        "frozen_mechanism_class"
                    ]
                ),
            "effect_direction":
                str(
                    c[
                        "effect_direction"
                    ]
                ),
            "module_gene_count":
                len(
                    genes
                ),
            "incident_strict_n1cf_unique_skeleton_count":
                int(
                    len(
                        rinc
                    )
                ),
            "audit_core_overlap_count":
                counts[
                    "AUDIT_CORE_OVERLAP"
                ],
            "intra_module_addition_count":
                counts[
                    "INTRA_MODULE_ADDITION"
                ],
            "module_extension_count":
                counts[
                    "MODULE_EXTENSION"
                ],
            "inter_module_bridge_count":
                counts[
                    "INTER_MODULE_BRIDGE"
                ],
            "n1cf_only_component_count":
                counts[
                    "N1CF_ONLY_COMPONENT"
                ],
            "new_extension_gene_count":
                len(
                    outside_genes
                ),
            "new_extension_genes":
                "|".join(
                    outside_genes
                ),
            "bridged_other_module_count":
                len(
                    bridge_modules
                ),
            "bridged_other_modules":
                "|".join(
                    bridge_modules
                ),
            "strict_n1cf_focal_methods":
                "|".join(
                    methods
                ),
            "n1cf_changes_module_boundary":
                False,
            "n1cf_changes_mechanism_class":
                False,
        })

        for _, e in rinc.iterrows():
            incident_rows.append({
                "dataset":
                    ds,
                "subtype":
                    st,
                "module_instance_id":
                    mid,
                "skeleton_key":
                    e[
                        "skeleton_key"
                    ],
                "skeleton_gene_a":
                    e[
                        "skeleton_gene_a"
                    ],
                "skeleton_gene_b":
                    e[
                        "skeleton_gene_b"
                    ],
                "n1cf_relation_to_audit_core":
                    e[
                        "n1cf_relation_to_audit_core"
                    ],
                "audit_modules_touched":
                    e[
                        "audit_modules_touched"
                    ],
                "new_genes_outside_audit_modules":
                    e[
                        "new_genes_outside_audit_modules"
                    ],
                "primary_n1_occurrence_count":
                    e[
                        "primary_n1_occurrence_count"
                    ],
                "primary_n1_methods":
                    e[
                        "primary_n1_methods"
                    ],
                "strict_n1cf_occurrence_count":
                    e[
                        "strict_n1cf_occurrence_count"
                    ],
                "strict_n1cf_focal_methods":
                    e[
                        "strict_n1cf_focal_methods"
                    ],
                "max_eligible_independent_family_support_count":
                    e[
                        "max_eligible_independent_family_support_count"
                    ],
            })

        for g in outside_genes:
            edge_count = int(
                (
                    rinc[
                        "n1cf_relation_to_audit_core"
                    ].eq(
                        "MODULE_EXTENSION"
                    )
                    & rinc[
                        "new_genes_outside_audit_modules"
                    ].fillna(
                        ""
                    ).map(
                        lambda x: g in {
                            z
                            for z in str(
                                x
                            ).split(
                                "|"
                            )
                            if z
                        }
                    )
                ).sum()
            )

            extension_rows.append({
                "dataset":
                    ds,
                "subtype":
                    st,
                "module_instance_id":
                    mid,
                "extension_gene":
                    g,
                "strict_n1cf_extension_edge_count":
                    edge_count,
                "posthoc_only":
                    True,
            })

        for bm in bridge_modules:
            edge_count = int(
                (
                    rinc[
                        "n1cf_relation_to_audit_core"
                    ].eq(
                        "INTER_MODULE_BRIDGE"
                    )
                    & rinc[
                        "audit_modules_touched"
                    ].fillna(
                        ""
                    ).map(
                        lambda x: bm in {
                            z
                            for z in str(
                                x
                            ).split(
                                "|"
                            )
                            if z
                        }
                    )
                ).sum()
            )

            bridge_rows.append({
                "dataset":
                    ds,
                "subtype":
                    st,
                "module_instance_id":
                    mid,
                "bridged_module_instance_id":
                    bm,
                "strict_n1cf_bridge_edge_count":
                    edge_count,
                "posthoc_only":
                    True,
            })

    candidate_primary = pd.DataFrame(
        candidate_primary_rows
    )
    candidate_n1cf = pd.DataFrame(
        candidate_n1cf_rows
    )
    incident = pd.DataFrame(
        incident_rows
    )
    extension = pd.DataFrame(
        extension_rows
    )
    bridges = pd.DataFrame(
        bridge_rows
    )

    # ---- preflight / provenance ----
    canonical_qc = pd.DataFrame(
        canonical_hash_qc
    )

    preflight_rows = [
        {
            "item":
                "step380a_v1_1_manifest",
            "path":
                str(
                    step380a_manifest_path
                ),
            "sha256":
                sha256(
                    step380a_manifest_path
                ),
            "status":
                "PASS_RESOLVED",
        },
        {
            "item":
                "step380a_v1_1_canonical_sources",
            "path":
                str(
                    canonical_path
                ),
            "sha256":
                sha256(
                    canonical_path
                ),
            "status":
                "PASS",
        },
        {
            "item":
                "step340_frozen_module_registry",
            "path":
                str(
                    module_registry_path.resolve()
                ),
            "sha256":
                sha256(
                    module_registry_path
                ),
            "normalized_module_registry_sha256":
                module_registry_signature,
            "observed_module_count":
                int(
                    len(
                        modules
                    )
                ),
            "status":
                "PASS",
        },
        {
            "item":
                "step355_frozen_candidate_profile",
            "path":
                str(
                    profile_path
                ),
            "sha256":
                sha256(
                    profile_path
                ),
            "observed_candidate_count":
                int(
                    len(
                        candidates
                    )
                ),
            "status":
                "PASS",
        },
    ]

    for r in canonical_qc.to_dict(
        orient="records"
    ):
        preflight_rows.append({
            "item":
                f"{r['dataset']}_canonical_n1_n1cf",
            "path":
                r[
                    "canonical_source_path"
                ],
            "sha256":
                r[
                    "observed_sha256"
                ],
            "expected_sha256":
                r[
                    "expected_sha256"
                ],
            "sha256_pass":
                r[
                    "sha256_pass"
                ],
            "raw_primary_n1_occurrences":
                r[
                    "raw_primary_n1_occurrences"
                ],
            "unique_primary_n1_skeletons":
                r[
                    "unique_primary_n1_skeletons"
                ],
            "unique_strict_n1cf_skeletons":
                r[
                    "unique_strict_n1cf_skeletons"
                ],
            "status":
                "PASS",
        })

    preflight = pd.DataFrame(
        preflight_rows
    )

    # ---- save ----
    preflight.to_csv(
        outdir
        / "00_preflight.csv",
        index=False,
    )
    modules.to_csv(
        outdir
        / "01_frozen_audit_module_registry.csv",
        index=False,
    )
    primary.to_csv(
        outdir
        / "02_primary_n1_unique_skeletons.csv",
        index=False,
    )
    relation.to_csv(
        outdir
        / "03_strict_n1cf_relation_to_audit_core.csv",
        index=False,
    )
    subtype_relation.to_csv(
        outdir
        / "04_n1cf_subtype_relation_summary.csv",
        index=False,
    )
    candidate_primary.to_csv(
        outdir
        / "05_candidate_primary_n1_context_summary.csv",
        index=False,
    )
    candidate_n1cf.to_csv(
        outdir
        / "06_candidate_n1cf_context_summary.csv",
        index=False,
    )
    incident.to_csv(
        outdir
        / "07_candidate_n1cf_incident_edges.csv",
        index=False,
    )
    extension.to_csv(
        outdir
        / "08_candidate_n1cf_extension_genes.csv",
        index=False,
    )
    bridges.to_csv(
        outdir
        / "09_candidate_n1cf_bridge_modules.csv",
        index=False,
    )

    # Save module-registry discovery provenance as an extra QC artifact.
    module_scan.to_csv(
        outdir
        / "10_step340_module_registry_discovery_qc.csv",
        index=False,
    )

    total_primary_skeletons = int(
        len(
            primary
        )
    )
    total_strict_skeletons = int(
        len(
            relation
        )
    )

    rel_counts = {
        rel: int(
            (
                relation[
                    "n1cf_relation_to_audit_core"
                ]
                == rel
            ).sum()
        )
        for rel in RELATION_ORDER
    }

    candidate_with_n1cf = int(
        (
            candidate_n1cf[
                "incident_strict_n1cf_unique_skeleton_count"
            ]
            > 0
        ).sum()
    )

    summary_lines = [
        "# Step380B Multi-Cancer Post-hoc N1/N1-CF Module Context v1.1",
        "",
        "- Status: **PASS**",
        f"- Frozen Audit modules: **{len(modules)}**",
        f"- Frozen mechanism candidates: **{len(candidates)}**",
        f"- Unique Primary-N1 skeletons across GBM/LGG/OV: **{total_primary_skeletons}**",
        f"- Unique strict N1-CF skeletons across GBM/LGG/OV: **{total_strict_skeletons}**",
        f"- Frozen mechanism candidates touched by >=1 strict N1-CF skeleton: **{candidate_with_n1cf}/{len(candidates)}**",
        "- Audit-Core module boundaries modified: **False**",
        "- Step340 mechanism classes modified: **False**",
        "- Primary N1 recomputed: **False**",
        "- N1-CF recomputed: **False**",
        "- v1.1 endpoint-schema fix changed scientific rules: **False**",
        "",
        "## v1.1 technical fix",
        "",
        (
            "v1.0 did not recognize the frozen final-integration endpoint fields "
            "`skeleton_gene_a` / `skeleton_gene_b`. v1.1 adds this canonical "
            "skeleton schema plus historical aliases. No upstream result or "
            "N1/N1-CF scientific definition was changed."
        ),
        "",
        "## Strict N1-CF relation landscape",
        "",
        "| relation | unique skeletons |",
        "|---|---:|",
    ]

    for rel in RELATION_ORDER:
        summary_lines.append(
            f"| `{rel}` | {rel_counts[rel]} |"
        )

    summary_lines += [
        "",
        "## Subtype-level landscape",
        "",
        subtype_relation.to_markdown(
            index=False
        ),
        "",
        "## Frozen candidate context",
        "",
        candidate_n1cf[
            [
                "dataset",
                "subtype",
                "module_instance_id",
                "frozen_mechanism_class",
                "incident_strict_n1cf_unique_skeleton_count",
                "audit_core_overlap_count",
                "intra_module_addition_count",
                "module_extension_count",
                "inter_module_bridge_count",
                "new_extension_gene_count",
                "bridged_other_module_count",
            ]
        ].to_markdown(
            index=False
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "N1/N1-CF was mapped only after the Audit modules and mechanism "
            "classes were frozen. AUDIT_CORE_OVERLAP therefore means additional "
            "computational corroboration of an existing Audit-Core edge. "
            "INTRA_MODULE_ADDITION, MODULE_EXTENSION and INTER_MODULE_BRIDGE "
            "describe post-hoc contextual topology only. They do not add genes "
            "to the frozen mechanism module, do not redefine module boundaries, "
            "and do not upgrade a mechanism class."
        ),
        "",
        (
            "N1CF_ONLY_COMPONENT is retained in the subtype-level landscape, "
            "but by definition cannot be incident to a frozen Audit module."
        ),
        "",
        "## Next step",
        "",
        (
            "Proceed to the final four-cancer mechanism evidence synthesis. "
            "Integrate the already-frozen mechanism class, expression/random-control "
            "evidence, Reactome/Hallmark context, literature corroboration, independent-"
            "cohort evidence availability/replication, and this N1/N1-CF post-hoc "
            "context as separate evidence dimensions without creating a scalar score."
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

    manifest = {
        "protocol":
            PROTOCOL,
        "created_at_utc":
            utc_now(),
        "status":
            "PASS",
        "upstream": {
            "step380a_v1_1": {
                "manifest_path":
                    str(
                        step380a_manifest_path.resolve()
                    ),
                "manifest_sha256":
                    sha256(
                        step380a_manifest_path
                    ),
                "canonical_registry_path":
                    str(
                        canonical_path.resolve()
                    ),
                "canonical_registry_sha256":
                    sha256(
                        canonical_path
                    ),
            },
            "step340_frozen_module_registry": {
                "path":
                    str(
                        module_registry_path.resolve()
                    ),
                "file_sha256":
                    sha256(
                        module_registry_path
                    ),
                "normalized_registry_sha256":
                    module_registry_signature,
                "module_count":
                    int(
                        len(
                            modules
                        )
                    ),
            },
            "step355_frozen_candidate_profile": {
                "path":
                    str(
                        profile_path.resolve()
                    ),
                "sha256":
                    sha256(
                        profile_path
                    ),
                "candidate_count":
                    int(
                        len(
                            candidates
                        )
                    ),
            },
            "canonical_n1_n1cf_sources":
                canonical_qc.to_dict(
                    orient="records"
                ),
            "final_audit_sources":
                final_audit_hashes,
        },
        "counts": {
            "frozen_audit_modules":
                int(
                    len(
                        modules
                    )
                ),
            "frozen_mechanism_candidates":
                int(
                    len(
                        candidates
                    )
                ),
            "unique_primary_n1_skeletons":
                total_primary_skeletons,
            "unique_strict_n1cf_skeletons":
                total_strict_skeletons,
            "strict_n1cf_relation_counts":
                rel_counts,
            "mechanism_candidates_with_incident_strict_n1cf":
                candidate_with_n1cf,
        },
        "relation_semantics": {
            "AUDIT_CORE_OVERLAP":
                "Strict N1-CF skeleton already exists as a clean Audit-Core Primary/Secondary edge; corroboration only.",
            "INTRA_MODULE_ADDITION":
                "New strict N1-CF skeleton joins two genes already in the same frozen Audit module.",
            "MODULE_EXTENSION":
                "New strict N1-CF skeleton joins one frozen Audit-module gene to one gene outside all frozen Audit modules.",
            "INTER_MODULE_BRIDGE":
                "New strict N1-CF skeleton joins genes assigned to two different frozen Audit modules.",
            "N1CF_ONLY_COMPONENT":
                "New strict N1-CF skeleton has neither endpoint in any frozen Audit module.",
        },
        "v1_1_fix": {
            "issue":
                "v1.0 endpoint detection omitted the final-integration skeleton_gene_a/skeleton_gene_b schema.",
            "fix":
                "Prefer skeleton_gene_a/skeleton_gene_b and retain historical endpoint aliases; scientific mapping rules unchanged.",
            "upstream_recompute_required":
                False,
        },
        "scientific_firewall": {
            "primary_n1_recomputed":
                False,
            "n1_cf_recomputed":
                False,
            "audit_core_module_boundaries_modified":
                False,
            "step340_mechanism_class_modified":
                False,
            "n1cf_used_for_candidate_selection":
                False,
            "n1cf_used_to_add_genes_to_frozen_module":
                False,
            "n1cf_is_independent_biological_validation":
                False,
            "n1_is_confirmed_novelty":
                False,
            "scalar_evidence_score_created":
                False,
        },
        "next_step":
            "FINAL_FOURCANCER_MECHANISM_EVIDENCE_SYNTHESIS",
    }

    write_json(
        manifest,
        outdir
        / "run_manifest.json",
    )

    print("=" * 110)
    print(
        "[STEP380B] PASS"
    )
    print(
        f"[MODULES] {len(modules)}"
    )
    print(
        f"[CANDIDATES] {len(candidates)}"
    )
    print(
        f"[PRIMARY N1 UNIQUE SKELETONS] {total_primary_skeletons}"
    )
    print(
        f"[STRICT N1-CF UNIQUE SKELETONS] {total_strict_skeletons}"
    )
    print(
        f"[CANDIDATES TOUCHED BY STRICT N1-CF] {candidate_with_n1cf}/{len(candidates)}"
    )
    print(
        "[RELATION COUNTS]",
        rel_counts,
    )
    print(
        f"[OUTPUT] {outdir}"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
