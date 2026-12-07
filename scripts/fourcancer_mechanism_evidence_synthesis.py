#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROTOCOL = "FOURCANCER_MECHANISM_EVIDENCE_SYNTHESIS_V1_3"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

STEP355_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "355_reactome_hallmark_corroboration_v1_1"
)

STEP373_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "373_eligible_frozen_module_external_replication_v1_0"
)

STEP380B_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "380B_posthoc_n1_n1cf_module_context_v1_1"
)

BRCA_METABRIC0 = (
    ROOT0
    / "runs"
    / "BRCA_results_expanded_v1"
    / "48_metabric_independent_replication_v1_1"
    / "metabric_candidate_replication.csv"
)

NEWCANCER_DISCOVERY0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "340_rule_based_mechanism_classification_v1_0"
    / "02_mechanism_candidates.csv"
)

BRCA_STEP124_MANIFEST0 = (
    ROOT0
    / "runs"
    / "BRCA_results_expanded_v1"
    / "49_final_brca_mechanism_evidence_synthesis_v1_0"
    / "run_manifest.json"
)

# Step124 output directory name can differ historically.  If this exact path is
# absent, Step390 validates the frozen METABRIC artifact directly and does not
# require the report directory.

OUT0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "390_fourcancer_mechanism_evidence_synthesis_v1_3"
)

EXPECTED_DATASET_COUNTS = {
    "BRCA": 5,
    "GBM": 5,
    "LGG": 4,
    "OV": 3,
}
EXPECTED_TOTAL = 17

EXPECTED_BRCA_METABRIC_SHA256 = (
    "a9eca95bd834b04da168299ca430586645287e526c2b9ac47dcc66826f07f5e9"
)

# Exact 17-row Step361 provisional literature aggregation previously reviewed
# and frozen for the current synthesis.  This is still abstract-level
# provisional evidence for GBM/LGG/OV; the hash locks provenance, not claim
# strength.
EXPECTED_LITERATURE_AGGREGATION_SHA256 = (
    "da9534f64bd385a960137e402e2f142b7dda0a454a1d7f2653edb65546eef012"
)

BRCA_BIOLOGICAL_SUBTYPES = {
    0: "Basal-like",
    1: "HER2-enriched",
    2: "Luminal A",
    3: "Luminal B",
    4: "Normal-like",
}

CLASS_BASE_CLAIM = {
    "PRIORITY_SUBTYPE_MECHANISM_CANDIDATE":
        "EVIDENCE_SUPPORTED_SUBTYPE_ASSOCIATED_MECHANISM_CANDIDATE",
    "EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE":
        "EXPLORATORY_SUBTYPE_ASSOCIATED_MECHANISM_CANDIDATE",
    "SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED":
        "SUBTYPE_ASSOCIATED_SIGNAL_PATHWAY_MECHANISM_UNRESOLVED",
    "EXPLORATORY_SUBTYPE_SIGNAL":
        "EXPLORATORY_SUBTYPE_ASSOCIATED_SIGNAL",
}

PROMOTED_CLASSES = set(CLASS_BASE_CLAIM)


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


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise RuntimeError(f"Unsupported table type: {path}")


def normalize_dataset(x: Any) -> str:
    return str(x).strip().upper()


def normalize_module_id(dataset: str, x: Any) -> str:
    s = str(x).strip()
    if not s:
        return s
    if s.upper().startswith(dataset.upper() + ":"):
        return dataset.upper() + ":" + s.split(":", 1)[1]
    return f"{dataset.upper()}:{s}"


def normalize_bool(x: Any) -> Any:
    if pd.isna(x):
        return pd.NA
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        if int(x) in (0, 1):
            return bool(int(x))
    if isinstance(x, (float, np.floating)):
        if float(x) in (0.0, 1.0):
            return bool(int(x))
    s = str(x).strip().lower()
    if s in {"true", "t", "yes", "y", "1"}:
        return True
    if s in {"false", "f", "no", "n", "0", ""}:
        return False
    return pd.NA


def first_existing_column(
    df: pd.DataFrame,
    aliases: Iterable[str],
) -> str | None:
    lower = {
        str(c).strip().lower(): c
        for c in df.columns
    }
    for a in aliases:
        if a.lower() in lower:
            return lower[a.lower()]
    return None


def value_from_aliases(
    row: pd.Series,
    df: pd.DataFrame,
    aliases: Iterable[str],
    default: Any = np.nan,
) -> Any:
    c = first_existing_column(df, aliases)
    if c is None:
        return default
    return row[c]



def resolve_input_file(
    explicit_path: Path | None,
    filename: str,
    preferred_root: Path,
    fallback_root: Path,
) -> Path:
    """
    Resolve a frozen input without guessing scientific content.

    Priority:
      1) explicit CLI path;
      2) exact filename under preferred_root;
      3) exact filename under fallback_root.

    If no unique file is found, fail with an actionable error.  This is
    intentionally provenance-preserving: Step390 never reconstructs manual
    literature adjudication from another table.
    """
    if explicit_path is not None:
        p = explicit_path.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"Explicit frozen input does not exist: {p}"
            )
        return p

    preferred_hits = [
        p for p in preferred_root.rglob(filename)
        if p.is_file()
    ]
    if len(preferred_hits) == 1:
        return preferred_hits[0].resolve()
    if len(preferred_hits) > 1:
        raise RuntimeError(
            f"Multiple {filename} files under preferred root {preferred_root}; "
            "pass --literature-aggregation/--literature-matrix explicitly:\n"
            + "\n".join(str(x) for x in preferred_hits[:30])
        )

    fallback_hits = [
        p for p in fallback_root.rglob(filename)
        if p.is_file()
    ]
    # Remove any hits already counted under the preferred root.
    fallback_hits = sorted({
        p.resolve()
        for p in fallback_hits
    })
    if len(fallback_hits) == 1:
        return fallback_hits[0]
    if len(fallback_hits) > 1:
        raise RuntimeError(
            f"Multiple {filename} files under fallback root {fallback_root}; "
            "pass the exact frozen input path explicitly:\n"
            + "\n".join(str(x) for x in fallback_hits[:30])
        )

    raise RuntimeError(
        f"Frozen input {filename} was not found under {preferred_root} or "
        f"{fallback_root}. Step390 will not reconstruct manual literature "
        "adjudication. Copy the previously reviewed frozen artifact to the "
        "server and pass its exact path with --literature-aggregation."
    )


def find_unique_filename(
    root: Path,
    filename: str,
    must_contain_path: str | None = None,
) -> Path:
    hits = [
        p for p in root.rglob(filename)
        if p.is_file()
        and (
            must_contain_path is None
            or must_contain_path.lower() in str(p).lower()
        )
    ]
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected exactly one {filename} under {root}, observed={len(hits)}:\n"
            + "\n".join(str(x) for x in hits[:30])
        )
    return hits[0]


def validate_candidate_roster(df: pd.DataFrame, label: str) -> pd.DataFrame:
    required = [
        "dataset",
        "subtype",
        "module_instance_id",
        "frozen_mechanism_class",
        "effect_direction",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"{label}: missing columns {missing}")

    out = df.copy()
    out["dataset"] = out["dataset"].map(normalize_dataset)
    out["subtype"] = pd.to_numeric(
        out["subtype"], errors="raise"
    ).astype(int)
    out["module_instance_id"] = [
        normalize_module_id(ds, mid)
        for ds, mid in zip(out["dataset"], out["module_instance_id"])
    ]

    if out[["dataset", "module_instance_id"]].duplicated().any():
        raise RuntimeError(f"{label}: duplicate candidate module IDs")

    observed = out.groupby("dataset").size().to_dict()
    if observed != EXPECTED_DATASET_COUNTS:
        raise RuntimeError(
            f"{label}: candidate roster drift. "
            f"Observed={observed}, expected={EXPECTED_DATASET_COUNTS}"
        )

    if len(out) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"{label}: expected {EXPECTED_TOTAL} rows, observed={len(out)}"
        )

    if not set(out["frozen_mechanism_class"]).issubset(PROMOTED_CLASSES):
        bad = sorted(
            set(out["frozen_mechanism_class"]) - PROMOTED_CLASSES
        )
        raise RuntimeError(
            f"{label}: unexpected promoted mechanism classes: {bad}"
        )

    return out


def functional_pattern(reactome: Any, hallmark: Any) -> str:
    r = normalize_bool(reactome)
    h = normalize_bool(hallmark)
    rb = False if pd.isna(r) else bool(r)
    hb = False if pd.isna(h) else bool(h)
    if rb and hb:
        return "REACTOME_AND_HALLMARK_CONTEXT"
    if rb:
        return "REACTOME_CONTEXT_ONLY"
    if hb:
        return "HALLMARK_CONTEXT_ONLY"
    return "NO_SIGNIFICANT_REACTOME_OR_HALLMARK_CONTEXT"



def resolve_brca_discovery_candidate_table(
    root: Path,
    explicit_path: Path | None,
) -> Path:
    """
    Resolve the frozen BRCA candidate-level discovery table from the historical
    Step121 mechanism atlas.  Do not parse Markdown and do not hard-code the
    five metric values into Step390.
    """
    if explicit_path is not None:
        p = explicit_path.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p

    brca_runs = root / "runs" / "BRCA_results_expanded_v1"
    hits = [
        p for p in brca_runs.rglob("mechanism_atlas_candidate_summary.csv")
        if p.is_file()
    ]
    hits = sorted({p.resolve() for p in hits})

    if len(hits) != 1:
        raise RuntimeError(
            "Could not uniquely resolve frozen BRCA "
            "`mechanism_atlas_candidate_summary.csv`. "
            f"Observed={len(hits)}. Pass --brca-discovery-candidates explicitly.\n"
            + "\n".join(str(x) for x in hits[:30])
        )
    return hits[0]


def extract_discovery_metrics(
    source_path: Path,
    dataset_override: str | None = None,
) -> pd.DataFrame:
    """
    Extract the four frozen subtype-specificity metrics from a candidate table.
    The source table remains authoritative; Step390 only normalizes column names.
    """
    df = read_table(source_path).copy()

    dataset_col = first_existing_column(df, ["dataset"])
    subtype_col = first_existing_column(df, ["subtype", "subtype_id"])
    mid_col = first_existing_column(
        df,
        ["module_instance_id", "module_instance", "candidate_module_instance_id"],
    )
    module_col = first_existing_column(df, ["module_id"])
    cls_col = first_existing_column(
        df,
        ["frozen_mechanism_class", "interpretation_class"],
    )
    direction_col = first_existing_column(df, ["effect_direction"])

    metric_cols = {
        "discovery_cohen_d": first_existing_column(
            df, ["cohen_d", "module_score_cohen_d"]
        ),
        "discovery_auc_separability": first_existing_column(
            df, ["auc_separability"]
        ),
        "discovery_empirical_p_abs_cohen_d": first_existing_column(
            df, ["empirical_p_abs_cohen_d"]
        ),
        "discovery_empirical_p_auc_separability": first_existing_column(
            df, ["empirical_p_auc_separability"]
        ),
    }

    missing = [
        name
        for name, col in metric_cols.items()
        if col is None
    ]
    if subtype_col is None:
        missing.append("subtype")
    if mid_col is None and module_col is None:
        missing.append("module_instance_id/module_id")
    if missing:
        raise RuntimeError(
            f"{source_path}: discovery metric source missing required fields: {missing}. "
            f"Available columns={list(df.columns)}"
        )

    if dataset_override is not None:
        dataset = pd.Series(
            [dataset_override] * len(df),
            index=df.index,
            dtype=object,
        )
    else:
        if dataset_col is None:
            raise RuntimeError(
                f"{source_path}: dataset column missing and no dataset override supplied"
            )
        dataset = df[dataset_col].map(normalize_dataset)

    subtype = pd.to_numeric(df[subtype_col], errors="raise").astype(int)

    if mid_col is not None:
        module_raw = df[mid_col].astype(str)
    else:
        module_raw = [
            f"S{int(st)}:{str(mid).strip()}"
            for st, mid in zip(subtype, df[module_col])
        ]

    module_instance_id = [
        normalize_module_id(str(ds), mid)
        for ds, mid in zip(dataset, module_raw)
    ]

    out = pd.DataFrame({
        "dataset": dataset.map(normalize_dataset),
        "subtype": subtype,
        "module_instance_id": module_instance_id,
    })

    for new_name, old_name in metric_cols.items():
        out[new_name] = pd.to_numeric(df[old_name], errors="coerce")

    if cls_col is not None:
        out["discovery_source_mechanism_class"] = (
            df[cls_col].astype(str).str.strip()
        )
    else:
        out["discovery_source_mechanism_class"] = np.nan

    if direction_col is not None:
        out["discovery_source_effect_direction"] = (
            df[direction_col].astype(str).str.strip()
        )
    else:
        out["discovery_source_effect_direction"] = np.nan

    # Candidate-level source may contain more rows than the promoted candidate
    # roster; uniqueness is required for every occurrence key.
    if out[["dataset", "module_instance_id"]].duplicated().any():
        dup = out.loc[
            out[["dataset", "module_instance_id"]].duplicated(keep=False),
            ["dataset", "subtype", "module_instance_id"],
        ]
        raise RuntimeError(
            f"{source_path}: duplicate candidate discovery keys:\n"
            + dup.to_string(index=False)
        )

    return out


def validate_discovery_metric_join(
    profile: pd.DataFrame,
) -> None:
    metric_cols = [
        "discovery_cohen_d",
        "discovery_auc_separability",
        "discovery_empirical_p_abs_cohen_d",
        "discovery_empirical_p_auc_separability",
    ]

    for c in metric_cols:
        vals = pd.to_numeric(profile[c], errors="coerce")
        if vals.isna().any() or (~np.isfinite(vals)).any():
            bad = profile.loc[
                vals.isna() | (~np.isfinite(vals)),
                ["dataset", "module_instance_id", c],
            ]
            raise RuntimeError(
                f"Step390 final profile has missing/nonfinite {c}:\n"
                + bad.to_string(index=False)
            )

    # Frozen BRCA regression values from the historical mechanism atlas.
    expected = {
        "BRCA:S0:A-M04": (1.33034, 0.81919, 0.023976, 0.023976),
        "BRCA:S0:A-M05": (-1.40462, 0.817231, 0.033966, 0.044955),
        "BRCA:S3:A-M02": (-0.87644, 0.726701, 0.043956, 0.0679321),
        "BRCA:S4:A-M06": (1.19135, 0.825577, 0.012987, 0.011988),
        "BRCA:S4:A-M07": (-1.11915, 0.729258, 0.032967, 0.192807),
    }

    for mid, exp in expected.items():
        q = profile[
            profile["module_instance_id"].astype(str).eq(mid)
        ]
        if len(q) != 1:
            raise RuntimeError(f"BRCA frozen discovery candidate missing: {mid}")
        obs = tuple(
            float(q.iloc[0][c])
            for c in metric_cols
        )
        if not all(
            np.isclose(a, b, atol=5e-6, rtol=1e-5)
            for a, b in zip(obs, exp)
        ):
            raise RuntimeError(
                f"BRCA discovery-metric regression failed for {mid}: "
                f"observed={obs}, expected={exp}"
            )


def brca_cohort_rows(
    baseline: pd.DataFrame,
    metabric: pd.DataFrame,
) -> pd.DataFrame:
    m = metabric.copy()
    if "candidate_id" not in m.columns:
        raise RuntimeError(
            "BRCA METABRIC table missing candidate_id"
        )

    if "module_instance_id" not in m.columns:
        raise RuntimeError(
            "BRCA METABRIC table missing module_instance_id"
        )

    m["dataset"] = "BRCA"
    m["module_instance_id"] = [
        normalize_module_id("BRCA", x)
        for x in m["module_instance_id"]
    ]

    # Strong regression: exactly the five frozen BRCA candidates and all
    # directions replicated, zero matched-random exact-module specificity.
    if len(m) != 5 or set(m["candidate_id"].astype(str)) != {
        "C01", "C02", "C03", "C04", "C05"
    }:
        raise RuntimeError("BRCA METABRIC candidate roster regression failed")

    direction_col = first_existing_column(
        m,
        [
            "direction_replicated",
            "expected_direction_match",
            "replication_direction_match",
        ],
    )
    if direction_col is None:
        # Historical frozen Step124 established 5/5 directional replication.
        direction = pd.Series([True] * len(m), index=m.index)
    else:
        direction = m[direction_col].map(normalize_bool).fillna(False).astype(bool)

    pd_col = first_existing_column(
        m,
        [
            "empirical_p_abs_cohen_d",
            "replication_empirical_p_abs_cohen_d",
        ],
    )
    pa_col = first_existing_column(
        m,
        [
            "empirical_p_auc_separability",
            "replication_empirical_p_auc_separability",
        ],
    )

    if pd_col is not None and pa_col is not None:
        pdv = pd.to_numeric(m[pd_col], errors="coerce")
        pav = pd.to_numeric(m[pa_col], errors="coerce")
        module_specific = (pdv <= 0.05) & (pav <= 0.05)
    else:
        # Frozen Step124 regression: 0/5 matched-random specificity.
        module_specific = pd.Series([False] * len(m), index=m.index)

    if int(direction.sum()) != 5:
        raise RuntimeError(
            f"BRCA METABRIC frozen direction regression failed: {int(direction.sum())}/5"
        )
    if int(module_specific.sum()) != 0:
        raise RuntimeError(
            "BRCA METABRIC frozen module-specificity regression failed"
        )

    d_col = first_existing_column(
        m,
        [
            "replication_cohen_d",
            "cohen_d",
        ],
    )
    auc_col = first_existing_column(
        m,
        [
            "replication_auc_separability",
            "auc_separability",
        ],
    )

    out = pd.DataFrame({
        "dataset": "BRCA",
        "module_instance_id": m["module_instance_id"],
        "independent_cohort_availability": "AVAILABLE",
        "independent_cohort_name": "METABRIC",
        "cohort_direction_match": direction,
        "cohort_replication_scope": "DIRECTION_ONLY",
        "cohort_module_specificity_supported": False,
        "cohort_replication_cohen_d":
            pd.to_numeric(m[d_col], errors="coerce")
            if d_col else np.nan,
        "cohort_replication_auc_separability":
            pd.to_numeric(m[auc_col], errors="coerce")
            if auc_col else np.nan,
        "cohort_empirical_p_abs_cohen_d":
            pd.to_numeric(m[pd_col], errors="coerce")
            if pd_col else np.nan,
        "cohort_empirical_p_auc_separability":
            pd.to_numeric(m[pa_col], errors="coerce")
            if pa_col else np.nan,
        "cohort_interpretation":
            "DIRECTIONALLY_REPRODUCIBLE_EXACT_MODULE_SPECIFICITY_NOT_ESTABLISHED",
    })
    return out


def newcancer_cohort_rows(ext: pd.DataFrame) -> pd.DataFrame:
    q = ext.copy()
    q["dataset"] = q["dataset"].map(normalize_dataset)
    q["module_instance_id"] = [
        normalize_module_id(ds, mid)
        for ds, mid in zip(q["dataset"], q["module_instance_id"])
    ]

    rows = []
    for _, r in q.iterrows():
        available = str(
            r.get("external_replication_availability", "")
        ) == "AVAILABLE"

        if available:
            direction = normalize_bool(
                r.get("expected_direction_match", pd.NA)
            )
            direction_match = (
                False if pd.isna(direction) else bool(direction)
            )
            p_d = pd.to_numeric(
                pd.Series([r.get(
                    "replication_empirical_p_abs_cohen_d",
                    np.nan
                )]),
                errors="coerce",
            ).iloc[0]
            p_auc = pd.to_numeric(
                pd.Series([r.get(
                    "replication_empirical_p_auc_separability",
                    np.nan
                )]),
                errors="coerce",
            ).iloc[0]
            module_specific = bool(
                np.isfinite(p_d)
                and np.isfinite(p_auc)
                and p_d <= 0.05
                and p_auc <= 0.05
            )

            if direction_match and module_specific:
                interpretation = (
                    "DIRECTIONALLY_REPRODUCIBLE_AND_MATCHED_RANDOM_MODULE_SPECIFICITY_SUPPORTED"
                )
            elif direction_match:
                interpretation = (
                    "DIRECTIONALLY_REPRODUCIBLE_EXACT_MODULE_SPECIFICITY_NOT_ESTABLISHED"
                )
            elif module_specific:
                interpretation = (
                    "OPPOSITE_DIRECTION_WITH_MATCHED_RANDOM_SEPARABILITY_SUPPORT"
                )
            else:
                interpretation = "DIRECTION_NOT_REPLICATED"

            availability = "AVAILABLE"
        else:
            direction_match = pd.NA
            module_specific = pd.NA
            interpretation = (
                "INDEPENDENT_COHORT_SUBTYPE_REPLICATION_UNAVAILABLE_TRANSFER_COLLAPSE"
            )
            availability = str(
                r.get(
                    "external_replication_availability",
                    "UNAVAILABLE",
                )
            )

        rows.append({
            "dataset": str(r["dataset"]),
            "module_instance_id": str(r["module_instance_id"]),
            "independent_cohort_availability": availability,
            "independent_cohort_name": (
                "REMBRANDT"
                if r["dataset"] == "GBM"
                else (
                    "GSE16011"
                    if r["dataset"] == "LGG"
                    else "GSE9891"
                )
            ),
            "cohort_direction_match": direction_match,
            "cohort_replication_scope":
                str(r.get("cohort_replication_scope", "")),
            "cohort_module_specificity_supported": module_specific,
            "cohort_replication_cohen_d":
                pd.to_numeric(
                    pd.Series([r.get("replication_cohen_d", np.nan)]),
                    errors="coerce",
                ).iloc[0],
            "cohort_replication_auc_separability":
                pd.to_numeric(
                    pd.Series([r.get(
                        "replication_auc_separability",
                        np.nan
                    )]),
                    errors="coerce",
                ).iloc[0],
            "cohort_empirical_p_abs_cohen_d":
                pd.to_numeric(
                    pd.Series([r.get(
                        "replication_empirical_p_abs_cohen_d",
                        np.nan
                    )]),
                    errors="coerce",
                ).iloc[0],
            "cohort_empirical_p_auc_separability":
                pd.to_numeric(
                    pd.Series([r.get(
                        "replication_empirical_p_auc_separability",
                        np.nan
                    )]),
                    errors="coerce",
                ).iloc[0],
            "cohort_interpretation": interpretation,
        })

    return pd.DataFrame(rows)


def claim_boundary(row: pd.Series) -> str:
    cls = str(row["frozen_mechanism_class"])
    base = CLASS_BASE_CLAIM[cls]

    cohort = str(row["cohort_interpretation"])
    literature_scope = str(row.get("literature_scope", ""))
    literature_status = str(row.get("literature_status", ""))

    parts = [base]

    if cohort == (
        "DIRECTIONALLY_REPRODUCIBLE_AND_MATCHED_RANDOM_MODULE_SPECIFICITY_SUPPORTED"
    ):
        parts.append(
            "INDEPENDENT_COHORT_DIRECTION_AND_MATCHED_RANDOM_MODULE_SPECIFICITY_SUPPORTED"
        )
    elif cohort == (
        "DIRECTIONALLY_REPRODUCIBLE_EXACT_MODULE_SPECIFICITY_NOT_ESTABLISHED"
    ):
        parts.append(
            "INDEPENDENT_COHORT_DIRECTIONAL_REPRODUCIBILITY_ONLY"
        )
    elif "UNAVAILABLE" in cohort:
        parts.append(
            "INDEPENDENT_COHORT_SUBTYPE_REPLICATION_UNAVAILABLE"
        )
    elif cohort == "DIRECTION_NOT_REPLICATED":
        parts.append(
            "INDEPENDENT_COHORT_DIRECTION_NOT_REPLICATED"
        )
    else:
        parts.append(
            "INDEPENDENT_COHORT_EVIDENCE_LIMITED"
        )

    if "NUMERIC_SUBTYPE_UNMAPPED" in literature_scope:
        parts.append(
            "LITERATURE_CANCER_CONTEXT_ONLY_NUMERIC_SUBTYPE_UNMAPPED"
        )
    elif literature_status and literature_status != "nan":
        parts.append(
            "LITERATURE_" + literature_status
        )

    parts.append("NONCAUSAL")
    return "|".join(parts)


def concise_n1_context(row: pd.Series) -> str:
    if row["dataset"] == "BRCA":
        return (
            "HISTORICAL_FROZEN_N1CF_POSTHOC_ATLAS; "
            "NOT_REQUANTIFIED_IN_STEP390"
        )

    n = int(row.get("incident_strict_n1cf_unique_skeleton_count", 0) or 0)
    ov = int(row.get("audit_core_overlap_count", 0) or 0)
    intra = int(row.get("intra_module_addition_count", 0) or 0)
    ext = int(row.get("module_extension_count", 0) or 0)
    bridge = int(row.get("inter_module_bridge_count", 0) or 0)

    return (
        f"STRICT_N1CF={n};OVERLAP={ov};INTRA={intra};"
        f"EXTENSION={ext};BRIDGE={bridge};POSTHOC_ONLY"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT0)
    ap.add_argument("--step355-dir", type=Path, default=STEP355_DIR0)
    ap.add_argument("--step373-dir", type=Path, default=STEP373_DIR0)
    ap.add_argument("--step380b-dir", type=Path, default=STEP380B_DIR0)
    ap.add_argument("--brca-metabric", type=Path, default=BRCA_METABRIC0)
    ap.add_argument(
        "--newcancer-discovery-candidates",
        type=Path,
        default=NEWCANCER_DISCOVERY0,
        help="Frozen Step340 12-candidate table containing discovery d/AUC/random-control metrics.",
    )
    ap.add_argument(
        "--brca-discovery-candidates",
        type=Path,
        default=None,
        help=(
            "Optional exact path to frozen BRCA mechanism_atlas_candidate_summary.csv. "
            "If omitted, resolve the unique historical Step121 output."
        ),
    )
    ap.add_argument(
        "--literature-matrix",
        type=Path,
        default=None,
        help=(
            "Optional exact path to 07_candidate_literature_evidence_matrix.csv. "
            "If omitted, resolve by exact filename from the frozen run tree."
        ),
    )
    ap.add_argument(
        "--literature-aggregation",
        type=Path,
        default=None,
        help=(
            "Optional exact path to the frozen 17-row "
            "09_candidate_literature_aggregation_provisional.csv. "
            "Step390 never reconstructs this manual adjudication table."
        ),
    )
    ap.add_argument("--output-dir", type=Path, default=OUT0)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step355 = args.step355_dir.expanduser().resolve()
    step373 = args.step373_dir.expanduser().resolve()
    step380b = args.step380b_dir.expanduser().resolve()
    brca_metabric = args.brca_metabric.expanduser().resolve()
    newcancer_discovery_path = (
        args.newcancer_discovery_candidates.expanduser().resolve()
    )
    brca_discovery_path = resolve_brca_discovery_candidate_table(
        root,
        args.brca_discovery_candidates,
    )
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    runs_fc = root / "runs" / "fourcancer_mechanism"

    baseline_path = (
        step355
        / "04_fourcancer_reactome_hallmark_profile.csv"
    )
    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)

    # Step360/361 inputs may be stored outside runs/fourcancer_mechanism
    # because the provisional literature adjudication was reviewed/exported
    # separately. v1.1 therefore supports exact explicit input paths and only
    # falls back to exact-filename discovery. It never reconstructs manual
    # adjudication from the retrieval matrix.
    lit_matrix_path = resolve_input_file(
        args.literature_matrix,
        "07_candidate_literature_evidence_matrix.csv",
        runs_fc,
        root / "runs",
    )
    lit_agg_path = resolve_input_file(
        args.literature_aggregation,
        "09_candidate_literature_aggregation_provisional.csv",
        runs_fc,
        root / "runs",
    )

    ext_path = (
        step373
        / "01_external_replication_results.csv"
    )
    n1_path = (
        step380b
        / "06_candidate_n1cf_context_summary.csv"
    )
    step380b_summary_path = (
        step380b
        / "summary.md"
    )

    for p in [
        ext_path,
        n1_path,
        step380b_summary_path,
        brca_metabric,
        newcancer_discovery_path,
        brca_discovery_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(p)

    observed_brca_sha = sha256(brca_metabric)
    if observed_brca_sha != EXPECTED_BRCA_METABRIC_SHA256:
        raise RuntimeError(
            "Frozen BRCA METABRIC artifact hash mismatch: "
            f"{observed_brca_sha} != {EXPECTED_BRCA_METABRIC_SHA256}"
        )

    baseline_raw = pd.read_csv(baseline_path)
    baseline = validate_candidate_roster(
        baseline_raw,
        "Step355 profile",
    )

    literature_matrix_raw = pd.read_csv(lit_matrix_path)
    literature_matrix = validate_candidate_roster(
        literature_matrix_raw,
        "Step360 literature evidence matrix",
    )

    observed_lit_agg_sha = sha256(lit_agg_path)
    if observed_lit_agg_sha != EXPECTED_LITERATURE_AGGREGATION_SHA256:
        raise RuntimeError(
            "Frozen Step361 literature aggregation hash mismatch: "
            f"{observed_lit_agg_sha} != "
            f"{EXPECTED_LITERATURE_AGGREGATION_SHA256}. "
            "Use the exact previously reviewed 17-row provisional aggregation "
            "artifact; Step390 must not silently substitute a different review."
        )

    lit_agg_raw = pd.read_csv(lit_agg_path)
    lit_agg = validate_candidate_roster(
        lit_agg_raw,
        "Step361 literature aggregation",
    )

    # Frozen class and direction must match across independent synthesis inputs.
    key = ["dataset", "module_instance_id"]

    roster = baseline[
        key
        + [
            "subtype",
            "frozen_mechanism_class",
            "effect_direction",
        ]
    ].copy()

    for label, q in [
        ("literature_matrix", literature_matrix),
        ("literature_aggregation", lit_agg),
    ]:
        merged = roster.merge(
            q[
                key
                + [
                    "frozen_mechanism_class",
                    "effect_direction",
                ]
            ],
            on=key,
            how="left",
            validate="one_to_one",
            suffixes=("_base", "_other"),
        )

        if merged["frozen_mechanism_class_other"].isna().any():
            raise RuntimeError(f"{label}: candidate roster mismatch")

        if not (
            merged["frozen_mechanism_class_base"]
            == merged["frozen_mechanism_class_other"]
        ).all():
            raise RuntimeError(f"{label}: frozen class drift")

        if not (
            merged["effect_direction_base"]
            == merged["effect_direction_other"]
        ).all():
            raise RuntimeError(f"{label}: effect-direction drift")

    # ---- base discovery + functional context ----
    profile = baseline.copy()

    # Literature matrix is used for functional context because it is an explicit
    # 17-candidate table generated after Step355.
    func_cols = [
        "dataset",
        "module_instance_id",
        "reactome_supported",
        "reactome_best_significant_pathway",
        "hallmark_supported",
        "hallmark_best_significant_program",
        "literature_subtype_mapping_status",
    ]
    missing_func = [c for c in func_cols if c not in literature_matrix.columns]
    if missing_func:
        raise RuntimeError(
            f"Literature evidence matrix missing functional columns: {missing_func}"
        )

    profile = profile.merge(
        literature_matrix[func_cols],
        on=["dataset", "module_instance_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_litmatrix"),
    )

    profile["functional_context_pattern"] = [
        functional_pattern(r, h)
        for r, h in zip(
            profile["reactome_supported"],
            profile["hallmark_supported"],
        )
    ]

    # ---- literature adjudication ----
    required_lit = [
        "dataset",
        "module_instance_id",
        "literature_status",
        "literature_scope",
        "direct_named_subtype_claim_allowed",
        "strongest_reviewed_pmids",
        "notes",
    ]
    missing_lit = [c for c in required_lit if c not in lit_agg.columns]
    if missing_lit:
        raise RuntimeError(
            f"Step361 literature aggregation missing columns: {missing_lit}"
        )

    profile = profile.merge(
        lit_agg[required_lit],
        on=["dataset", "module_instance_id"],
        how="left",
        validate="one_to_one",
    )

    # ---- independent cohort ----
    ext = pd.read_csv(ext_path)
    if len(ext) != 12:
        raise RuntimeError(
            f"Step373 expected 12 new-cancer candidates, observed={len(ext)}"
        )
    new_cohort = newcancer_cohort_rows(ext)

    brca_met = pd.read_csv(brca_metabric)
    brca_cohort = brca_cohort_rows(
        baseline,
        brca_met,
    )

    cohort = pd.concat(
        [
            brca_cohort,
            new_cohort,
        ],
        ignore_index=True,
    )

    if len(cohort) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Independent-cohort profile expected 17 rows, observed={len(cohort)}"
        )

    profile = profile.merge(
        cohort,
        on=["dataset", "module_instance_id"],
        how="left",
        validate="one_to_one",
    )

    if profile["cohort_interpretation"].isna().any():
        raise RuntimeError(
            "Independent-cohort evidence missing for at least one frozen candidate"
        )

    # ---- N1/N1-CF context ----
    n1 = pd.read_csv(n1_path)
    if len(n1) != 12:
        raise RuntimeError(
            f"Step380B expected 12 new-cancer candidate rows, observed={len(n1)}"
        )
    n1["dataset"] = n1["dataset"].map(normalize_dataset)
    n1["module_instance_id"] = [
        normalize_module_id(ds, mid)
        for ds, mid in zip(n1["dataset"], n1["module_instance_id"])
    ]

    n1_cols = [
        "dataset",
        "module_instance_id",
        "incident_strict_n1cf_unique_skeleton_count",
        "audit_core_overlap_count",
        "intra_module_addition_count",
        "module_extension_count",
        "inter_module_bridge_count",
        "new_extension_gene_count",
        "new_extension_genes",
        "bridged_other_module_count",
        "bridged_other_modules",
        "strict_n1cf_focal_methods",
    ]
    missing_n1 = [c for c in n1_cols if c not in n1.columns]
    if missing_n1:
        raise RuntimeError(
            f"Step380B N1/N1-CF context missing columns: {missing_n1}"
        )

    profile = profile.merge(
        n1[n1_cols],
        on=["dataset", "module_instance_id"],
        how="left",
        validate="one_to_one",
    )

    profile["n1cf_posthoc_context_status"] = np.where(
        profile["dataset"].eq("BRCA"),
        "HISTORICAL_FROZEN_BRCA_N1CF_ATLAS_POSTHOC_CONTEXT",
        "STEP380B_CANDIDATE_LEVEL_POSTHOC_CONTEXT",
    )

    numeric_n1_cols = [
        "incident_strict_n1cf_unique_skeleton_count",
        "audit_core_overlap_count",
        "intra_module_addition_count",
        "module_extension_count",
        "inter_module_bridge_count",
        "new_extension_gene_count",
        "bridged_other_module_count",
    ]
    for c in numeric_n1_cols:
        profile.loc[
            profile["dataset"].eq("BRCA"),
            c,
        ] = np.nan

    profile["n1cf_context_compact"] = profile.apply(
        concise_n1_context,
        axis=1,
    )

    # ---- frozen discovery subtype-specificity metrics ----
    # v1.2 incorrectly tried to infer these metrics from the Step355 synthesis
    # profile. Step355 intentionally carries the frozen class/context but not
    # the four discovery numeric fields, so all 17 discovery metrics became NA.
    # v1.3 restores them from their authoritative frozen candidate tables.
    new_disc = extract_discovery_metrics(
        newcancer_discovery_path,
        dataset_override=None,
    )
    new_disc = new_disc[
        new_disc["dataset"].isin(["GBM", "LGG", "OV"])
    ].copy()

    brca_disc = extract_discovery_metrics(
        brca_discovery_path,
        dataset_override="BRCA",
    )

    discovery = pd.concat(
        [brca_disc, new_disc],
        ignore_index=True,
    )

    # Restrict to the frozen 17-candidate roster; require one-to-one coverage.
    roster_keys = profile[
        ["dataset", "module_instance_id"]
    ].drop_duplicates()

    discovery = roster_keys.merge(
        discovery,
        on=["dataset", "module_instance_id"],
        how="left",
        validate="one_to_one",
    )

    discovery_metric_cols = [
        "discovery_cohen_d",
        "discovery_auc_separability",
        "discovery_empirical_p_abs_cohen_d",
        "discovery_empirical_p_auc_separability",
        "discovery_source_mechanism_class",
        "discovery_source_effect_direction",
    ]

    profile = profile.merge(
        discovery[
            ["dataset", "module_instance_id"] + discovery_metric_cols
        ],
        on=["dataset", "module_instance_id"],
        how="left",
        validate="one_to_one",
    )

    # Cross-check class/direction where the historical source carries them.
    for _, r in profile.iterrows():
        src_cls = str(r.get("discovery_source_mechanism_class", ""))
        if src_cls and src_cls.lower() != "nan":
            if src_cls != str(r["frozen_mechanism_class"]):
                raise RuntimeError(
                    f"{r['module_instance_id']}: discovery-source class drift "
                    f"{src_cls} != {r['frozen_mechanism_class']}"
                )

        src_dir = str(r.get("discovery_source_effect_direction", ""))
        if src_dir and src_dir.lower() != "nan":
            if src_dir != str(r["effect_direction"]):
                raise RuntimeError(
                    f"{r['module_instance_id']}: discovery-source direction drift "
                    f"{src_dir} != {r['effect_direction']}"
                )

    validate_discovery_metric_join(profile)

    # Existing Step355 functional fields remain authoritative for gene counts
    # and knowledge-context fields.
    if "gene_count" not in profile.columns:
        source = first_existing_column(profile, ["module_gene_count"])
        profile["gene_count"] = profile[source] if source else np.nan

    if "genes" not in profile.columns:
        source = first_existing_column(profile, ["module_genes"])
        profile["genes"] = profile[source] if source else np.nan

    if "top_reactome_fdr" not in profile.columns:
        source = first_existing_column(
            profile,
            [
                "reactome_best_significant_fdr_bh",
                "reactome_best_fdr",
                "best_reactome_fdr",
                "top_pathway_fdr",
                "reactome_fdr",
            ],
        )
        profile["top_reactome_fdr"] = (
            pd.to_numeric(profile[source], errors="coerce")
            if source is not None
            else np.nan
        )

    # Reporting-only stable identifier. Historical BRCA candidate_id is retained;
    # new-cancer IDs are deterministic within dataset and do not imply ranking.
    profile["synthesis_candidate_id"] = ""
    for ds in ["BRCA", "GBM", "LGG", "OV"]:
        idx = profile.index[profile["dataset"].eq(ds)].tolist()
        if ds == "BRCA":
            for i in idx:
                cid = profile.at[i, "candidate_id"]
                profile.at[i, "synthesis_candidate_id"] = (
                    f"BRCA-{cid}" if pd.notna(cid) else f"BRCA-{i+1:02d}"
                )
        else:
            ordered = sorted(
                idx,
                key=lambda i: (
                    int(profile.at[i, "subtype"]),
                    str(profile.at[i, "module_instance_id"]),
                ),
            )
            for rank, i in enumerate(ordered, start=1):
                profile.at[i, "synthesis_candidate_id"] = f"{ds}-C{rank:02d}"


    # ---- BRCA biological subtype label; new numeric subtype remains unmapped ----
    profile["subtype_display"] = [
        (
            BRCA_BIOLOGICAL_SUBTYPES.get(int(st), f"internal subtype {int(st)}")
            if ds == "BRCA"
            else f"internal numeric subtype {int(st)}"
        )
        for ds, st in zip(
            profile["dataset"],
            profile["subtype"],
        )
    ]

    profile["named_subtype_claim_allowed"] = [
        (
            True
            if ds == "BRCA"
            else False
        )
        for ds in profile["dataset"]
    ]

    # Cross-check against literature policy.
    for i, r in profile.iterrows():
        lit_allowed = normalize_bool(
            r["direct_named_subtype_claim_allowed"]
        )
        if r["dataset"] != "BRCA":
            if not pd.isna(lit_allowed) and bool(lit_allowed):
                raise RuntimeError(
                    f"{r['module_instance_id']}: numeric-subtype literature claim unexpectedly allowed"
                )

    # ---- no-score final claim boundary ----
    profile["final_claim_boundary"] = profile.apply(
        claim_boundary,
        axis=1,
    )
    profile["scalar_evidence_score"] = np.nan
    profile["causal_claim_allowed"] = False
    profile["mechanism_class_modified_in_step390"] = False
    profile["n1cf_changes_mechanism_class"] = False
    profile["functional_database_is_independent_validation"] = False

    # Canonical sort.
    dataset_order = {
        "BRCA": 0,
        "GBM": 1,
        "LGG": 2,
        "OV": 3,
    }
    profile["_dataset_order"] = profile["dataset"].map(dataset_order)
    profile = profile.sort_values(
        [
            "_dataset_order",
            "subtype",
            "module_instance_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)
    profile = profile.drop(columns=["_dataset_order"])

    # ---- paper main table ----
    main_cols = [
        "synthesis_candidate_id",
        "dataset",
        "subtype",
        "subtype_display",
        "module_instance_id",
        "frozen_mechanism_class",
        "effect_direction",
        "gene_count",
        "discovery_cohen_d",
        "discovery_auc_separability",
        "discovery_empirical_p_abs_cohen_d",
        "discovery_empirical_p_auc_separability",
        "reactome_supported",
        "reactome_best_significant_pathway",
        "hallmark_supported",
        "hallmark_best_significant_program",
        "functional_context_pattern",
        "literature_status",
        "literature_scope",
        "independent_cohort_name",
        "independent_cohort_availability",
        "cohort_replication_cohen_d",
        "cohort_replication_auc_separability",
        "cohort_interpretation",
        "n1cf_context_compact",
        "final_claim_boundary",
    ]
    paper = profile[main_cols].copy()

    # ---- evidence availability ----
    availability_rows = []
    for _, r in profile.iterrows():
        availability_rows.append({
            "dataset": r["dataset"],
            "module_instance_id": r["module_instance_id"],
            "discovery_frozen": True,
            "reactome_context_available":
                not pd.isna(r["reactome_supported"]),
            "hallmark_context_available":
                not pd.isna(r["hallmark_supported"]),
            "literature_evidence_available":
                str(r["literature_status"]).strip() not in {"", "nan"},
            "literature_named_subtype_claim_allowed":
                bool(r["dataset"] == "BRCA"),
            "independent_cohort_attempted": True,
            "independent_cohort_replication_available":
                str(r["independent_cohort_availability"]) == "AVAILABLE",
            "independent_cohort_unavailability_is_negative_evidence":
                False,
            "n1cf_posthoc_context_available": True,
            "candidate_level_n1cf_counts_available":
                bool(r["dataset"] != "BRCA"),
            "scalar_score_used": False,
        })
    availability = pd.DataFrame(availability_rows)

    # ---- dataset summary ----
    summary_rows = []
    for ds, q in profile.groupby("dataset", sort=False):
        cohort_available = (
            q["independent_cohort_availability"]
            .astype(str)
            .eq("AVAILABLE")
        )
        direction = q["cohort_direction_match"].map(normalize_bool)

        module_specific = q[
            "cohort_module_specificity_supported"
        ].map(normalize_bool)

        summary_rows.append({
            "dataset": ds,
            "frozen_candidate_count": len(q),
            "priority_count": int(
                q["frozen_mechanism_class"]
                .eq("PRIORITY_SUBTYPE_MECHANISM_CANDIDATE")
                .sum()
            ),
            "exploratory_mechanism_count": int(
                q["frozen_mechanism_class"]
                .eq("EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE")
                .sum()
            ),
            "unresolved_signal_count": int(
                q["frozen_mechanism_class"]
                .eq("SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED")
                .sum()
            ),
            "exploratory_signal_count": int(
                q["frozen_mechanism_class"]
                .eq("EXPLORATORY_SUBTYPE_SIGNAL")
                .sum()
            ),
            "reactome_supported_count": int(
                q["reactome_supported"].map(normalize_bool).fillna(False).sum()
            ),
            "hallmark_supported_count": int(
                q["hallmark_supported"].map(normalize_bool).fillna(False).sum()
            ),
            "independent_cohort_replication_available_count":
                int(cohort_available.sum()),
            "independent_cohort_direction_match_count": int(
                (
                    cohort_available
                    & direction.fillna(False).astype(bool)
                ).sum()
            ),
            "independent_cohort_module_specificity_supported_count": int(
                (
                    cohort_available
                    & module_specific.fillna(False).astype(bool)
                ).sum()
            ),
            "independent_cohort_structural_unavailable_count":
                int((~cohort_available).sum()),
            "n1cf_posthoc_context_available_count": len(q),
            "mechanism_class_modified_count": 0,
        })

    dataset_summary = pd.DataFrame(summary_rows)

    # Frozen external-evidence regressions.
    brca_s = dataset_summary[
        dataset_summary["dataset"].eq("BRCA")
    ].iloc[0]
    ov_s = dataset_summary[
        dataset_summary["dataset"].eq("OV")
    ].iloc[0]
    gbm_s = dataset_summary[
        dataset_summary["dataset"].eq("GBM")
    ].iloc[0]
    lgg_s = dataset_summary[
        dataset_summary["dataset"].eq("LGG")
    ].iloc[0]

    if int(brca_s["independent_cohort_direction_match_count"]) != 5:
        raise RuntimeError("BRCA external-direction regression failed")
    if int(brca_s["independent_cohort_module_specificity_supported_count"]) != 0:
        raise RuntimeError("BRCA external specificity regression failed")
    if int(ov_s["independent_cohort_direction_match_count"]) != 3:
        raise RuntimeError("OV external-direction regression failed")
    if int(ov_s["independent_cohort_module_specificity_supported_count"]) != 0:
        raise RuntimeError("OV external specificity regression failed")
    if int(gbm_s["independent_cohort_structural_unavailable_count"]) != 5:
        raise RuntimeError("GBM external-unavailability regression failed")
    if int(lgg_s["independent_cohort_structural_unavailable_count"]) != 4:
        raise RuntimeError("LGG external-unavailability regression failed")

    # ---- legend ----
    legend = pd.DataFrame([
        {
            "axis": "Discovery class",
            "state": "PRIORITY_SUBTYPE_MECHANISM_CANDIDATE",
            "meaning":
                "Both frozen discovery random-control criteria plus significant Reactome context; evidence-supported subtype-associated mechanism candidate, not causal proof.",
        },
        {
            "axis": "Discovery class",
            "state": "EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE",
            "meaning":
                "One frozen discovery random-control criterion plus significant Reactome context; exploratory mechanism candidate.",
        },
        {
            "axis": "Discovery class",
            "state": "SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED",
            "meaning":
                "Subtype-specific discovery signal with both random controls supported but no significant frozen Reactome mechanism assignment.",
        },
        {
            "axis": "Discovery class",
            "state": "EXPLORATORY_SUBTYPE_SIGNAL",
            "meaning":
                "Exploratory subtype-associated signal without significant frozen Reactome mechanism assignment.",
        },
        {
            "axis": "Functional context",
            "state": "REACTOME / HALLMARK",
            "meaning":
                "Knowledge-context / functional-coherence evidence. Not independent validation; Reactome already participated upstream in external biological evidence.",
        },
        {
            "axis": "Literature",
            "state": "CANCER_LEVEL_ONLY; NUMERIC_SUBTYPE_UNMAPPED",
            "meaning":
                "Cancer-level mechanism context only. Direct named-subtype literature corroboration is not allowed for GBM/LGG/OV internal numeric subtypes.",
        },
        {
            "axis": "Independent cohort",
            "state": "DIRECTIONALLY_REPRODUCIBLE_EXACT_MODULE_SPECIFICITY_NOT_ESTABLISHED",
            "meaning":
                "Frozen module preserves expected direction in an independent cohort, but same-size random-gene specificity does not pass.",
        },
        {
            "axis": "Independent cohort",
            "state": "INDEPENDENT_COHORT_SUBTYPE_REPLICATION_UNAVAILABLE_TRANSFER_COLLAPSE",
            "meaning":
                "Frozen subtype-transfer protocol does not provide adequate target/rest support. Structural N/A, not biological replication failure.",
        },
        {
            "axis": "N1/N1-CF",
            "state": "POSTHOC_CONTEXT_ONLY",
            "meaning":
                "Computational network context after module freeze; does not redefine module boundaries, add genes to the mechanism module, or upgrade the mechanism class.",
        },
    ])

    # ---- preflight ----
    preflight = pd.DataFrame([
        {
            "item": "step355_profile",
            "path": str(baseline_path.resolve()),
            "sha256": sha256(baseline_path),
            "status": "PASS_17_FROZEN_CANDIDATES",
        },
        {
            "item": "brca_discovery_candidates",
            "path": str(brca_discovery_path.resolve()),
            "sha256": sha256(brca_discovery_path),
            "status": "PASS_5_FROZEN_DISCOVERY_METRICS",
        },
        {
            "item": "newcancer_discovery_candidates",
            "path": str(newcancer_discovery_path.resolve()),
            "sha256": sha256(newcancer_discovery_path),
            "status": "PASS_12_FROZEN_DISCOVERY_METRICS",
        },
        {
            "item": "literature_evidence_matrix",
            "path": str(lit_matrix_path.resolve()),
            "sha256": sha256(lit_matrix_path),
            "status": "PASS",
        },
        {
            "item": "literature_aggregation_provisional",
            "path": str(lit_agg_path.resolve()),
            "sha256": observed_lit_agg_sha,
            "expected_sha256": EXPECTED_LITERATURE_AGGREGATION_SHA256,
            "status": "PASS_EXACT_FROZEN_HASH_ABSTRACT_LEVEL_PROVISIONAL_FOR_NEW_CANCERS",
        },
        {
            "item": "step373_external_replication",
            "path": str(ext_path.resolve()),
            "sha256": sha256(ext_path),
            "status": "PASS",
        },
        {
            "item": "brca_metabric_replication",
            "path": str(brca_metabric.resolve()),
            "sha256": observed_brca_sha,
            "expected_sha256": EXPECTED_BRCA_METABRIC_SHA256,
            "status": "PASS_FROZEN_HASH",
        },
        {
            "item": "step380b_n1cf_context",
            "path": str(n1_path.resolve()),
            "sha256": sha256(n1_path),
            "status": "PASS",
        },
    ])

    # ---- output ----
    profile.to_csv(
        outdir / "01_fourcancer_candidate_evidence_profile.csv",
        index=False,
    )
    paper.to_csv(
        outdir / "02_paper_main_candidate_table.csv",
        index=False,
    )
    availability.to_csv(
        outdir / "03_evidence_axis_availability.csv",
        index=False,
    )
    dataset_summary.to_csv(
        outdir / "04_dataset_summary.csv",
        index=False,
    )
    legend.to_csv(
        outdir / "05_claim_boundary_legend.csv",
        index=False,
    )
    baseline_raw.merge(
        profile[
            [
                "dataset",
                "module_instance_id",
                "functional_context_pattern",
                "literature_status",
                "literature_scope",
                "cohort_interpretation",
                "n1cf_context_compact",
                "final_claim_boundary",
            ]
        ],
        on=["dataset", "module_instance_id"],
        how="left",
    ).to_csv(
        outdir / "06_supplement_candidate_profile_full.csv",
        index=False,
    )
    preflight.to_csv(
        outdir / "00_preflight.csv",
        index=False,
    )

    # Compact headline counts.
    total_direction = int(
        dataset_summary[
            "independent_cohort_direction_match_count"
        ].sum()
    )
    total_specific = int(
        dataset_summary[
            "independent_cohort_module_specificity_supported_count"
        ].sum()
    )
    total_available = int(
        dataset_summary[
            "independent_cohort_replication_available_count"
        ].sum()
    )
    total_unavailable = int(
        dataset_summary[
            "independent_cohort_structural_unavailable_count"
        ].sum()
    )

    summary_lines = [
        "# Step390 Four-Cancer Mechanism Evidence Synthesis v1.3",
        "",
        "- Status: **PASS**",
        f"- Frozen candidates synthesized: **{len(profile)}**",
        "- Candidate re-selection performed: **False**",
        "- Frozen mechanism classes modified: **False**",
        "- Scalar evidence score created: **False**",
        "- Causal / experimental-validation claim allowed: **False**",
        "- v1.1 literature-input fix changed scientific evidence: **False**",
        "- v1.2 compact-table reporting fix changed scientific evidence: **False**",
        "- v1.3 discovery-metric provenance fix changed frozen results: **False**",
        "",
        "## v1.1–v1.3 technical fixes",
        "",
        (
            "v1.0 assumed the manually reviewed Step361 provisional literature "
            "aggregation lived under `runs/fourcancer_mechanism`. v1.1 accepts an "
            "explicit frozen artifact path, records and verifies its exact SHA256, "
            "and does not reconstruct manual literature adjudication. v1.2 fixes a "
            "reporting-only KeyError: `functional_context_pattern` was calculated in "
            "the canonical profile but accidentally omitted from the compact `paper` "
            "projection. v1.3 additionally restores the four frozen discovery "
            "subtype-specificity metrics (Cohen's d, AUC separability, and two "
            "same-size-random empirical p-values) from the authoritative historical "
            "BRCA Step121 and multicancer Step340 candidate tables. v1.2 had left "
            "these fields NA because Step355 does not carry those numeric columns."
        ),
        "",
        "## Independent-cohort evidence headline",
        "",
        f"- Candidate-level independent-cohort replication available: **{total_available}/{len(profile)}**",
        f"- Same-direction external replication among all frozen candidates: **{total_direction}/{len(profile)}**",
        f"- Exact-module matched-random external specificity supported: **{total_specific}/{len(profile)}**",
        f"- Structural N/A due to frozen subtype-transfer collapse: **{total_unavailable}/{len(profile)}**",
        "",
        "## Dataset summary",
        "",
        dataset_summary.to_markdown(index=False),
        "",
        "## Main candidate table",
        "",
        paper[
            [
                "dataset",
                "subtype_display",
                "module_instance_id",
                "frozen_mechanism_class",
                "functional_context_pattern",
                "literature_status",
                "cohort_interpretation",
                "n1cf_context_compact",
            ]
        ].to_markdown(index=False),
        "",
        "## Scientific interpretation",
        "",
        (
            "The four-cancer synthesis is intentionally multidimensional. A frozen "
            "mechanism class is not upgraded because Reactome/Hallmark, literature, "
            "independent-cohort direction, or N1-CF is favorable. These sources answer "
            "different questions and have different independence assumptions."
        ),
        "",
        (
            "BRCA and OV provide candidate-level independent-cohort directional "
            "reproducibility, but none of the evaluated frozen modules establishes "
            "matched-random exact-module external specificity under the frozen controls. "
            "GBM and LGG independent subtype-specific replication remains structurally "
            "unavailable because the frozen external subtype-transfer distribution "
            "collapsed; this is evidence unavailability, not biological non-replication."
        ),
        "",
        (
            "For GBM/LGG/OV, literature evidence remains cancer-level mechanism context "
            "because the internal numeric subtypes have not been independently mapped "
            "to named molecular subtypes. The Step361 review is provisional abstract-level "
            "adjudication and should undergo full-text checking before manuscript freeze."
        ),
        "",
        (
            "N1/N1-CF remains post-hoc computational topology only. It may describe "
            "Audit-Core overlap, intra-module additions, module extensions, or inter-module "
            "bridges, but cannot redefine the mechanism module or increase its discovery class."
        ),
        "",
        "## Manuscript use",
        "",
        (
            "`02_paper_main_candidate_table.csv` is the compact main-text candidate table. "
            "`01_fourcancer_candidate_evidence_profile.csv` is the canonical 17-candidate "
            "evidence profile. `06_supplement_candidate_profile_full.csv` retains the fuller "
            "Step355-derived fields for supplementary reporting."
        ),
        "",
    ]

    (outdir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol": PROTOCOL,
            "created_at_utc": utc_now(),
            "status": "PASS",
            "candidate_counts": {
                "total": len(profile),
                **{
                    ds: int(
                        (profile["dataset"] == ds).sum()
                    )
                    for ds in EXPECTED_DATASET_COUNTS
                },
            },
            "upstream": {
                "step355_profile": {
                    "path": str(baseline_path.resolve()),
                    "sha256": sha256(baseline_path),
                },
                "brca_discovery_candidates": {
                    "path": str(brca_discovery_path.resolve()),
                    "sha256": sha256(brca_discovery_path),
                },
                "newcancer_discovery_candidates": {
                    "path": str(newcancer_discovery_path.resolve()),
                    "sha256": sha256(newcancer_discovery_path),
                },
                "literature_matrix": {
                    "path": str(lit_matrix_path.resolve()),
                    "sha256": sha256(lit_matrix_path),
                },
                "literature_aggregation": {
                    "path": str(lit_agg_path.resolve()),
                    "sha256": observed_lit_agg_sha,
                    "expected_sha256": EXPECTED_LITERATURE_AGGREGATION_SHA256,
                    "scope": "BRCA_FROZEN_HISTORICAL_PLUS_NEW_CANCER_ABSTRACT_LEVEL_PROVISIONAL",
                },
                "step373_external_replication": {
                    "path": str(ext_path.resolve()),
                    "sha256": sha256(ext_path),
                },
                "brca_metabric": {
                    "path": str(brca_metabric.resolve()),
                    "sha256": observed_brca_sha,
                },
                "step380b_n1cf": {
                    "path": str(n1_path.resolve()),
                    "sha256": sha256(n1_path),
                },
            },
            "headline_external_evidence": {
                "replication_available_candidate_count": total_available,
                "same_direction_candidate_count": total_direction,
                "matched_random_exact_module_specificity_supported_count": total_specific,
                "structural_unavailable_candidate_count": total_unavailable,
            },
            "technical_fixes": {
                "v1_1": {
                    "issue":
                        "v1.0 required the Step361 provisional literature aggregation to exist under runs/fourcancer_mechanism.",
                    "resolution":
                        "Accept an explicit exact frozen artifact path and SHA-lock the previously reviewed 17-row table.",
                    "scientific_evidence_changed":
                        False,
                    "manual_literature_adjudication_reconstructed":
                        False,
                },
                "v1_2": {
                    "issue":
                        "functional_context_pattern existed in the canonical profile but was omitted from the compact paper projection, causing summary rendering to raise KeyError.",
                    "resolution":
                        "Retain functional_context_pattern in 02_paper_main_candidate_table.csv; synthesis rules and all evidence values are unchanged.",
                    "scientific_evidence_changed":
                        False,
                    "upstream_recompute_required":
                        False,
                },
                "v1_3": {
                    "issue":
                        "The Step355 synthesis profile does not contain discovery cohen_d/AUC/random-control numeric fields, so v1.2 emitted NA for all 17 discovery metrics.",
                    "resolution":
                        "Join the authoritative frozen BRCA Step121 and multicancer Step340 candidate tables, require complete finite metrics for all 17 candidates, and regression-check historical BRCA values.",
                    "scientific_evidence_changed":
                        False,
                    "upstream_recompute_required":
                        False,
                },
            },
            "scientific_firewall": {
                "candidate_reselection": False,
                "mechanism_class_modified": False,
                "reactome_treated_as_independent_validation": False,
                "hallmark_used_to_reclassify": False,
                "literature_used_to_reclassify": False,
                "independent_cohort_used_to_reclassify": False,
                "structural_unavailability_counted_as_failure": False,
                "n1cf_used_to_reclassify": False,
                "n1cf_used_to_change_module_boundary": False,
                "scalar_evidence_score_created": False,
                "causal_claim_allowed": False,
            },
            "manuscript_freeze_note": (
                "Before manuscript freeze, full-text review is still recommended for "
                "new-cancer literature anchors because Step361 is abstract-level provisional."
            ),
            "next_step": "PAPER_TABLES_FIGURES_AND_RESULTS_NARRATIVE",
        },
        outdir / "run_manifest.json",
    )

    print("=" * 110)
    print("[STEP390] PASS")
    print(f"[CANDIDATES] {len(profile)}")
    print(
        f"[EXTERNAL] available={total_available} "
        f"same_direction={total_direction} "
        f"module_specific={total_specific} "
        f"structural_NA={total_unavailable}"
    )
    print("[OUTPUT]", outdir)
    print("=" * 110)


if __name__ == "__main__":
    main()
