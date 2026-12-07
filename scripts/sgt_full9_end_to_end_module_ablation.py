#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


from eaaf_release_paths import project_root

ROOT = project_root()
RUN = (
    ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / "SGT_DREAM4_FULL_seed20260811"
)
MULTISEED = RUN / "multiseed_expanded9_full9_v2_1"

OUT_DEFAULT = (
    RUN
    / "93_end_to_end_ablation"
    / "full9_multiseed_module_ablation_v1_2"
)

STEP15 = ROOT / "scripts/frozen/graph_context_audit.py"
EXPECTED_STEP15_SHA256 = (
    "ee11ecc3a7af7e4ddc537f99d29b02bc977d07015efb3ff143971d3282988261"
)

EXTERNAL = (
    RUN
    / "03_synthetic_external_knowledge"
    / "synthetic_pair_external_evidence.parquet"
)
EXPECTED_EXTERNAL_SHA256 = (
    "0eba6f5d424438d7a611394242593ca51447f6eaf55eb7444b35964894980336"
)

GENES_NPY = RUN / "00_data/assets/global/gene_names.npy"
EXPECTED_GENES_SHA256 = (
    "b853e37d6f6dec75129a9284006d6615bfee2665b91fec6eb83ca0cb3152c0d9"
)

TRUTH = RUN / "90_ground_truth_private/truth_pair_universe.parquet"

FROZEN_POLICY = (
    RUN
    / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
)
EXPECTED_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)

GATE_ABLATION_ROOT = (
    RUN
    / "92_ablation"
    / "full9_multiseed_primary_gate_ablation_v1_1"
)

SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
HOLDOUTS = [1, 2, 3, 4]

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
}

METHODS = sorted(METHOD_FAMILY)

POSITIVE_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
}

ALLOWED_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
    "OUT_OF_AUDIT_UNIVERSE",
    "AUDIT_FAILED",
}

PRIMARY_TIERS = {
    "A_MULTILAYER_STRONG",
    "B_MULTILAYER_SUPPORTED",
}

VARIANTS = [
    "candidate_only",
    "native_only",
    "context_only",
    "external_only",
    "wo_native",
    "wo_context",
    "wo_external",
    "full",
]

DISPLAY = {
    "candidate_only": "Candidate only",
    "native_only": "Native only",
    "context_only": "Context only",
    "external_only": "External only",
    "wo_native": "w/o Native",
    "wo_context": "w/o Context",
    "wo_external": "w/o External",
    "full": "Full",
}


# Generic utilities

def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value).strip().lower() in {
        "1", "true", "yes", "y"
    }


def tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [
            str(x).strip()
            for x in value
            if str(x).strip()
        ]
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    text = str(value).strip()
    if not text or text in {"[]", "nan", "None"}:
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [
                str(x).strip()
                for x in parsed
                if str(x).strip()
            ]
    except Exception:
        pass

    cleaned = (
        text.replace("[", " ")
        .replace("]", " ")
        .replace("'", " ")
        .replace('"', " ")
        .replace("|", " ")
        .replace(";", " ")
        .replace(",", " ")
    )
    return [x.strip() for x in cleaned.split() if x.strip()]


def pair_key(a: Any, b: Any) -> str:
    x, y = sorted(
        [
            str(a).strip().upper(),
            str(b).strip().upper(),
        ]
    )
    if not x or not y or x == y:
        raise ValueError(f"Invalid pair: {a}, {b}")
    return f"{x}__PAIR__{y}"


def add_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if {
        "skeleton_gene_a",
        "skeleton_gene_b",
    } <= set(out.columns):
        a_col = "skeleton_gene_a"
        b_col = "skeleton_gene_b"
    elif {"gene_a", "gene_b"} <= set(out.columns):
        a_col = "gene_a"
        b_col = "gene_b"
    elif {"pair_gene1", "pair_gene2"} <= set(out.columns):
        a_col = "pair_gene1"
        b_col = "pair_gene2"
    else:
        raise KeyError(
            "Cannot resolve pair columns from: "
            + ", ".join(map(str, out.columns))
        )

    out["_pair_key"] = [
        pair_key(a, b)
        for a, b in zip(out[a_col], out[b_col])
    ]
    out["subtype"] = pd.to_numeric(
        out["subtype"],
        errors="raise",
    ).astype(int)
    return out


def seed_root(seed: int) -> Path:
    return MULTISEED / f"seed_{seed}"


def registry_path(seed: int) -> Path:
    return (
        seed_root(seed)
        / "02_native_registry"
        / "unified_native_edges_expanded9_v1_0.parquet"
    )


def full_context_path(seed: int) -> Path:
    return (
        seed_root(seed)
        / "03_graph_context"
        / "context_audited_edges.parquet"
    )


def full_external_path(seed: int) -> Path:
    return (
        seed_root(seed)
        / "04_synthetic_external_validation"
        / "synthetic_external_evidence_all_conditions.parquet"
    )


def full_final_path(seed: int) -> Path:
    return (
        seed_root(seed)
        / "05_final_integration_v2_frozen"
        / "final_audited_edges_v2_all_conditions.parquet"
    )


def full9_manifest(seed: int) -> Path:
    return seed_root(seed) / "full9_seed_manifest.json"


def variant_dir(out_dir: Path, seed: int, variant: str) -> Path:
    return out_dir / f"seed_{seed}" / variant


def variant_table_path(
    out_dir: Path,
    seed: int,
    variant: str,
) -> Path:
    return (
        variant_dir(out_dir, seed, variant)
        / "final_primary_selection.parquet"
    )


def load_step15():
    spec = importlib.util.spec_from_file_location(
        "historical_step15",
        str(STEP15),
    )
    if spec is None or spec.loader is None:
        raise ImportError(STEP15)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required_helpers = [
        "build_neighbors",
        "build_non_edges",
        "matched_control_metrics",
        "direction_summary",
        "classify_local_topology",
        "classify_context",
    ]
    missing = [
        name for name in required_helpers
        if not hasattr(module, name)
    ]
    if missing:
        raise RuntimeError(
            "Historical Step15 helper functions missing: "
            + ", ".join(missing)
        )
    return module


def load_genes() -> list[str]:
    values = np.load(
        GENES_NPY,
        allow_pickle=True,
    ).tolist()
    genes = [str(x).strip() for x in values]
    if len(genes) != 100 or len(set(genes)) != 100:
        raise RuntimeError(
            f"Expected 100 unique DREAM genes, found {len(genes)}"
        )
    return genes


def safe_rate(num: float | int, den: float | int) -> float:
    return float(num / den) if den else float("nan")


# Provenance / preflight

def validate_seed_source(seed: int) -> dict[str, Any]:
    manifest = full9_manifest(seed)
    if not manifest.exists():
        raise FileNotFoundError(manifest)

    meta = read_json(manifest)
    if str(meta.get("status", "")).upper() not in {
        "PASS", "PASSED"
    }:
        raise RuntimeError(
            f"seed={seed}: full9 manifest is not PASS"
        )

    all9 = bool(
        meta.get(
            "all_nine_native_audits_executed_per_seed",
            meta.get(
                "all_nine_native_audits_executed",
                False,
            ),
        )
    )
    if not all9:
        raise RuntimeError(
            f"seed={seed}: all-nine Native provenance missing"
        )

    result = {
        "seed": seed,
        "status": "PASS",
        "all_nine_native_audits_executed": True,
    }

    for label, path in [
        ("registry", registry_path(seed)),
        ("context", full_context_path(seed)),
        ("external", full_external_path(seed)),
        ("final", full_final_path(seed)),
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
        result[f"{label}_sha256"] = sha256_file(path)

    return result


def command_preflight(args) -> None:
    out_dir = args.out_dir.resolve()
    errors: list[str] = []
    seeds_qc = []

    expected_files = [
        STEP15,
        EXTERNAL,
        GENES_NPY,
        FROZEN_POLICY,
        TRUTH,
    ]
    for p in expected_files:
        if not p.exists():
            errors.append(f"Missing: {p}")

    hash_checks = [
        (
            "Step15",
            STEP15,
            EXPECTED_STEP15_SHA256,
        ),
        (
            "Synthetic external",
            EXTERNAL,
            EXPECTED_EXTERNAL_SHA256,
        ),
        (
            "Gene names",
            GENES_NPY,
            EXPECTED_GENES_SHA256,
        ),
        (
            "Frozen Policy-v2",
            FROZEN_POLICY,
            EXPECTED_POLICY_SHA256,
        ),
    ]
    observed_hashes = {}
    for label, path, expected in hash_checks:
        if not path.exists():
            continue
        observed = sha256_file(path)
        observed_hashes[label] = observed
        if observed != expected:
            errors.append(
                f"{label} SHA mismatch: "
                f"observed={observed}, expected={expected}"
            )

    if STEP15.exists():
        text = STEP15.read_text(encoding="utf-8")
        tokens_required = [
            "POSITIVE_NATIVE_STATUSES",
            "matched_control_metrics",
            "direction_summary",
            "classify_local_topology",
            "classify_context",
        ]
        for token in tokens_required:
            if token not in text:
                errors.append(
                    f"Step15 source lacks token: {token}"
                )

    try:
        genes = load_genes()
    except Exception as exc:
        genes = []
        errors.append(
            f"Gene asset failed: {type(exc).__name__}: {exc}"
        )

    # Truth path existence only. Do not read/hash private truth here.
    truth_content_read = False

    for seed in args.seeds:
        try:
            seeds_qc.append(validate_seed_source(seed))
        except Exception as exc:
            errors.append(
                f"seed={seed}: {type(exc).__name__}: {exc}"
            )

    payload = {
        "protocol": "FULL9_SGT_END_TO_END_MODULE_ABLATION_V1_2",
        "created_at_utc": now(),
        "status": "PASS" if not errors else "FAIL",
        "seeds": args.seeds,
        "holdout_conditions": HOLDOUTS,
        "methods": METHODS,
        "method_family": METHOD_FAMILY,
        "truth_path_exists": TRUTH.exists(),
        "truth_content_read": truth_content_read,
        "observed_hashes": observed_hashes,
        "gene_count": len(genes),
        "seed_sources": seeds_qc,
        "module_ablation_semantics": {
            "network_models_rerun": False,
            "candidate_generation_rerun": False,
            "candidate_universe_held_fixed": True,
            "wo_native": (
                "remove Native evidence from candidate registry; "
                "recompute Context; fresh external join"
            ),
            "wo_context": (
                "retain Native; skip Context; fresh external join"
            ),
            "wo_external": (
                "retain Native+Context; skip external evidence"
            ),
        },
        "errors": errors,
    }

    write_json(
        payload,
        out_dir / "00_preflight/preflight.json",
    )
    pd.DataFrame(seeds_qc).to_csv(
        out_dir / "00_preflight/seed_sources.csv",
        index=False,
    )

    if errors:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        raise RuntimeError(
            "Preflight failed:\n- " + "\n- ".join(errors)
        )

    print("[PASS] Full9 end-to-end module ablation preflight")
    print("[SEEDS]", args.seeds)
    print("[METHODS]", ", ".join(METHODS))
    print("[TRUTH CONTENT READ] False")
    print("[STEP15 SHA]", observed_hashes["Step15"])
    print("[EXTERNAL SHA]", observed_hashes["Synthetic external"])


# Registry normalization / evidence aggregation

def normalize_registry_for_ablation(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "dataset",
        "subtype",
        "method",
        "gene_a",
        "gene_b",
        "directed",
        "native_status",
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise KeyError(
            "Registry missing scientific columns: "
            + ", ".join(missing)
        )

    out0 = raw.copy()
    if "warning_codes" not in out0.columns:
        out0["warning_codes"] = "[]"
    if "source_run_id" not in out0.columns:
        out0["source_run_id"] = "SGT_REGISTRY_METADATA_NOT_EMITTED"
    if "source_file" not in out0.columns:
        out0["source_file"] = "SGT_REGISTRY_METADATA_NOT_EMITTED"

    # Remove derived columns so normalization is idempotent and does not
    # reproduce the historical duplicate-skeleton-column issue.
    drop_cols = [
        "skeleton_gene_a",
        "skeleton_gene_b",
        "skeleton_edge_key",
        "method_family",
    ]
    out = out0.drop(
        columns=[c for c in drop_cols if c in out0.columns],
        errors="ignore",
    ).copy()

    out["method"] = out["method"].astype(str).str.lower()
    methods = set(out["method"])
    if methods != set(METHODS):
        raise RuntimeError(
            "Registry method roster mismatch: "
            f"observed={sorted(methods)}, expected={METHODS}"
        )

    invalid_status = sorted(
        set(out["native_status"].astype(str))
        .difference(ALLOWED_NATIVE_STATUSES)
    )
    if invalid_status:
        raise RuntimeError(
            "Unsupported Native statuses: "
            + ", ".join(invalid_status)
        )

    out["subtype"] = pd.to_numeric(
        out["subtype"],
        errors="raise",
    ).astype(int)

    pairs = [
        pair_key(a, b)
        for a, b in zip(out["gene_a"], out["gene_b"])
    ]
    out["skeleton_edge_key"] = pairs
    out["skeleton_gene_a"] = [
        key.split("__PAIR__", 1)[0]
        for key in pairs
    ]
    out["skeleton_gene_b"] = [
        key.split("__PAIR__", 1)[1]
        for key in pairs
    ]
    out["method_family"] = out["method"].map(METHOD_FAMILY)
    return out


def neutralize_native(
    registry: pd.DataFrame,
) -> pd.DataFrame:
    out = registry.copy()

    # INS UFFICIENT_EVIDENCE is a legacy-allowed, non-positive placeholder.
    # It is used only so the unchanged context helper machinery can receive a
    # syntactically valid registry. All original Native warning information is
    # removed as part of this ablation.
    out["native_status"] = "INSUFFICIENT_EVIDENCE"
    out["warning_codes"] = "[]"
    out["ablation_native_removed"] = True

    # Prevent auxiliary native-score-like fields from being accidentally
    # interpreted downstream by a future code path.
    for col in out.columns:
        lower = col.lower()
        if col in {
            "native_status",
            "warning_codes",
            "method",
            "method_family",
        }:
            continue
        if (
            lower.startswith("native_")
            or "native_score" in lower
            or "native_warning" in lower
        ):
            try:
                out[col] = np.nan
            except Exception:
                pass

    # Restore required placeholder after broad neutralization.
    out["native_status"] = "INSUFFICIENT_EVIDENCE"
    out["warning_codes"] = "[]"
    return out


def aggregate_native_by_skeleton(
    registry: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (
        subtype,
        gene_a,
        gene_b,
        key,
    ), group in registry.groupby(
        [
            "subtype",
            "skeleton_gene_a",
            "skeleton_gene_b",
            "skeleton_edge_key",
        ],
        sort=True,
    ):
        methods = sorted(
            group["method"].astype(str).unique().tolist()
        )
        positive = []

        for method, method_group in group.groupby(
            "method",
            sort=True,
        ):
            statuses = set(
                method_group["native_status"].astype(str)
            )
            if statuses & POSITIVE_NATIVE_STATUSES:
                positive.append(str(method))

        rows.append(
            {
                "subtype": int(subtype),
                "skeleton_gene_a": str(gene_a),
                "skeleton_gene_b": str(gene_b),
                "skeleton_edge_key": str(key),
                "supporting_methods": methods,
                "supporting_method_count": len(methods),
                "positive_native_methods": sorted(positive),
                "positive_native_method_count": len(positive),
                "native_positive": len(positive) > 0,
            }
        )

    return pd.DataFrame(rows)


# Expanded9 context recomputation using frozen Step15 helper logic

def build_context_without_native(
    registry: pd.DataFrame,
    step15,
) -> pd.DataFrame:
    """
    Recompute context from a Native-neutralized registry.

    The graph skeleton, supporting methods, direction records, and topology are
    rebuilt from the candidate registry. Native-positive evidence is absent by
    construction.
    """
    rows = []

    for subtype, subtype_table in registry.groupby(
        "subtype",
        sort=True,
    ):
        subtype = int(subtype)

        subtype_nodes = (
            set(subtype_table["skeleton_gene_a"])
            | set(subtype_table["skeleton_gene_b"])
        )
        subtype_edges = {
            tuple(sorted((str(a), str(b))))
            for a, b in zip(
                subtype_table["skeleton_gene_a"],
                subtype_table["skeleton_gene_b"],
            )
        }

        neighbors, degrees = step15.build_neighbors(
            subtype_edges,
            subtype_nodes,
        )
        non_edges = step15.build_non_edges(
            subtype_nodes,
            subtype_edges,
        )

        for (
            gene_a,
            gene_b,
            key,
        ), group in subtype_table.groupby(
            [
                "skeleton_gene_a",
                "skeleton_gene_b",
                "skeleton_edge_key",
            ],
            sort=True,
        ):
            group = group.copy()

            supporting_methods = sorted(
                group["method"].astype(str).unique().tolist()
            )
            supporting_families = sorted(
                {
                    METHOD_FAMILY[m]
                    for m in supporting_methods
                }
            )

            # Native module is absent.
            positive_methods: list[str] = []
            positive_families: list[str] = []

            common_neighbors, jaccard, embeddedness = (
                step15.common_neighbor_metrics(
                    str(gene_a),
                    str(gene_b),
                    neighbors,
                )
            )
            controls = step15.matched_control_metrics(
                edge=(str(gene_a), str(gene_b)),
                edge_common_neighbors=common_neighbors,
                edge_jaccard=jaccard,
                non_edges=non_edges,
                degrees=degrees,
                neighbors=neighbors,
                max_controls=100,
            )
            local_status = step15.classify_local_topology(
                controls["common_neighbor_percentile"]
            )
            direction = step15.direction_summary(
                group,
                str(gene_a),
                str(gene_b),
            )
            context_status = step15.classify_context(
                positive_method_count=0,
                positive_family_count=0,
                local_topology_status=local_status,
            )

            warnings = []
            if len(supporting_methods) == 1:
                warnings.append("SINGLE_METHOD_ONLY")
            if direction.get("direction_conflict", False):
                warnings.append("DIRECTION_CONFLICT")
            if local_status == "LOW_LOCAL_TOPOLOGY_SUPPORT":
                warnings.append("LOW_LOCAL_TOPOLOGY_SUPPORT")

            context_corroboration = bool(
                local_status == "HIGH_LOCAL_TOPOLOGY_SUPPORT"
                or len(supporting_methods) >= 2
            )

            rows.append(
                {
                    "run_id": "END_TO_END_ABLATION_WO_NATIVE",
                    "dataset": str(
                        group["dataset"].astype(str).iloc[0]
                    ),
                    "subtype": subtype,
                    "skeleton_gene_a": str(gene_a),
                    "skeleton_gene_b": str(gene_b),
                    "skeleton_edge_key": str(key),
                    "supporting_methods": supporting_methods,
                    "supporting_method_count": len(supporting_methods),
                    "supporting_families": supporting_families,
                    "positive_native_methods": positive_methods,
                    "positive_native_method_count": 0,
                    "positive_native_families": positive_families,
                    "positive_native_family_count": 0,
                    "context_status": context_status,
                    "context_warning_codes": sorted(set(warnings)),
                    "direction_status": direction["direction_status"],
                    "local_topology_status": local_status,
                    "common_neighbor_count": int(common_neighbors),
                    "jaccard": float(jaccard),
                    "embeddedness": float(embeddedness),
                    "common_neighbor_percentile": controls[
                        "common_neighbor_percentile"
                    ],
                    "common_neighbor_empirical_p": controls[
                        "common_neighbor_empirical_p"
                    ],
                    "jaccard_percentile": controls[
                        "jaccard_percentile"
                    ],
                    "jaccard_empirical_p": controls[
                        "jaccard_empirical_p"
                    ],
                    "matched_control_count": controls[
                        "matched_control_count"
                    ],
                    "context_corroboration": context_corroboration,
                    "native_module_present": False,
                }
            )

    return pd.DataFrame(rows)


def full_context_structural_qc(
    ablated_context: pd.DataFrame,
    full_context: pd.DataFrame,
) -> dict[str, Any]:
    """
    Structural Context quantities should be unchanged when only Native evidence
    is removed, because the candidate graph itself is held fixed.

    We check pair identity, supporting-method count, local topology, and
    direction status against the completed Full pipeline.
    """
    left = add_key(ablated_context)
    right = add_key(full_context)

    cols = [
        "subtype",
        "_pair_key",
        "supporting_method_count",
        "local_topology_status",
        "direction_status",
    ]

    merged = left[cols].merge(
        right[cols],
        on=["subtype", "_pair_key"],
        how="outer",
        validate="one_to_one",
        suffixes=("_ablated", "_full"),
        indicator=True,
    )

    missing_keys = int((merged["_merge"] != "both").sum())

    support_mismatch = int(
        (
            merged["supporting_method_count_ablated"]
            != merged["supporting_method_count_full"]
        ).fillna(True).sum()
    )
    topology_mismatch = int(
        (
            merged["local_topology_status_ablated"]
            != merged["local_topology_status_full"]
        ).fillna(True).sum()
    )
    direction_mismatch = int(
        (
            merged["direction_status_ablated"]
            != merged["direction_status_full"]
        ).fillna(True).sum()
    )

    return {
        "rows": int(len(merged)),
        "pair_key_mismatch_rows": missing_keys,
        "supporting_method_count_mismatch_rows": support_mismatch,
        "local_topology_status_mismatch_rows": topology_mismatch,
        "direction_status_mismatch_rows": direction_mismatch,
    }


# Frozen controlled external-evidence join

EXTERNAL_COLS = [
    "string_physical_match",
    "string_physical_score",
    "string_physical_qualified_match",
    "reactome_shared_pathway_match",
    "reactome_specific_shared_pathway_match",
    "reactome_shared_pathway_count",
    "reactome_shared_pathways",
    "any_external_support",
    "multi_source_external_support",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "external_evidence_source",
    "external_evidence_condition",
]


def external_lookup() -> pd.DataFrame:
    ext = pd.read_parquet(EXTERNAL).copy()
    ext = add_key(ext)

    missing = [
        c for c in EXTERNAL_COLS
        if c not in ext.columns
    ]
    if missing:
        raise KeyError(
            "Frozen synthetic external evidence missing columns: "
            + ", ".join(missing)
        )

    if ext.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            "Frozen synthetic external evidence has duplicate keys"
        )

    return ext[
        ["subtype", "_pair_key", *EXTERNAL_COLS]
    ].copy()


def join_external(
    table: pd.DataFrame,
    ext: pd.DataFrame,
) -> pd.DataFrame:
    left = add_key(table)

    if left.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            "Ablation table contains duplicate subtype/pair keys"
        )

    joined = left.merge(
        ext,
        on=["subtype", "_pair_key"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        counts = joined["_merge"].value_counts().to_dict()
        raise RuntimeError(
            "Synthetic external join incomplete: "
            + str(counts)
        )

    return joined.drop(columns=["_merge"])


# Variant construction


def candidate_skeleton_union(
    registry: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for (
        subtype,
        gene_a,
        gene_b,
        key,
    ), group in registry.groupby(
        [
            "subtype",
            "skeleton_gene_a",
            "skeleton_gene_b",
            "skeleton_edge_key",
        ],
        sort=True,
    ):
        methods = sorted(
            group["method"].astype(str).unique().tolist()
        )
        rows.append(
            {
                "subtype": int(subtype),
                "skeleton_gene_a": str(gene_a),
                "skeleton_gene_b": str(gene_b),
                "skeleton_edge_key": str(key),
                "supporting_methods": methods,
                "supporting_method_count": len(methods),
            }
        )
    return pd.DataFrame(rows)


def build_candidate_only(
    seed: int,
) -> pd.DataFrame:
    raw = pd.read_parquet(registry_path(seed))
    registry = normalize_registry_for_ablation(raw)
    union = candidate_skeleton_union(registry)
    union["native_positive"] = False
    union["context_corroboration"] = False
    union["qualified_any_external_support"] = False
    union["selected_primary"] = True
    union["variant"] = "candidate_only"
    return union


def build_native_only(
    seed: int,
) -> pd.DataFrame:
    raw = pd.read_parquet(registry_path(seed))
    registry = normalize_registry_for_ablation(raw)
    native = aggregate_native_by_skeleton(registry)
    native["selected_primary"] = native[
        "native_positive"
    ].map(to_bool)
    native["context_corroboration"] = False
    native["qualified_any_external_support"] = False
    native["variant"] = "native_only"
    return native


def build_context_only(
    recomputed_context_without_native: pd.DataFrame,
) -> pd.DataFrame:
    context = recomputed_context_without_native.copy()
    context["native_positive"] = False
    context["qualified_any_external_support"] = False
    context["selected_primary"] = context[
        "context_corroboration"
    ].map(to_bool)
    context["variant"] = "context_only"
    return context


def build_external_only(
    seed: int,
    ext: pd.DataFrame,
) -> pd.DataFrame:
    raw = pd.read_parquet(registry_path(seed))
    registry = normalize_registry_for_ablation(raw)
    union = candidate_skeleton_union(registry)
    joined = join_external(union, ext)
    joined["native_positive"] = False
    joined["context_corroboration"] = False
    joined["selected_primary"] = joined[
        "qualified_any_external_support"
    ].map(to_bool)
    joined["variant"] = "external_only"
    return joined


def build_full(seed: int) -> pd.DataFrame:
    final = add_key(
        pd.read_parquet(full_final_path(seed))
    )
    if "integration_tier_v2" not in final.columns:
        raise KeyError(
            f"{full_final_path(seed)} lacks integration_tier_v2"
        )

    final["selected_primary"] = final[
        "integration_tier_v2"
    ].astype(str).isin(PRIMARY_TIERS)
    final["variant"] = "full"
    return final


def build_wo_native(
    seed: int,
    step15,
    ext: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    raw = pd.read_parquet(registry_path(seed))
    registry = normalize_registry_for_ablation(raw)
    neutral = neutralize_native(registry)

    context = build_context_without_native(
        neutral,
        step15,
    )

    # Structural context must match Full on quantities that do not depend on
    # Native evidence. This is the key end-to-end QC for the ablated branch.
    full_context = pd.read_parquet(
        full_context_path(seed)
    )
    qc = full_context_structural_qc(
        context,
        full_context,
    )

    if qc["pair_key_mismatch_rows"] != 0:
        raise RuntimeError(
            f"seed={seed}: w/o Native candidate/context pair set changed"
        )
    if qc["supporting_method_count_mismatch_rows"] != 0:
        raise RuntimeError(
            f"seed={seed}: supporting-method structure changed"
        )
    if qc["local_topology_status_mismatch_rows"] != 0:
        raise RuntimeError(
            f"seed={seed}: local topology changed after Native removal"
        )
    # Do NOT hard-fail on direction-status mismatch here.
    # Expanded9 SGT context was produced through the 112F compatibility
    # layer, whose directed-edge representation can differ from a direct
    # reconstruction from the lean 112E registry. Direction status is not a
    # component of Frozen Policy-v2 computational corroboration:
    #   native_positive OR high_topology OR supporting_method_count >= 2.
    # Direction conflict can only change A vs B; both are PRIMARY.
    # Therefore direction mismatch is retained as a diagnostic, while the
    # Primary-selection-relevant structural invariants remain mandatory:
    # pair identity, supporting_method_count, and local_topology_status.
    qc["direction_status_match_required_for_primary_gate"] = False
    qc["direction_status_used_by_primary_selection"] = False

    if int(context["positive_native_method_count"].sum()) != 0:
        raise RuntimeError(
            f"seed={seed}: w/o Native still contains positive Native evidence"
        )

    joined = join_external(context, ext)

    qualified_external = joined[
        "qualified_any_external_support"
    ].map(to_bool)

    context_corroboration = (
        joined["local_topology_status"].astype(str)
        .eq("HIGH_LOCAL_TOPOLOGY_SUPPORT")
        | pd.to_numeric(
            joined["supporting_method_count"],
            errors="coerce",
        ).fillna(0).ge(2)
    )

    joined["native_positive"] = False
    joined["context_corroboration"] = context_corroboration
    joined["selected_primary"] = (
        qualified_external
        & context_corroboration
    )
    joined["variant"] = "wo_native"
    return joined, qc, context


def build_wo_context(
    seed: int,
    ext: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_parquet(registry_path(seed))
    registry = normalize_registry_for_ablation(raw)
    native = aggregate_native_by_skeleton(registry)

    # QC against the completed context output: the pair-level Native-positive
    # count should match exactly because Context is downstream of Native.
    full_context = add_key(
        pd.read_parquet(full_context_path(seed))
    )
    native_keyed = add_key(native)

    qc_merge = native_keyed[
        [
            "subtype",
            "_pair_key",
            "positive_native_method_count",
        ]
    ].merge(
        full_context[
            [
                "subtype",
                "_pair_key",
                "positive_native_method_count",
            ]
        ],
        on=["subtype", "_pair_key"],
        how="outer",
        validate="one_to_one",
        suffixes=("_direct", "_full_context"),
        indicator=True,
    )

    pair_mismatch = int(
        (qc_merge["_merge"] != "both").sum()
    )
    native_count_mismatch = int(
        (
            qc_merge["positive_native_method_count_direct"]
            != qc_merge[
                "positive_native_method_count_full_context"
            ]
        ).fillna(True).sum()
    )

    if pair_mismatch:
        raise RuntimeError(
            f"seed={seed}: w/o Context pair set mismatch"
        )
    if native_count_mismatch:
        raise RuntimeError(
            f"seed={seed}: direct Native aggregation != Full Context Native count"
        )

    joined = join_external(native, ext)

    qualified_external = joined[
        "qualified_any_external_support"
    ].map(to_bool)
    native_positive = joined["native_positive"].map(to_bool)

    joined["context_corroboration"] = False
    joined["selected_primary"] = (
        qualified_external
        & native_positive
    )
    joined["variant"] = "wo_context"

    return joined, {
        "rows": int(len(qc_merge)),
        "pair_key_mismatch_rows": pair_mismatch,
        "positive_native_count_mismatch_rows": native_count_mismatch,
    }


def build_wo_external(
    seed: int,
) -> pd.DataFrame:
    context = pd.read_parquet(
        full_context_path(seed)
    ).copy()
    context = add_key(context)

    native_positive = pd.to_numeric(
        context["positive_native_method_count"],
        errors="coerce",
    ).fillna(0).gt(0)

    context_corroboration = (
        context["local_topology_status"].astype(str)
        .eq("HIGH_LOCAL_TOPOLOGY_SUPPORT")
        | context["supporting_methods"].map(
            lambda x: len(set(tokens(x))) >= 2
        )
    )

    context["native_positive"] = native_positive
    context["context_corroboration"] = (
        context_corroboration
    )
    context["selected_primary"] = (
        native_positive
        | context_corroboration
    )
    context["variant"] = "wo_external"
    context["qualified_any_external_support"] = False
    context["qualified_multi_source_external_support"] = False
    context["any_external_support"] = False
    return context


def compare_to_gate_ablation(
    seed: int,
    variant_tables: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """
    Optional independent QC against Step-114 truth-blind assignments.

    End-to-end module ablation and gate ablation should select the same Primary
    sets under the current modular architecture if removing a module does not
    alter upstream candidate identities or structurally independent evidence.
    """
    p = (
        GATE_ABLATION_ROOT
        / "truth_blind_assignments"
        / f"seed_{seed}.parquet"
    )
    if not p.exists():
        return {
            "available": False,
            "path": str(p),
        }

    gate = add_key(pd.read_parquet(p))

    mapping = {
        "candidate_only": "select_candidate_all",
        "native_only": "select_native_only",
        "context_only": "select_context_only",
        "external_only": "select_external_only",
        "wo_native": "select_context_external",
        "wo_context": "select_native_external",
        "wo_external": "select_native_context",
        "full": "select_full",
    }

    result = {
        "available": True,
        "path": str(p),
        "variants": {},
    }

    for variant, gate_col in mapping.items():
        table = add_key(variant_tables[variant])

        merged = table[
            [
                "subtype",
                "_pair_key",
                "selected_primary",
            ]
        ].merge(
            gate[
                [
                    "subtype",
                    "_pair_key",
                    gate_col,
                ]
            ],
            on=["subtype", "_pair_key"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )

        missing = int(
            (merged["_merge"] != "both").sum()
        )
        mismatch = int(
            (
                merged["selected_primary"].fillna(False).astype(bool)
                != merged[gate_col].fillna(False).astype(bool)
            ).sum()
        )

        result["variants"][variant] = {
            "rows": int(len(merged)),
            "pair_key_mismatch_rows": missing,
            "selection_mismatch_rows": mismatch,
        }

    return result


def build_seed(
    seed: int,
    out_dir: Path,
    step15,
    ext: pd.DataFrame,
    resume: bool,
) -> None:
    done = (
        out_dir
        / f"seed_{seed}"
        / "seed_build_manifest.json"
    )
    if resume and done.exists():
        meta = read_json(done)
        if meta.get("status") == "PASS":
            print(f"[SKIP] seed={seed} already built")
            return

    tables: dict[str, pd.DataFrame] = {}
    qcs: dict[str, Any] = {}

    tables["candidate_only"] = build_candidate_only(seed)
    tables["native_only"] = build_native_only(seed)
    tables["external_only"] = build_external_only(seed, ext)

    full = build_full(seed)
    tables["full"] = full

    wo_native, qc_native, context_without_native = build_wo_native(
        seed,
        step15,
        ext,
    )
    tables["wo_native"] = wo_native
    qcs["wo_native_context_recompute"] = qc_native

    tables["context_only"] = build_context_only(
        context_without_native
    )

    wo_context, qc_context = build_wo_context(
        seed,
        ext,
    )
    tables["wo_context"] = wo_context
    qcs["wo_context_native_projection"] = qc_context

    tables["wo_external"] = build_wo_external(seed)

    # Require identical candidate skeleton universe across all variants.
    base_keys = set(
        zip(
            full["subtype"].astype(int),
            full["_pair_key"].astype(str),
        )
    )

    candidate_qc = {}
    for variant, table in tables.items():
        t = add_key(table)
        keys = set(
            zip(
                t["subtype"].astype(int),
                t["_pair_key"].astype(str),
            )
        )
        candidate_qc[variant] = {
            "rows": int(len(t)),
            "unique_keys": int(len(keys)),
            "same_candidate_universe_as_full": (
                keys == base_keys
            ),
            "selected_primary": int(
                t["selected_primary"].astype(bool).sum()
            ),
        }
        if keys != base_keys:
            raise RuntimeError(
                f"seed={seed}: {variant} candidate universe != Full"
            )

    for variant, table in tables.items():
        path = variant_table_path(
            out_dir,
            seed,
            variant,
        )
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        table.to_parquet(path, index=False)

    gate_qc = compare_to_gate_ablation(
        seed,
        tables,
    )

    if gate_qc.get("available", False):
        for variant, item in gate_qc["variants"].items():
            if int(item["pair_key_mismatch_rows"]) != 0:
                raise RuntimeError(
                    f"seed={seed}: Step114 pair-universe mismatch "
                    f"for {variant}: {item}"
                )
            if int(item["selection_mismatch_rows"]) != 0:
                raise RuntimeError(
                    f"seed={seed}: Step114 selection mismatch "
                    f"for {variant}: {item}"
                )

    write_json(
        {
            "protocol": "FULL9_SGT_END_TO_END_MODULE_ABLATION_V1_2",
            "created_at_utc": now(),
            "status": "PASS",
            "seed": seed,
            "truth_content_read": False,
            "candidate_universe_held_fixed": True,
            "network_models_rerun": False,
            "candidate_generation_rerun": False,
            "qcs": qcs,
            "candidate_qc": candidate_qc,
            "step114_truth_blind_crosscheck": gate_qc,
            "outputs": {
                variant: str(
                    variant_table_path(
                        out_dir,
                        seed,
                        variant,
                    )
                )
                for variant in VARIANTS
            },
        },
        done,
    )

    print(
        f"[PASS] seed={seed} end-to-end ablation build"
    )
    for variant in VARIANTS:
        print(
            f"  {variant:12s} "
            f"selected={candidate_qc[variant]['selected_primary']}"
        )


def command_build(args) -> None:
    out_dir = args.out_dir.resolve()

    preflight = (
        out_dir / "00_preflight/preflight.json"
    )
    if not preflight.exists():
        command_preflight(args)
    if read_json(preflight).get("status") != "PASS":
        raise RuntimeError("Preflight is not PASS")

    step15 = load_step15()
    ext = external_lookup()

    for seed in args.seeds:
        build_seed(
            seed,
            out_dir,
            step15,
            ext,
            args.resume,
        )

    write_json(
        {
            "protocol": "FULL9_SGT_END_TO_END_MODULE_ABLATION_V1_2",
            "created_at_utc": now(),
            "status": "PASS",
            "seeds": args.seeds,
            "truth_content_read": False,
            "variants": VARIANTS,
            "interpretation": {
                "candidate_only": (
                    "candidate skeleton union; no audit evidence gate"
                ),
                "native_only": (
                    "at least one HIGH/INTERMEDIATE Native support"
                ),
                "context_only": (
                    "Native removed; Context recomputed; structural "
                    "Context corroboration only"
                ),
                "external_only": (
                    "candidate union joined directly to frozen synthetic "
                    "external evidence; qualified external only"
                ),
                "full": (
                    "Native -> Context -> External -> Frozen Policy"
                ),
                "wo_native": (
                    "Native removed; Context structurally recomputed; "
                    "external freshly joined"
                ),
                "wo_context": (
                    "Context skipped; Native projected directly to "
                    "fresh external join"
                ),
                "wo_external": (
                    "External skipped; Native+Context computational "
                    "corroboration only"
                ),
            },
        },
        out_dir / "01_truth_blind_build/build_manifest.json",
    )

    print("[PASS] end-to-end truth-blind build")
    print("[TRUTH CONTENT READ] False")


# Truth evaluation

def evaluate_group(
    df: pd.DataFrame,
) -> dict[str, Any]:
    selected = df[
        df["selected_primary"].astype(bool)
    ]

    candidate_edges = int(len(df))
    candidate_true = int(
        df["is_true_skeleton_edge"].sum()
    )
    candidate_nontruth = (
        candidate_edges - candidate_true
    )

    selected_edges = int(len(selected))
    selected_true = int(
        selected["is_true_skeleton_edge"].sum()
    )
    selected_nontruth = (
        selected_edges - selected_true
    )

    candidate_precision = safe_rate(
        candidate_true,
        candidate_edges,
    )
    selected_precision = safe_rate(
        selected_true,
        selected_edges,
    )

    enrichment = (
        safe_rate(
            selected_precision,
            candidate_precision,
        )
        if (
            not math.isnan(candidate_precision)
            and candidate_precision > 0
        )
        else float("nan")
    )

    return {
        "candidate_edges": candidate_edges,
        "candidate_true_edges": candidate_true,
        "candidate_nontruth_edges": candidate_nontruth,
        "candidate_precision": candidate_precision,
        "selected_edges": selected_edges,
        "selected_true_edges": selected_true,
        "selected_nontruth_edges": selected_nontruth,
        "selected_fraction": safe_rate(
            selected_edges,
            candidate_edges,
        ),
        "selected_precision": selected_precision,
        "enrichment_vs_candidate": enrichment,
        "truth_retention": safe_rate(
            selected_true,
            candidate_true,
        ),
        "nontruth_promotion": safe_rate(
            selected_nontruth,
            candidate_nontruth,
        ),
    }


def command_evaluate(args) -> None:
    out_dir = args.out_dir.resolve()
    build_manifest = (
        out_dir
        / "01_truth_blind_build/build_manifest.json"
    )
    if not build_manifest.exists():
        raise FileNotFoundError(
            "Run build first: " + str(build_manifest)
        )
    build_meta = read_json(build_manifest)
    if build_meta.get("status") != "PASS":
        raise RuntimeError("Build is not PASS")
    if build_meta.get("truth_content_read") is not False:
        raise RuntimeError(
            "Truth-blind provenance invalid before evaluation"
        )

    # FIRST private truth content read in this protocol.
    truth = add_key(
        pd.read_parquet(TRUTH)
    )
    if "is_true_skeleton_edge" not in truth.columns:
        raise KeyError(
            "Truth universe lacks is_true_skeleton_edge"
        )
    truth["is_true_skeleton_edge"] = truth[
        "is_true_skeleton_edge"
    ].map(to_bool)

    if truth.duplicated(
        ["subtype", "_pair_key"]
    ).any():
        raise RuntimeError(
            "Truth universe has duplicate subtype/pair keys"
        )

    rows = []

    for seed in args.seeds:
        for variant in VARIANTS:
            table = add_key(
                pd.read_parquet(
                    variant_table_path(
                        out_dir,
                        seed,
                        variant,
                    )
                )
            )
            table = table[
                table["subtype"].isin(HOLDOUTS)
            ].copy()

            joined = table.merge(
                truth[
                    [
                        "subtype",
                        "_pair_key",
                        "is_true_skeleton_edge",
                    ]
                ],
                on=["subtype", "_pair_key"],
                how="left",
                validate="one_to_one",
                indicator=True,
            )

            if not joined["_merge"].eq("both").all():
                counts = (
                    joined["_merge"]
                    .value_counts()
                    .to_dict()
                )
                raise RuntimeError(
                    f"seed={seed} variant={variant}: "
                    f"truth join incomplete: {counts}"
                )
            joined = joined.drop(
                columns=["_merge"]
            )

            for subtype in HOLDOUTS:
                sub = joined[
                    joined["subtype"].eq(subtype)
                ]
                if sub.empty:
                    raise RuntimeError(
                        f"seed={seed} variant={variant}: "
                        f"condition {subtype} empty"
                    )

                metrics = evaluate_group(sub)
                rows.append(
                    {
                        "outer_seed": seed,
                        "subtype": subtype,
                        "variant": variant,
                        "label": DISPLAY[variant],
                        **metrics,
                    }
                )

    metrics = pd.DataFrame(rows)
    eval_dir = out_dir / "02_truth_evaluation"
    eval_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    metrics.to_csv(
        eval_dir / "per_seed_condition_metrics.csv",
        index=False,
    )

    metric_cols = [
        "candidate_precision",
        "selected_fraction",
        "selected_precision",
        "enrichment_vs_candidate",
        "truth_retention",
        "nontruth_promotion",
    ]

    seed_macro = (
        metrics.groupby(
            ["outer_seed", "variant", "label"],
            as_index=False,
        )[metric_cols]
        .mean(numeric_only=True)
    )
    seed_macro.to_csv(
        eval_dir / "per_seed_macro_metrics.csv",
        index=False,
    )

    write_json(
        {
            "protocol": "FULL9_SGT_END_TO_END_MODULE_ABLATION_V1_2",
            "created_at_utc": now(),
            "status": "PASS",
            "truth_content_read": True,
            "truth_first_read_stage": "evaluate",
            "truth_sha256": sha256_file(TRUTH),
            "holdout_conditions": HOLDOUTS,
            "condition0_included": False,
            "seeds": args.seeds,
            "variants": VARIANTS,
        },
        eval_dir / "evaluation_manifest.json",
    )

    print("[PASS] end-to-end ablation truth evaluation")
    print("[TRUTH CONTENT READ] True")


# Aggregate / validation

def mean_sd(series: pd.Series) -> tuple[float, float]:
    x = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna().astype(float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return (
        float(x.mean()),
        float(x.std(ddof=1))
        if len(x) > 1
        else float("nan"),
    )


def fmt_pct(mean: float, sd: float) -> str:
    return f"{mean*100:.2f} ± {sd*100:.2f}%"


def fmt_x(mean: float, sd: float) -> str:
    return f"{mean:.2f} ± {sd:.2f}×"


def command_aggregate(args) -> None:
    out_dir = args.out_dir.resolve()
    path = (
        out_dir
        / "02_truth_evaluation"
        / "per_seed_macro_metrics.csv"
    )
    if not path.exists():
        raise FileNotFoundError(
            "Run evaluate first: " + str(path)
        )

    seed_macro = pd.read_csv(path)

    observed_seeds = sorted(
        pd.to_numeric(
            seed_macro["outer_seed"],
            errors="raise",
        ).astype(int).unique().tolist()
    )
    if observed_seeds != sorted(args.seeds):
        raise RuntimeError(
            f"Seed mismatch: observed={observed_seeds}, "
            f"expected={sorted(args.seeds)}"
        )

    if set(seed_macro["variant"]) != set(VARIANTS):
        raise RuntimeError(
            "Variant coverage mismatch"
        )

    rows = []
    metric_cols = [
        "selected_fraction",
        "selected_precision",
        "enrichment_vs_candidate",
        "truth_retention",
        "nontruth_promotion",
    ]

    for variant in VARIANTS:
        sub = seed_macro[
            seed_macro["variant"].eq(variant)
        ]

        item = {
            "variant": variant,
            "label": DISPLAY[variant],
        }
        for metric in metric_cols:
            m, s = mean_sd(sub[metric])
            item[f"{metric}_mean"] = m
            item[f"{metric}_sd"] = s
        rows.append(item)

    summary = pd.DataFrame(rows)

    agg_dir = out_dir / "03_aggregate"
    agg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        agg_dir / "cross_seed_end_to_end_summary.csv",
        index=False,
    )

    # Paired Full - ablated deltas by seed.
    full = seed_macro[
        seed_macro["variant"].eq("full")
    ].set_index("outer_seed")

    delta_rows = []
    for variant in [
        "wo_native",
        "wo_context",
        "wo_external",
    ]:
        ab = seed_macro[
            seed_macro["variant"].eq(variant)
        ].set_index("outer_seed")

        common = full.index.intersection(ab.index)
        row = {
            "comparison": (
                f"Full - {DISPLAY[variant]}"
            ),
            "removed_module": {
                "wo_native": "Native Audit",
                "wo_context": "Graph Context",
                "wo_external": "Synthetic External Evidence",
            }[variant],
            "seed_count": len(common),
        }

        for metric in metric_cols:
            delta = (
                full.loc[common, metric]
                - ab.loc[common, metric]
            )
            row[f"delta_{metric}_mean"] = float(
                delta.mean()
            )
            row[f"delta_{metric}_sd"] = float(
                delta.std(ddof=1)
            )
            row[
                f"delta_{metric}_positive_seeds"
            ] = int((delta > 0).sum())
            row[
                f"delta_{metric}_negative_seeds"
            ] = int((delta < 0).sum())
            row[
                f"delta_{metric}_zero_seeds"
            ] = int((delta == 0).sum())

        delta_rows.append(row)

    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(
        agg_dir / "paired_full_minus_ablation_deltas.csv",
        index=False,
    )

    display_rows = []
    for _, r in summary.iterrows():
        display_rows.append(
            {
                "Variant": r["label"],
                "Selected fraction": fmt_pct(
                    r["selected_fraction_mean"],
                    r["selected_fraction_sd"],
                ),
                "Precision": fmt_pct(
                    r["selected_precision_mean"],
                    r["selected_precision_sd"],
                ),
                "Enrichment": fmt_x(
                    r["enrichment_vs_candidate_mean"],
                    r["enrichment_vs_candidate_sd"],
                ),
                "Truth retention": fmt_pct(
                    r["truth_retention_mean"],
                    r["truth_retention_sd"],
                ),
                "Nontruth promotion": fmt_pct(
                    r["nontruth_promotion_mean"],
                    r["nontruth_promotion_sd"],
                ),
            }
        )

    display = pd.DataFrame(display_rows)

    lines = [
        "# Full9 DREAM4 SGT — End-to-End Module Ablation v1.2",
        "",
        "- Status: **PASS**",
        f"- Seeds: `{', '.join(map(str, args.seeds))}`",
        "- Holdout conditions: `1,2,3,4`",
        "- Condition 0 included: **False**",
        "- Network models retrained: **False**",
        "- Candidate generation rerun: **False**",
        "- Candidate universe held fixed: **True**",
        "- Truth used to define ablation rules: **False**",
        "",
        "## End-to-end branch definitions",
        "",
        (
            "- **Candidate only**: candidate skeleton union; no audit "
            "evidence gate is applied."
        ),
        (
            "- **Native only**: at least one method has "
            "HIGH/INTERMEDIATE Native reliability; Context and External "
            "are not used."
        ),
        (
            "- **Context only**: Native evidence is removed first, Graph "
            "Context is freshly recomputed, and only structural Context "
            "corroboration is used."
        ),
        (
            "- **External only**: candidate skeleton union is joined "
            "directly to the frozen synthetic external resource; only "
            "qualified external support is used."
        ),
        (
            "- **Full**: Native → Context → Synthetic External "
            "→ Frozen Policy-v2 Primary."
        ),
        (
            "- **w/o Native**: Native evidence removed at the registry "
            "boundary → Context recomputed → frozen synthetic external "
            "evidence freshly joined → Primary from remaining Context+External."
        ),
        (
            "- **w/o Context**: Context stage skipped → Native projected "
            "directly to frozen synthetic external evidence → Primary from "
            "remaining Native+External."
        ),
        (
            "- **w/o External**: Native+Context retained → external layer "
            "skipped → Primary from computational corroboration only."
        ),
        "",
        "## Cross-seed headline",
        "",
        display.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "This is an end-to-end audit-module ablation, not a network-model "
            "ablation. Network construction and candidate generation are "
            "upstream of the audit framework and are held fixed so that the "
            "effect of removing Native, Context, or External evidence can be "
            "isolated."
        ),
        "",
        (
            "Removing a module means rebuilding all downstream evidence that "
            "can depend on that module. It does not mean numerically "
            "subtracting the module's score from the Full result."
        ),
        "",
        (
            "For w/o Native, structural Context quantities are explicitly "
            "recomputed from the unchanged candidate graph using the frozen "
            "historical Step-15 helper logic. For w/o Context, the Context "
            "stage is bypassed entirely. For w/o External, upstream Native and "
            "Context are unchanged because External is downstream."
        ),
        "",
    ]

    summary_md = agg_dir / "summary.md"
    summary_md.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol": "FULL9_SGT_END_TO_END_MODULE_ABLATION_V1_2",
            "created_at_utc": now(),
            "status": "PASS",
            "seeds": args.seeds,
            "holdout_conditions": HOLDOUTS,
            "network_models_rerun": False,
            "candidate_generation_rerun": False,
            "candidate_universe_held_fixed": True,
            "truth_used_for_rule_definition": False,
            "seed_macro_then_cross_seed_sample_sd": True,
            "outputs": {
                "summary": str(summary_md),
                "cross_seed_summary": str(
                    agg_dir
                    / "cross_seed_end_to_end_summary.csv"
                ),
                "paired_deltas": str(
                    agg_dir
                    / "paired_full_minus_ablation_deltas.csv"
                ),
            },
        },
        agg_dir / "validation.json",
    )

    print(display.to_string(index=False))
    print("[PASS] end-to-end module ablation aggregate")
    print("[SUMMARY]", summary_md)


def command_validate(args) -> None:
    out_dir = args.out_dir.resolve()

    required = [
        out_dir / "00_preflight/preflight.json",
        out_dir / "01_truth_blind_build/build_manifest.json",
        out_dir / "02_truth_evaluation/evaluation_manifest.json",
        out_dir / "02_truth_evaluation/per_seed_macro_metrics.csv",
        out_dir / "03_aggregate/cross_seed_end_to_end_summary.csv",
        out_dir / "03_aggregate/paired_full_minus_ablation_deltas.csv",
        out_dir / "03_aggregate/validation.json",
        out_dir / "03_aggregate/summary.md",
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    for p in [
        required[0],
        required[1],
        required[2],
        required[-2],
    ]:
        if read_json(p).get("status") != "PASS":
            raise RuntimeError(
                f"Validation dependency not PASS: {p}"
            )

    # Per-seed build QC.
    for seed in args.seeds:
        p = (
            out_dir
            / f"seed_{seed}"
            / "seed_build_manifest.json"
        )
        if not p.exists():
            raise FileNotFoundError(p)
        meta = read_json(p)
        if meta.get("status") != "PASS":
            raise RuntimeError(
                f"seed={seed}: build not PASS"
            )

        candidate_qc = meta["candidate_qc"]
        for variant in VARIANTS:
            if not candidate_qc[variant][
                "same_candidate_universe_as_full"
            ]:
                raise RuntimeError(
                    f"seed={seed}: candidate universe mismatch "
                    f"for {variant}"
                )

        qc_native = meta["qcs"][
            "wo_native_context_recompute"
        ]
        for key in [
            "pair_key_mismatch_rows",
            "supporting_method_count_mismatch_rows",
            "local_topology_status_mismatch_rows",
        ]:
            if int(qc_native[key]) != 0:
                raise RuntimeError(
                    f"seed={seed}: w/o Native structural QC "
                    f"failed: {key}={qc_native[key]}"
                )

        qc_context = meta["qcs"][
            "wo_context_native_projection"
        ]
        if int(
            qc_context["pair_key_mismatch_rows"]
        ) != 0:
            raise RuntimeError(
                f"seed={seed}: w/o Context pair QC failed"
            )
        if int(
            qc_context[
                "positive_native_count_mismatch_rows"
            ]
        ) != 0:
            raise RuntimeError(
                f"seed={seed}: w/o Context Native-count QC failed"
            )

    seed_macro = pd.read_csv(
        out_dir
        / "02_truth_evaluation/per_seed_macro_metrics.csv"
    )
    expected_rows = len(args.seeds) * len(VARIANTS)
    if len(seed_macro) != expected_rows:
        raise RuntimeError(
            f"seed macro rows={len(seed_macro)}, "
            f"expected={expected_rows}"
        )

    print("[PASS] Full9 end-to-end module ablation validation")
    print("[SEEDS]", args.seeds)
    print("[VARIANTS]", VARIANTS)
    print("[CANDIDATE UNIVERSE PRESERVED] True")
    print("[W/O NATIVE PRIMARY-GATE STRUCTURAL QC] PASS")
    print("[W/O NATIVE DIRECTION QC] DIAGNOSTIC_ONLY")
    print("[W/O CONTEXT DIRECT NATIVE QC] PASS")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=[
            "preflight",
            "build",
            "evaluate",
            "aggregate",
            "validate",
            "all",
        ],
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DEFAULT,
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=SEEDS,
    )
    ap.add_argument(
        "--resume",
        action="store_true",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    args.seeds = [int(x) for x in args.seeds]

    if args.command == "preflight":
        command_preflight(args)
    elif args.command == "build":
        command_build(args)
    elif args.command == "evaluate":
        command_evaluate(args)
    elif args.command == "aggregate":
        command_aggregate(args)
    elif args.command == "validate":
        command_validate(args)
    elif args.command == "all":
        command_preflight(args)
        command_build(args)
        command_evaluate(args)
        command_aggregate(args)
        command_validate(args)


if __name__ == "__main__":
    main()
