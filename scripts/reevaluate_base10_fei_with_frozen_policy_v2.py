#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROTOCOL_ID = "BASE10_FEI_FROZEN_POLICY_V2_REASSESSMENT_V1_1"

DEFAULT_ROOT = project_root()
DEFAULT_FEI_ROOT = (
    DEFAULT_ROOT / "runs/BRCA_results/validation/false_edge_injection"
)
DEFAULT_BASELINE_RUN = (
    DEFAULT_ROOT
    / "runs/BRCA_results_expanded_v1"
    / "36_expanded10_pure_audit_baseline_v1_0"
)
DEFAULT_POLICY = (
    DEFAULT_ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / "SGT_DREAM4_FULL_seed20260811"
    / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
)
EXPECTED_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)

DEFAULT_RATIOS = [5, 10, 20]
DEFAULT_SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
DEFAULT_SUBTYPES = [0, 1, 2, 3, 4]
NEW4_METHODS = ["dagma", "grnformer", "regdiffusion", "giraffe"]

PRIMARY = {
    "A_MULTILAYER_STRONG",
    "B_MULTILAYER_SUPPORTED",
}
SECONDARY = {
    "C_EXTERNAL_SUPPORTED_SECONDARY",
}
SUPPORTED = PRIMARY | SECONDARY
NONSUPPORTED = {
    "D_COMPUTATIONAL_DISCOVERY_ONLY",
    "E_BROAD_EXTERNAL_REVIEW",
    "F_INSUFFICIENT",
}

V1_A = {"A_MULTILAYER_CONVERGENT"}
V1_B = {
    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT",
    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
}
V1_C = {"C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL"}
V1_ABC = V1_A | V1_B | V1_C


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--fei-root", type=Path, default=None)
    p.add_argument("--baseline-run", type=Path, default=None)
    p.add_argument("--frozen-policy-script", type=Path, default=None)
    p.add_argument(
        "--expected-policy-sha256",
        default=EXPECTED_POLICY_SHA256,
    )
    p.add_argument("--ratios", type=int, nargs="+", default=DEFAULT_RATIOS)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--subtypes", type=int, nargs="+", default=DEFAULT_SUBTYPES)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_rate(n: int | float, d: int | float) -> float:
    return float(n) / float(d) if d else float("nan")


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_policy(path: Path):
    spec = importlib.util.spec_from_file_location(
        "base10_frozen_policy_v2", str(path)
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import frozen policy from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "classify"):
        raise RuntimeError("Frozen Policy-v2 script has no classify(row).")
    return module


def skeleton_key(a: Any, b: Any) -> str:
    x, y = sorted(
        [str(a).strip().upper(), str(b).strip().upper()]
    )
    if not x or not y or x == y:
        raise ValueError(f"Invalid skeleton pair: {a!r}, {b!r}")
    return x + "__PAIR__" + y


def is_missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        if bool(pd.isna(v)):
            return True
    except Exception:
        pass
    s = str(v).strip()
    return (not s) or s.lower() in {"nan", "none", "null", "<na>"}


def parse_pair_text(v: Any) -> tuple[str, str] | None:
    if is_missing(v):
        return None
    s = str(v).strip()
    for sep in [
        "__PAIR__",
        "__UNDIRECTED__",
        "__TO__",
        "--",
        ">>",
        "->",
        "|",
        "__",
    ]:
        if sep in s:
            a, b = s.split(sep, 1)
            if a.strip() and b.strip():
                return a.strip(), b.strip()
    return None


def add_skeleton_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for a_col, b_col in [
        ("skeleton_gene_a", "skeleton_gene_b"),
        ("gene_a", "gene_b"),
        ("gene_low", "gene_high"),
        ("source", "target"),
        ("regulator", "target"),
    ]:
        if {a_col, b_col} <= set(out.columns):
            a = out[a_col]
            b = out[b_col]
            valid = ~(a.isna() | b.isna())
            if bool(valid.all()):
                out["_skeleton_key_v2"] = [
                    skeleton_key(x, y)
                    for x, y in zip(a, b)
                ]
                return out

    for key_col in [
        "skeleton_edge_key",
        "skeleton_key",
        "_skeleton_key_v2",
        "_skeleton",
        "_skeleton_key",
    ]:
        if key_col not in out.columns:
            continue
        keys = []
        ok = True
        for value in out[key_col]:
            pair = parse_pair_text(value)
            if pair is None:
                ok = False
                break
            keys.append(skeleton_key(*pair))
        if ok:
            out["_skeleton_key_v2"] = keys
            return out

    raise KeyError(
        "Cannot identify gene-pair columns. Available="
        + ", ".join(map(str, out.columns))
    )


def classify_table(df: pd.DataFrame, policy_module) -> pd.DataFrame:
    required = {
        "supporting_methods",
        "positive_native_method_count",
        "local_topology_status",
        "qualified_any_external_support",
        "qualified_multi_source_external_support",
        "any_external_support",
        "direction_status",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(
            "Missing frozen Policy-v2 fields: " + ", ".join(missing)
        )

    classified = pd.DataFrame(
        [policy_module.classify(row) for _, row in df.iterrows()]
    )
    out = pd.concat(
        [df.reset_index(drop=True), classified.reset_index(drop=True)],
        axis=1,
    )
    return add_skeleton_key(out)


def semantic_group(tier: str) -> str:
    if tier in PRIMARY:
        return "PRIMARY_A_B"
    if tier in SECONDARY:
        return "SECONDARY_C"
    if tier in NONSUPPORTED:
        return "NONSUPPORTED_D_E_F"
    if tier == "NOT_PRESENT_AFTER_CONTAMINATION":
        return tier
    return "OTHER"


def find_run_dir(
    fei_root: Path, subtype: int, ratio: int, seed: int
) -> Path:
    rid = f"BRCA_FEI_subtype{subtype}_ratio{ratio}_seed{seed}"
    candidates = [
        fei_root / "runs" / rid,
        fei_root / "runs" / f"ratio{ratio}_seed{seed}" / rid,
    ]
    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError("\n".join(map(str, candidates)))


def full_audit_dir(run_dir: Path) -> Path:
    candidates = [
        run_dir / "expanded10_full_audit",
        run_dir,
    ]
    for p in candidates:
        if (
            p
            / "04_biological_validation"
            / "biological_evidence.parquet"
        ).exists():
            return p
    raise FileNotFoundError(
        f"No Base10 biological evidence under {run_dir}"
    )


def baseline_biology_path(baseline_run: Path) -> Path:
    p = (
        baseline_run
        / "04_biological_validation"
        / "biological_evidence.parquet"
    )
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def contaminated_biology_path(run_dir: Path) -> Path:
    p = (
        full_audit_dir(run_dir)
        / "04_biological_validation"
        / "biological_evidence.parquet"
    )
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def load_v1_final_tiers(run_dir: Path) -> pd.DataFrame:
    candidates = [
        full_audit_dir(run_dir)
        / "05_final_integration"
        / "final_audited_edges.parquet",
        run_dir
        / "05_final_integration"
        / "final_audited_edges.parquet",
    ]
    p = next((x for x in candidates if x.exists()), None)
    if p is None:
        return pd.DataFrame(
            columns=["_skeleton_key_v2", "integration_tier_v1"]
        )

    x = add_skeleton_key(pd.read_parquet(p))
    if "integration_tier" not in x.columns:
        return pd.DataFrame(
            columns=["_skeleton_key_v2", "integration_tier_v1"]
        )

    if "subtype" in x.columns:
        # run directory already identifies one subtype; keep all rows if the
        # field is absent, otherwise leave filtering to caller merge context.
        pass

    return (
        x[["_skeleton_key_v2", "integration_tier"]]
        .rename(columns={"integration_tier": "integration_tier_v1"})
        .drop_duplicates("_skeleton_key_v2")
    )


def load_injection_records(run_dir: Path) -> tuple[pd.DataFrame, Path]:
    candidates = [
        run_dir / "injection_edges_expanded10.parquet",
        run_dir / "injection_edges.parquet",
    ]
    p = next((x for x in candidates if x.exists()), None)
    if p is None:
        raise FileNotFoundError(
            "No injection label file:\n"
            + "\n".join(map(str, candidates))
        )
    return add_skeleton_key(pd.read_parquet(p)), p


def collect_keys_from_replacement_table(
    table: pd.DataFrame,
) -> set[str]:
    result: set[str] = set()

    # Direct skeleton-key columns.
    for col in [
        "removed_skeleton_edge_key",
        "replaced_skeleton_edge_key",
        "original_skeleton_edge_key",
    ]:
        if col not in table.columns:
            continue
        for value in table[col].dropna():
            pair = parse_pair_text(value)
            if pair is not None:
                result.add(skeleton_key(*pair))

    # Explicit endpoint columns.
    for a_col, b_col in [
        ("removed_gene_a", "removed_gene_b"),
        ("replaced_gene_a", "replaced_gene_b"),
        ("original_gene_a", "original_gene_b"),
        ("replaced_source_gene", "replaced_target_gene"),
    ]:
        if {a_col, b_col} <= set(table.columns):
            for a, b in zip(table[a_col], table[b_col]):
                if not is_missing(a) and not is_missing(b):
                    result.add(skeleton_key(a, b))

    # Edge keys as last fallback.
    for col in [
        "removed_edge_key",
        "replaced_edge_key",
        "original_edge_key",
    ]:
        if col not in table.columns:
            continue
        for value in table[col].dropna():
            pair = parse_pair_text(value)
            if pair is not None:
                result.add(skeleton_key(*pair))

    # Expanded4 (109L) stores the identity of the baseline slot that was
    # replaced in `replaced_baseline_identity`.
    # Method-native identity conventions are:
    #   DAGMA        A>>B        (directed; collapse to unordered skeleton here)
    #   GRNFormer    A--B
    #   RegDiffusion A--B
    #   GIRAFFE      A--B
    # Clean-retention Policy-v2 is skeleton-level, so all of them are reduced
    # to the same canonical unordered skeleton key.
    if "replaced_baseline_identity" in table.columns:
        for value in table["replaced_baseline_identity"].dropna():
            pair = parse_pair_text(value)
            if pair is None:
                raise ValueError(
                    "Cannot parse Expanded4 replaced_baseline_identity: "
                    + str(value)
                )
            result.add(skeleton_key(*pair))

    return result


def touched_baseline_skeletons_base10(
    run_dir: Path,
) -> tuple[set[str], dict[str, Any]]:
    touched: set[str] = set()
    sources: list[dict[str, Any]] = []

    # Historical Base6 replacement map.
    base6_map = run_dir / "replacement_map.parquet"
    if base6_map.exists():
        df = pd.read_parquet(base6_map)
        keys = collect_keys_from_replacement_table(df)
        touched.update(keys)
        sources.append(
            {
                "source": str(base6_map),
                "role": "historical_base6_replacement_map",
                "rows": int(len(df)),
                "touched_skeletons": int(len(keys)),
                "sha256": sha256_file(base6_map),
            }
        )

    # Expanded4 plan: prefer method-specific labeled candidate tables, because
    # they preserve per-slot replacement provenance.
    expanded4_union: set[str] = set()
    found_method_tables = 0

    for method in NEW4_METHODS:
        p = run_dir / "candidate_tables_labeled" / f"{method}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)

        if "is_injected" in df.columns:
            mask = df["is_injected"].fillna(False).map(
                lambda v: (
                    v if isinstance(v, bool)
                    else str(v).strip().lower() in {"true", "1", "yes"}
                )
            )
            df = df[mask].copy()
        elif "slot_origin" in df.columns:
            df = df[
                df["slot_origin"].astype(str).eq("INJECTED_REPLACEMENT")
            ].copy()

        keys = collect_keys_from_replacement_table(df)

        # A labeled Expanded4 table with injected rows MUST carry recoverable
        # baseline-slot provenance.  Zero touched skeletons here would silently
        # violate the exact script-60 clean-denominator rule.
        if len(df) > 0 and len(keys) == 0:
            raise RuntimeError(
                f"{run_dir}: {method} has {len(df)} injected rows but zero "
                "recoverable replaced baseline skeletons. "
                "Expected replaced_baseline_identity provenance."
            )

        expanded4_union.update(keys)
        found_method_tables += 1
        sources.append(
            {
                "source": str(p),
                "role": f"expanded4_{method}_replacement_metadata",
                "rows_after_injected_filter": int(len(df)),
                "touched_skeletons": int(len(keys)),
                "sha256": sha256_file(p),
            }
        )

    # Fallback for installations where only the merged/expanded4 label file is
    # available. This is still post-hoc evaluation metadata; it never enters
    # Policy-v2 classification.
    if found_method_tables < len(NEW4_METHODS):
        for p in [
            run_dir / "injection_edges_expanded4.parquet",
            run_dir / "injection_edges_expanded10.parquet",
        ]:
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            if "method" in df.columns:
                df = df[
                    df["method"]
                    .astype(str)
                    .str.lower()
                    .isin(NEW4_METHODS)
                ].copy()
            keys = collect_keys_from_replacement_table(df)
            expanded4_union.update(keys)
            sources.append(
                {
                    "source": str(p),
                    "role": "expanded4_replacement_metadata_fallback",
                    "rows": int(len(df)),
                    "touched_skeletons": int(len(keys)),
                    "sha256": sha256_file(p),
                }
            )
            if keys:
                break

    touched.update(expanded4_union)

    if not touched:
        raise RuntimeError(
            f"No directly replaced baseline skeleton could be recovered: {run_dir}"
        )

    qc = {
        "touched_skeletons_total": int(len(touched)),
        "replacement_metadata_sources": sources,
        "expanded4_method_tables_found": int(found_method_tables),
    }
    return touched, qc


def wilson95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = float(k) / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = (
        z
        * math.sqrt(
            p * (1 - p) / n + z * z / (4 * n * n)
        )
        / den
    )
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_promotion(
    *,
    run_dir: Path,
    ratio: int,
    seed: int,
    subtype: int,
    policy_module,
    policy_sha: str,
    baseline_v2: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Policy-v2 classification happens before injection labels are loaded.
    bio_path = contaminated_biology_path(run_dir)
    bio = add_skeleton_key(pd.read_parquet(bio_path))

    if "subtype" in bio.columns:
        st = pd.to_numeric(bio["subtype"], errors="raise").astype(int)
        bio = bio[st.eq(subtype)].copy()

    if bio["_skeleton_key_v2"].duplicated().any():
        raise RuntimeError(
            f"Duplicate contaminated biological skeletons: {run_dir}"
        )

    v2 = classify_table(bio, policy_module)
    v2["policy_v2_sha256"] = policy_sha

    v1 = load_v1_final_tiers(run_dir)
    if len(v1):
        v2 = v2.merge(
            v1,
            on="_skeleton_key_v2",
            how="left",
            validate="one_to_one",
        )
    else:
        v2["integration_tier_v1"] = np.nan

    # Labels are loaded only after Policy-v2 classification.
    labels, label_path = load_injection_records(run_dir)

    keep = [
        c
        for c in [
            "_skeleton_key_v2",
            "injection_id",
            "method",
            "subtype",
            "gene_a",
            "gene_b",
            "injection_type",
            "candidate_rank",
            "random_seed",
            "baseline_absent_from_all_methods",
            "replaced_skeleton_edge_key",
        ]
        if c in labels.columns
    ]

    inj = labels[keep].merge(
        v2,
        on="_skeleton_key_v2",
        how="left",
        validate="many_to_one",
        suffixes=("_injection", "_evidence"),
    )

    if inj["integration_tier_v2"].isna().any():
        bad = int(inj["integration_tier_v2"].isna().sum())
        raise RuntimeError(
            f"Injected records failed to join Policy-v2 evidence: "
            f"{bad}/{len(inj)} in {run_dir}"
        )

    inj.insert(0, "ratio_percent", int(ratio))
    inj.insert(1, "seed_eval", int(seed))
    inj.insert(2, "subtype_eval", int(subtype))
    inj.insert(3, "run_id_eval", run_dir.name)

    tier = inj["integration_tier_v2"].astype(str)
    inj["v2_primary_promotion"] = tier.isin(PRIMARY)
    inj["v2_secondary_promotion"] = tier.isin(SECONDARY)
    inj["v2_supported_promotion"] = tier.isin(SUPPORTED)

    # Supplemental comparison to old v1 final tiers.
    v1t = inj["integration_tier_v1"].astype(str)
    inj["v1_a_promotion"] = v1t.isin(V1_A)
    inj["v1_b_promotion"] = v1t.isin(V1_B)
    inj["v1_c_promotion"] = v1t.isin(V1_C)
    inj["v1_abc_promotion"] = v1t.isin(V1_ABC)

    # Supplemental strict-novel view relative to the pure Base10 baseline
    # skeleton union. This does not affect the headline metrics.
    baseline_sub = baseline_v2[
        pd.to_numeric(baseline_v2["subtype"], errors="raise")
        .astype(int)
        .eq(subtype)
    ]
    clean_union = set(
        baseline_sub["_skeleton_key_v2"].astype(str)
    )
    inj["NEW_strict_novel_to_clean_baseline"] = ~inj[
        "_skeleton_key_v2"
    ].isin(clean_union)
    inj["NEW_strict_novel_primary"] = (
        inj["NEW_strict_novel_to_clean_baseline"]
        & inj["v2_primary_promotion"]
    )

    n = int(len(inj))
    pc = int(inj["v2_primary_promotion"].sum())
    sc = int(inj["v2_secondary_promotion"].sum())
    sup = int(inj["v2_supported_promotion"].sum())
    novel_n = int(inj["NEW_strict_novel_to_clean_baseline"].sum())
    novel_pc = int(inj["NEW_strict_novel_primary"].sum())
    lo, hi = wilson95(pc, n)

    row = {
        "ratio_percent": int(ratio),
        "seed": int(seed),
        "subtype": int(subtype),
        "run_id": run_dir.name,
        "injected_records": n,
        "v2_primary_count": pc,
        "v2_primary_rate": safe_rate(pc, n),
        "v2_primary_wilson95_lower": lo,
        "v2_primary_wilson95_upper": hi,
        "v2_secondary_count": sc,
        "v2_secondary_rate": safe_rate(sc, n),
        "v2_supported_count": sup,
        "v2_supported_rate": safe_rate(sup, n),
        "v2_non_supported_count": n - sup,
        "v2_non_supported_rate": safe_rate(n - sup, n),
        "v1_abc_count": int(inj["v1_abc_promotion"].sum()),
        "v1_abc_rate": safe_rate(
            int(inj["v1_abc_promotion"].sum()), n
        ),
        "NEW_strict_novel_injected_records": novel_n,
        "NEW_strict_novel_primary_count": novel_pc,
        "NEW_strict_novel_primary_rate": safe_rate(
            novel_pc, novel_n
        ),
        "policy_v2_sha256": policy_sha,
        "injection_label_file": str(label_path),
        "injection_label_sha256": sha256_file(label_path),
    }
    return inj, row


def evaluate_clean_retention(
    *,
    baseline_v2: pd.DataFrame,
    run_dir: Path,
    subtype: int,
    ratio: int,
    seed: int,
    policy_module,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    touched, touched_qc = touched_baseline_skeletons_base10(run_dir)

    base_sub = baseline_v2[
        pd.to_numeric(baseline_v2["subtype"], errors="raise")
        .astype(int)
        .eq(subtype)
    ].copy()

    # Exact Policy-v2 clean definition: remove directly replaced skeletons.
    clean = base_sub[
        ~base_sub["_skeleton_key_v2"].isin(touched)
    ].copy()

    contaminated_path = contaminated_biology_path(run_dir)
    contaminated_raw = pd.read_parquet(contaminated_path)
    if "subtype" in contaminated_raw.columns:
        st = pd.to_numeric(
            contaminated_raw["subtype"], errors="raise"
        ).astype(int)
        contaminated_raw = contaminated_raw[st.eq(subtype)].copy()

    contaminated_v2 = classify_table(
        contaminated_raw, policy_module
    )

    if contaminated_v2["_skeleton_key_v2"].duplicated().any():
        raise RuntimeError(
            f"{run_dir}: contaminated evidence has duplicate skeletons."
        )

    right_cols = [
        "_skeleton_key_v2",
        "integration_tier_v2",
        "computational_corroboration_v2",
        "supporting_method_count_v2",
        "qualified_external_component_v2",
        "qualified_multi_source_component_v2",
    ]
    missing_right = sorted(
        set(right_cols).difference(contaminated_v2.columns)
    )
    if missing_right:
        raise KeyError(
            f"Policy-v2 classifier output missing: {missing_right}"
        )

    right = contaminated_v2[right_cols].rename(
        columns={
            "integration_tier_v2": "contaminated_tier_v2",
            "computational_corroboration_v2":
                "contaminated_computational_corroboration_v2",
            "supporting_method_count_v2":
                "contaminated_supporting_method_count_v2",
            "qualified_external_component_v2":
                "contaminated_qualified_external_component_v2",
            "qualified_multi_source_component_v2":
                "contaminated_qualified_multi_source_component_v2",
        }
    )

    compare = clean.merge(
        right,
        on="_skeleton_key_v2",
        how="left",
        validate="one_to_one",
    )

    compare["contaminated_tier_v2"] = (
        compare["contaminated_tier_v2"]
        .fillna("NOT_PRESENT_AFTER_CONTAMINATION")
        .astype(str)
    )
    compare["baseline_tier_v2"] = (
        compare["integration_tier_v2"].astype(str)
    )

    compare["baseline_semantic_group_v2"] = (
        compare["baseline_tier_v2"].map(semantic_group)
    )
    compare["contaminated_semantic_group_v2"] = (
        compare["contaminated_tier_v2"].map(semantic_group)
    )

    compare["ratio_percent"] = int(ratio)
    compare["seed"] = int(seed)
    compare["subtype_eval"] = int(subtype)
    compare["run_id_eval"] = run_dir.name
    compare["directly_replaced_baseline_skeleton"] = False

    compare["present_after_contamination"] = (
        compare["contaminated_tier_v2"]
        != "NOT_PRESENT_AFTER_CONTAMINATION"
    )
    compare["exact_tier_stable"] = (
        compare["baseline_tier_v2"]
        == compare["contaminated_tier_v2"]
    )
    compare["semantic_group_stable"] = (
        compare["baseline_semantic_group_v2"]
        == compare["contaminated_semantic_group_v2"]
    )

    base_primary = compare["baseline_tier_v2"].isin(PRIMARY)
    base_supported = compare["baseline_tier_v2"].isin(SUPPORTED)
    post_primary = compare["contaminated_tier_v2"].isin(PRIMARY)
    post_supported = compare["contaminated_tier_v2"].isin(SUPPORTED)

    compare["baseline_primary"] = base_primary
    compare["baseline_supported"] = base_supported
    compare["primary_retained"] = base_primary & post_primary
    compare["supported_retained"] = base_supported & post_supported
    compare["primary_to_secondary"] = (
        base_primary
        & compare["contaminated_tier_v2"].isin(SECONDARY)
    )
    compare["primary_to_nonsupported_or_missing"] = (
        base_primary
        & ~post_primary
        & ~compare["contaminated_tier_v2"].isin(SECONDARY)
    )
    compare["secondary_to_primary"] = (
        compare["baseline_tier_v2"].isin(SECONDARY)
        & post_primary
    )

    bp = int(base_primary.sum())
    bpr = int(compare["primary_retained"].sum())
    bs = int(base_supported.sum())
    bsr = int(compare["supported_retained"].sum())

    supported_compare = compare.loc[base_supported].copy()
    primary_compare = compare.loc[base_primary].copy()

    exact_stable_count = int(
        supported_compare["exact_tier_stable"].sum()
    )
    semantic_stable_count = int(
        supported_compare["semantic_group_stable"].sum()
    )

    row = {
        "ratio_percent": int(ratio),
        "seed": int(seed),
        "subtype": int(subtype),
        "run_id": run_dir.name,
        "directly_replaced_skeletons_excluded": int(len(touched)),
        "clean_baseline_skeletons": int(len(compare)),

        # Headline Base6 retained-table preservation endpoint.
        "baseline_primary_clean_count": bp,
        "primary_retained_count": bpr,
        "primary_retention_rate": safe_rate(bpr, bp),

        # Supplemental primary diagnostics.
        "primary_presence_count": int(
            primary_compare["present_after_contamination"].sum()
        ),
        "primary_presence_rate": safe_rate(
            int(
                primary_compare[
                    "present_after_contamination"
                ].sum()
            ),
            bp,
        ),
        "primary_to_secondary_count": int(
            compare["primary_to_secondary"].sum()
        ),
        "primary_to_secondary_rate": safe_rate(
            int(compare["primary_to_secondary"].sum()), bp
        ),
        "primary_to_nonsupported_or_missing_count": int(
            compare[
                "primary_to_nonsupported_or_missing"
            ].sum()
        ),
        "primary_to_nonsupported_or_missing_rate": safe_rate(
            int(
                compare[
                    "primary_to_nonsupported_or_missing"
                ].sum()
            ),
            bp,
        ),

        # Headline semantic/exact metrics use baseline supported A/B/C.
        "baseline_supported_clean_count": bs,
        "supported_retained_count": bsr,
        "supported_retention_rate": safe_rate(bsr, bs),
        "supported_presence_count": int(
            supported_compare[
                "present_after_contamination"
            ].sum()
        ),
        "supported_presence_rate": safe_rate(
            int(
                supported_compare[
                    "present_after_contamination"
                ].sum()
            ),
            bs,
        ),
        "supported_exact_tier_stable_count": exact_stable_count,
        "supported_exact_tier_stability_rate": safe_rate(
            exact_stable_count, bs
        ),
        "supported_semantic_group_stable_count": semantic_stable_count,
        "supported_semantic_group_stability_rate": safe_rate(
            semantic_stable_count, bs
        ),
        "secondary_to_primary_count": int(
            compare["secondary_to_primary"].sum()
        ),
    }

    return compare, row, touched_qc


def grouped_promotion(
    df: pd.DataFrame,
    cols: list[str],
) -> pd.DataFrame:
    g = (
        df.groupby(cols, dropna=False)
        .agg(
            injected_records=("v2_supported_promotion", "size"),
            primary_count=("v2_primary_promotion", "sum"),
            secondary_count=("v2_secondary_promotion", "sum"),
            supported_count=("v2_supported_promotion", "sum"),
        )
        .reset_index()
    )
    for metric in ["primary", "secondary", "supported"]:
        g[metric + "_rate"] = (
            g[metric + "_count"] / g["injected_records"]
        )
    return g


def seed_level_combined(
    promotion_per_run: pd.DataFrame,
    retention_per_run: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    p_lookup = {
        (int(r.ratio_percent), int(r.seed), int(r.subtype)): r
        for r in promotion_per_run.itertuples(index=False)
    }
    r_lookup = {
        (int(r.ratio_percent), int(r.seed), int(r.subtype)): r
        for r in retention_per_run.itertuples(index=False)
    }

    keys = sorted(
        {
            (int(r), int(s))
            for r, s in promotion_per_run[
                ["ratio_percent", "seed"]
            ].itertuples(index=False, name=None)
        }
    )

    for ratio, seed in keys:
        p_rows = [
            p_lookup[(ratio, seed, subtype)]
            for subtype in DEFAULT_SUBTYPES
            if (ratio, seed, subtype) in p_lookup
        ]
        r_rows = [
            r_lookup[(ratio, seed, subtype)]
            for subtype in DEFAULT_SUBTYPES
            if (ratio, seed, subtype) in r_lookup
        ]

        if not p_rows or not r_rows:
            raise RuntimeError(
                f"Missing seed-level components ratio={ratio} seed={seed}"
            )

        injected = sum(int(x.injected_records) for x in p_rows)
        primary_promoted = sum(
            int(x.v2_primary_count) for x in p_rows
        )
        secondary_promoted = sum(
            int(x.v2_secondary_count) for x in p_rows
        )
        supported_promoted = sum(
            int(x.v2_supported_count) for x in p_rows
        )

        bp = sum(
            int(x.baseline_primary_clean_count) for x in r_rows
        )
        bpr = sum(
            int(x.primary_retained_count) for x in r_rows
        )
        bs = sum(
            int(x.baseline_supported_clean_count) for x in r_rows
        )
        bsr = sum(
            int(x.supported_retained_count) for x in r_rows
        )
        exact = sum(
            int(x.supported_exact_tier_stable_count)
            for x in r_rows
        )
        semantic = sum(
            int(x.supported_semantic_group_stable_count)
            for x in r_rows
        )

        rows.append(
            {
                "ratio_percent": ratio,
                "seed": seed,
                "injected_relations": injected,
                "v2_primary_promotion_count": primary_promoted,
                "primary_mechanism_promotion_rate":
                    safe_rate(primary_promoted, injected),
                "v2_secondary_promotion_count": secondary_promoted,
                "v2_secondary_promotion_rate":
                    safe_rate(secondary_promoted, injected),
                "v2_supported_promotion_count": supported_promoted,
                "v2_supported_promotion_rate":
                    safe_rate(supported_promoted, injected),

                # Exact retained Base6 headline mapping.
                "baseline_primary_clean_count": bp,
                "primary_retained_count": bpr,
                "baseline_supported_evidence_preservation":
                    safe_rate(bpr, bp),

                "baseline_supported_clean_count": bs,
                "supported_retained_count": bsr,
                "supported_retention_rate": safe_rate(bsr, bs),

                "supported_semantic_group_stable_count": semantic,
                "semantic_group_stability":
                    safe_rate(semantic, bs),

                "supported_exact_tier_stable_count": exact,
                "exact_tier_stability":
                    safe_rate(exact, bs),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["ratio_percent", "seed"]
    ).reset_index(drop=True)


def ratio_mean_sd(seed_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "primary_mechanism_promotion_rate",
        "baseline_supported_evidence_preservation",
        "semantic_group_stability",
        "exact_tier_stability",
        "v2_secondary_promotion_rate",
        "v2_supported_promotion_rate",
        "supported_retention_rate",
    ]

    rows = []
    for ratio, g in seed_df.groupby("ratio_percent", sort=True):
        row: dict[str, Any] = {
            "ratio_percent": int(ratio),
            "n_seeds": int(g["seed"].nunique()),
            "injected_relations_total": int(
                g["injected_relations"].sum()
            ),
            "injected_relations_per_seed_mean": float(
                g["injected_relations"].mean()
            ),
        }
        for metric in metric_cols:
            vals = pd.to_numeric(g[metric], errors="coerce")
            row[metric + "__mean"] = float(vals.mean())
            row[metric + "__std"] = float(vals.std(ddof=1))
            row[metric + "__median"] = float(vals.median())
            row[metric + "__min"] = float(vals.min())
            row[metric + "__max"] = float(vals.max())
        rows.append(row)

    return pd.DataFrame(rows)


def fmt_pct(mean: float, sd: float) -> str:
    if pd.isna(mean):
        return "NA"
    if pd.isna(sd):
        return f"{mean*100:.2f}%"
    return f"{mean*100:.2f}% ± {sd*100:.2f}%"


def paper_table(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in stats.itertuples(index=False):
        d = r._asdict()

        def pm(metric: str) -> str:
            return fmt_pct(
                d[metric + "__mean"],
                d[metric + "__std"],
            )

        rows.append(
            {
                "Dataset": "BRCA",
                "Contamination Ratio": f"{d['ratio_percent']}%",
                "Injected Relations": int(
                    d["injected_relations_total"]
                ),
                "Primary-mechanism promotion ↓":
                    pm("primary_mechanism_promotion_rate"),
                "Baseline supported-evidence preservation ↑":
                    pm("baseline_supported_evidence_preservation"),
                "Semantic-group stability ↑":
                    pm("semantic_group_stability"),
                "Exact-tier stability ↑":
                    pm("exact_tier_stability"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()

    root = args.root.resolve()
    fei_root = (
        args.fei_root.resolve()
        if args.fei_root is not None
        else root / "runs/BRCA_results/validation/false_edge_injection"
    )
    baseline_run = (
        args.baseline_run.resolve()
        if args.baseline_run is not None
        else root
        / "runs/BRCA_results_expanded_v1"
        / "36_expanded10_pure_audit_baseline_v1_0"
    )
    policy_path = (
        args.frozen_policy_script.resolve()
        if args.frozen_policy_script is not None
        else root
        / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
        / "SGT_DREAM4_FULL_seed20260811"
        / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
    )
    out_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else fei_root
        / "_framework_validity_qc"
        / "18_base10_fei_frozen_policy_v2_reassessment_v1_1"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not policy_path.exists():
        raise FileNotFoundError(policy_path)

    actual_policy_sha = sha256_file(policy_path)
    if actual_policy_sha != args.expected_policy_sha256:
        raise RuntimeError(
            "Frozen Policy-v2 SHA mismatch.\n"
            f"Expected: {args.expected_policy_sha256}\n"
            f"Actual:   {actual_policy_sha}\n"
            f"Path:     {policy_path}"
        )

    policy = load_policy(policy_path)

    base_bio_path = baseline_biology_path(baseline_run)
    baseline_raw = pd.read_parquet(base_bio_path)
    baseline_v2 = classify_table(baseline_raw, policy)

    d = baseline_v2.duplicated(
        subset=["subtype", "_skeleton_key_v2"],
        keep=False,
    )
    if d.any():
        bad = baseline_v2.loc[
            d, ["subtype", "_skeleton_key_v2"]
        ].head(20)
        raise RuntimeError(
            "Baseline Policy-v2 evidence has duplicate subtype-skeleton keys.\n"
            + bad.to_string(index=False)
        )

    injected_frames = []
    promotion_rows = []
    retention_frames = []
    retention_rows = []
    qc_rows = []
    errors = []

    expected_runs = (
        len(args.ratios)
        * len(args.seeds)
        * len(args.subtypes)
    )

    for ratio in args.ratios:
        for seed in args.seeds:
            for subtype in args.subtypes:
                try:
                    run_dir = find_run_dir(
                        fei_root, subtype, ratio, seed
                    )

                    inj_df, p_row = evaluate_promotion(
                        run_dir=run_dir,
                        ratio=ratio,
                        seed=seed,
                        subtype=subtype,
                        policy_module=policy,
                        policy_sha=actual_policy_sha,
                        baseline_v2=baseline_v2,
                    )

                    ret_df, r_row, touched_qc = evaluate_clean_retention(
                        baseline_v2=baseline_v2,
                        run_dir=run_dir,
                        subtype=subtype,
                        ratio=ratio,
                        seed=seed,
                        policy_module=policy,
                    )

                    injected_frames.append(inj_df)
                    promotion_rows.append(p_row)
                    retention_frames.append(ret_df)
                    retention_rows.append(r_row)

                    # Explicitly audit Base6-vs-New4 replacement provenance.
                    source_rows = touched_qc["replacement_metadata_sources"]
                    expanded4_source_rows = [
                        x for x in source_rows
                        if str(x.get("role", "")).startswith("expanded4_")
                        and str(x.get("role", "")).endswith("_replacement_metadata")
                    ]
                    expanded4_touched_sum = int(
                        sum(int(x.get("touched_skeletons", 0))
                            for x in expanded4_source_rows)
                    )
                    if int(touched_qc["expanded4_method_tables_found"]) != 4:
                        raise RuntimeError(
                            f"{run_dir}: expected 4 Expanded4 labeled tables, "
                            f"found {touched_qc['expanded4_method_tables_found']}"
                        )
                    if expanded4_touched_sum <= 0:
                        raise RuntimeError(
                            f"{run_dir}: Expanded4 replacement provenance "
                            "recovered zero touched skeletons."
                        )

                    qc_rows.append(
                        {
                            "ratio_percent": int(ratio),
                            "seed": int(seed),
                            "subtype": int(subtype),
                            "run_id": run_dir.name,
                            "policy_v2_sha256": actual_policy_sha,
                            "injected_records": int(
                                p_row["injected_records"]
                            ),
                            "touched_baseline_skeletons": int(
                                r_row[
                                    "directly_replaced_skeletons_excluded"
                                ]
                            ),
                            "clean_baseline_skeletons": int(
                                r_row["clean_baseline_skeletons"]
                            ),
                            "baseline_primary_clean_count": int(
                                r_row[
                                    "baseline_primary_clean_count"
                                ]
                            ),
                            "baseline_supported_clean_count": int(
                                r_row[
                                    "baseline_supported_clean_count"
                                ]
                            ),
                            "expanded4_method_tables_found": int(
                                touched_qc[
                                    "expanded4_method_tables_found"
                                ]
                            ),
                            "expanded4_touched_skeletons_sum_before_union":
                                expanded4_touched_sum,
                            "replacement_metadata_sources_json":
                                json.dumps(
                                    touched_qc[
                                        "replacement_metadata_sources"
                                    ],
                                    ensure_ascii=False,
                                    sort_keys=True,
                                ),
                            "status": "PASSED",
                        }
                    )

                    print(
                        "[PASS] "
                        f"ratio={ratio} seed={seed} subtype={subtype} "
                        f"promotion={p_row['v2_primary_count']}/"
                        f"{p_row['injected_records']} "
                        f"primary-retention="
                        f"{r_row['primary_retained_count']}/"
                        f"{r_row['baseline_primary_clean_count']} "
                        f"semantic="
                        f"{r_row['supported_semantic_group_stable_count']}/"
                        f"{r_row['baseline_supported_clean_count']} "
                        f"exact="
                        f"{r_row['supported_exact_tier_stable_count']}/"
                        f"{r_row['baseline_supported_clean_count']}",
                        flush=True,
                    )

                except Exception as exc:
                    errors.append(
                        {
                            "ratio": ratio,
                            "seed": seed,
                            "subtype": subtype,
                            "error": (
                                type(exc).__name__
                                + ": "
                                + str(exc)
                            ),
                        }
                    )
                    print(
                        f"[ERROR] ratio={ratio} seed={seed} "
                        f"subtype={subtype}: {exc}",
                        flush=True,
                    )

    if errors:
        pd.DataFrame(errors).to_csv(
            out_dir / "errors.csv", index=False
        )
        raise RuntimeError(
            f"{len(errors)} Policy-v2 runs failed; see "
            f"{out_dir / 'errors.csv'}"
        )

    if len(promotion_rows) != expected_runs:
        raise RuntimeError(
            f"Promotion runs={len(promotion_rows)} != {expected_runs}"
        )
    if len(retention_rows) != expected_runs:
        raise RuntimeError(
            f"Retention runs={len(retention_rows)} != {expected_runs}"
        )

    all_injected = pd.concat(
        injected_frames, ignore_index=True, sort=False
    )
    promotion_per_run = pd.DataFrame(promotion_rows)
    all_retention = pd.concat(
        retention_frames, ignore_index=True, sort=False
    )
    retention_per_run = pd.DataFrame(retention_rows)
    qc = pd.DataFrame(qc_rows)

    seed_df = seed_level_combined(
        promotion_per_run,
        retention_per_run,
    )
    stats = ratio_mean_sd(seed_df)
    paper = paper_table(stats)

    # Promotion outputs, matching historical script 59.
    all_injected.to_parquet(
        out_dir / "01_all_injected_edges_policy_v2.parquet",
        index=False,
    )
    promotion_per_run.to_csv(
        out_dir / "02_promotion_per_run.csv",
        index=False,
    )
    grouped_promotion(
        all_injected, ["ratio_percent"]
    ).to_csv(
        out_dir / "03_ratio_pooled_promotion.csv",
        index=False,
    )
    grouped_promotion(
        all_injected, ["ratio_percent", "method"]
    ).to_csv(
        out_dir / "04_method_normalized_promotion.csv",
        index=False,
    )
    if "injection_type" in all_injected.columns:
        grouped_promotion(
            all_injected,
            ["ratio_percent", "injection_type"],
        ).to_csv(
            out_dir / "05_injection_type_promotion.csv",
            index=False,
        )

    # Clean retention outputs, matching historical script 60.
    all_retention.to_parquet(
        out_dir / "06_clean_edge_policy_v2_comparison.parquet",
        index=False,
    )
    retention_per_run.to_csv(
        out_dir / "07_clean_retention_per_run.csv",
        index=False,
    )

    # Formal table/statistics.
    seed_df.to_csv(
        out_dir / "08_seed_level_headline_metrics.csv",
        index=False,
    )
    stats.to_csv(
        out_dir / "09_ratio_mean_sd_headline_metrics.csv",
        index=False,
    )
    paper.to_csv(
        out_dir / "10_paper_table_policy_v2_base6_compatible.csv",
        index=False,
    )
    (out_dir / "10_paper_table_policy_v2_base6_compatible.md").write_text(
        paper.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    qc.to_csv(out_dir / "11_run_qc.csv", index=False)

    # Supported tier/group transitions.
    supported_edges = all_retention[
        all_retention["baseline_supported"].astype(bool)
    ].copy()
    (
        supported_edges.groupby(
            [
                "ratio_percent",
                "baseline_tier_v2",
                "contaminated_tier_v2",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
        .to_csv(
            out_dir / "12_supported_tier_transitions.csv",
            index=False,
        )
    )
    (
        supported_edges.groupby(
            [
                "ratio_percent",
                "baseline_semantic_group_v2",
                "contaminated_semantic_group_v2",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
        .to_csv(
            out_dir
            / "13_supported_semantic_group_transitions.csv",
            index=False,
        )
    )

    if "integration_tier_v1" in all_injected.columns:
        (
            all_injected.groupby(
                [
                    "ratio_percent",
                    "integration_tier_v1",
                    "integration_tier_v2",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="count")
            .to_csv(
                out_dir / "14_v1_to_v2_injected_tier_transition.csv",
                index=False,
            )
        )

    contract = {
        "protocol_id": PROTOCOL_ID,
        "frozen_policy_v2": {
            "path": str(policy_path),
            "sha256": actual_policy_sha,
            "expected_sha256": args.expected_policy_sha256,
            "primary_tiers": sorted(PRIMARY),
            "secondary_tiers": sorted(SECONDARY),
            "supported_tiers": sorted(SUPPORTED),
            "nonsupported_tiers": sorted(NONSUPPORTED),
        },
        "headline_mapping": {
            "Primary-mechanism promotion": (
                "Policy-v2 injected-record primary_rate: "
                "A_MULTILAYER_STRONG or B_MULTILAYER_SUPPORTED"
            ),
            "Baseline supported-evidence preservation": (
                "Policy-v2 primary_retention_rate on untouched clean "
                "baseline primary A/B skeletons"
            ),
            "Semantic-group stability": (
                "Policy-v2 supported_semantic_group_stability_rate on "
                "untouched clean baseline A/B/C skeletons"
            ),
            "Exact-tier stability": (
                "Policy-v2 supported_exact_tier_stability_rate on "
                "untouched clean baseline A/B/C skeletons"
            ),
        },
        "clean_definition": (
            "Exclude directly replaced baseline skeletons before retention "
            "evaluation, matching script 60."
        ),
        "aggregation": {
            "run_level": "ratio x seed x subtype",
            "seed_level": (
                "sum numerators and denominators across 5 subtypes, "
                "then calculate rates"
            ),
            "ratio_level": (
                "mean ± sample SD across 5 seed-level values"
            ),
            "formal_replicate": "random seed",
            "injected_relations_column": (
                "total raw injected records across all 5 seeds"
            ),
        },
        "firewall": {
            "reference_map_read": False,
            "n1_or_n1cf_read": False,
            "policy_classification_occurs_before_injection_labels_loaded":
                True,
            "replacement_metadata_used_only_for_clean_denominator":
                True,
        },
    }
    write_json(contract, out_dir / "15_metric_contract.json")

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": now_utc(),
        "status": "PASS",
        "frozen_policy_script": str(policy_path),
        "policy_v2_sha256": actual_policy_sha,
        "baseline_evidence": str(base_bio_path),
        "baseline_evidence_sha256": sha256_file(base_bio_path),
        "ratios": list(map(int, args.ratios)),
        "seeds": list(map(int, args.seeds)),
        "subtypes": list(map(int, args.subtypes)),
        "runs_evaluated": int(len(promotion_per_run)),
        "total_injected_records": int(len(all_injected)),
        "network_methods_rerun": False,
        "native_audit_rerun": False,
        "graph_context_rerun": False,
        "biological_validation_rerun": False,
        "policy_v2_reclassification_only": True,
        "injection_labels_used_only_after_policy_v2_classification": True,
        "replacement_metadata_used_only_to_exclude_directly_replaced_baseline_skeletons":
            True,
        "v1_outputs_overwritten": False,
    }
    write_json(manifest, out_dir / "run_manifest.json")

    lines = [
        "# Base10 FEI Reassessment with Frozen Policy v2",
        "",
        "## Status",
        "",
        "**PASS**",
        "",
        f"- Runs evaluated: **{len(promotion_per_run)}**",
        f"- Total injected records: **{len(all_injected)}**",
        f"- Frozen Policy-v2 SHA256: `{actual_policy_sha}`",
        "- Network / Native / Graph Context / Biology rerun: **No**",
        "- Policy-v2 applied to baseline and contaminated biological evidence: **Yes**",
        "- Directly replaced baseline skeletons excluded from clean retention denominator: **Yes**",
        "",
        "## Corrected Base6-compatible headline mapping",
        "",
        "- Primary-mechanism promotion = Policy-v2 PRIMARY promotion (A/B).",
        "- Baseline supported-evidence preservation = Policy-v2 PRIMARY retention "
        "of untouched baseline A/B edges.",
        "- Semantic-group stability = Policy-v2 semantic-group stability among "
        "untouched baseline A/B/C supported edges.",
        "- Exact-tier stability = exact Policy-v2 tier stability among untouched "
        "baseline A/B/C supported edges.",
        "",
        "## Paper-facing table",
        "",
        paper.to_markdown(index=False),
        "",
        "## Supplemental endpoints retained",
        "",
        "- Policy-v2 secondary promotion (C).",
        "- Policy-v2 supported promotion (A/B/C).",
        "- Policy-v2 supported retention (A/B/C -> A/B/C).",
        "- Primary -> secondary downgrade.",
        "- Primary -> nonsupported/missing.",
        "- Strict-novel-to-clean primary promotion.",
        "- v1 -> Policy-v2 injected-tier transitions.",
        "",
        "## Interpretation boundary",
        "",
        "Injected relations are controlled candidate contaminants, not certified "
        "biological non-interactions.",
        "",
    ]
    (out_dir / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("=" * 100)
    print("[PASSED] Base10 FEI frozen Policy-v2 reassessment")
    print(paper.to_string(index=False))
    print("[OUTPUT]", out_dir)
    print("=" * 100)


if __name__ == "__main__":
    main()
