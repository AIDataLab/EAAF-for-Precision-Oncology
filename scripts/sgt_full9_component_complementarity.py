#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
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

STEP115 = (
    RUN
    / "93_end_to_end_ablation"
    / "full9_multiseed_module_ablation_v1_2"
)

TRUTH = RUN / "90_ground_truth_private/truth_pair_universe.parquet"

OUT_DEFAULT = (
    RUN
    / "94_component_complementarity"
    / "full9_multiseed_component_overlap_v1_0"
)

SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
HOLDOUTS = [1, 2, 3, 4]

BASE_COMPONENT_VARIANTS = {
    "N": "native_only",
    "C": "context_only",
    "E": "external_only",
}

PATTERN_ORDER = [
    "000",
    "100",
    "010",
    "001",
    "110",
    "101",
    "011",
    "111",
]

PATTERN_LABELS = {
    "000": "No component support",
    "100": "Native only",
    "010": "Context only",
    "001": "External only / secondary",
    "110": "Native + Context, no External",
    "101": "Native-unique Primary rescue",
    "011": "Context-unique Primary rescue",
    "111": "Native + Context redundant Primary",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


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
        a_col, b_col = "skeleton_gene_a", "skeleton_gene_b"
    elif {"gene_a", "gene_b"} <= set(out.columns):
        a_col, b_col = "gene_a", "gene_b"
    elif {"pair_gene1", "pair_gene2"} <= set(out.columns):
        a_col, b_col = "pair_gene1", "pair_gene2"
    else:
        raise KeyError(
            "Cannot resolve pair columns: "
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


def variant_path(seed: int, variant: str) -> Path:
    return (
        STEP115
        / f"seed_{seed}"
        / variant
        / "final_primary_selection.parquet"
    )


def build_manifest_path(seed: int) -> Path:
    return (
        STEP115
        / f"seed_{seed}"
        / "seed_build_manifest.json"
    )


def safe_rate(num: float | int, den: float | int) -> float:
    if den == 0:
        return float("nan")
    return float(num / den)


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
    return f"{mean * 100:.2f} ± {sd * 100:.2f}%"


def fmt_x(mean: float, sd: float) -> str:
    return f"{mean:.2f} ± {sd:.2f}×"


# Preflight

def command_preflight(args) -> None:
    out_dir = args.out_dir.resolve()
    errors = []
    rows = []

    if not STEP115.exists():
        errors.append(f"Missing Step115 v1.2 root: {STEP115}")
    if not TRUTH.exists():
        errors.append(f"Missing private truth path: {TRUTH}")

    step115_validation = STEP115 / "03_aggregate/validation.json"
    if not step115_validation.exists():
        errors.append(
            f"Missing Step115 aggregate validation: {step115_validation}"
        )
    else:
        meta = read_json(step115_validation)
        if str(meta.get("status", "")).upper() not in {"PASS", "PASSED"}:
            errors.append("Step115 aggregate validation is not PASS")

    for seed in args.seeds:
        seed_meta_path = build_manifest_path(seed)
        if not seed_meta_path.exists():
            errors.append(
                f"seed={seed}: missing build manifest {seed_meta_path}"
            )
            continue

        seed_meta = read_json(seed_meta_path)
        if str(seed_meta.get("status", "")).upper() not in {"PASS", "PASSED"}:
            errors.append(
                f"seed={seed}: Step115 seed build manifest not PASS"
            )

        item = {
            "seed": seed,
            "status": "PASS",
        }

        for component, variant in BASE_COMPONENT_VARIANTS.items():
            path = variant_path(seed, variant)
            if not path.exists():
                errors.append(
                    f"seed={seed}: missing {variant}: {path}"
                )
            else:
                item[f"{variant}_sha256"] = sha256_file(path)

        candidate = variant_path(seed, "candidate_only")
        full = variant_path(seed, "full")
        for label, path in [
            ("candidate_only", candidate),
            ("full", full),
        ]:
            if not path.exists():
                errors.append(
                    f"seed={seed}: missing {label}: {path}"
                )
            else:
                item[f"{label}_sha256"] = sha256_file(path)

        rows.append(item)

    payload = {
        "protocol": "FULL9_SGT_COMPONENT_COMPLEMENTARITY_V1_0",
        "created_at_utc": now(),
        "status": "PASS" if not errors else "FAIL",
        "source_step115": str(STEP115),
        "seeds": args.seeds,
        "holdout_conditions": HOLDOUTS,
        "truth_path_exists": TRUTH.exists(),
        "truth_content_read": False,
        "patterns": {
            p: PATTERN_LABELS[p]
            for p in PATTERN_ORDER
        },
        "errors": errors,
    }

    write_json(
        payload,
        out_dir / "00_preflight/preflight.json",
    )
    pd.DataFrame(rows).to_csv(
        out_dir / "00_preflight/source_files.csv",
        index=False,
    )

    if errors:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        raise RuntimeError(
            "Preflight failed:\n- " + "\n- ".join(errors)
        )

    print("[PASS] Full9 component complementarity preflight")
    print("[SEEDS]", args.seeds)
    print("[HOLDOUTS]", HOLDOUTS)
    print("[TRUTH CONTENT READ] False")


# Truth-blind overlap build

def selected_flag(path: Path, flag_name: str) -> pd.DataFrame:
    df = add_key(pd.read_parquet(path))
    if "selected_primary" not in df.columns:
        raise KeyError(
            f"{path} missing selected_primary"
        )
    if df.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            f"{path} has duplicate subtype/pair keys"
        )
    out = df[
        ["subtype", "_pair_key", "selected_primary"]
    ].copy()
    out = out.rename(
        columns={"selected_primary": flag_name}
    )
    out[flag_name] = out[flag_name].map(to_bool)
    return out


def candidate_identity(seed: int) -> pd.DataFrame:
    path = variant_path(seed, "candidate_only")
    df = add_key(pd.read_parquet(path))
    if df.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            f"seed={seed}: candidate_only has duplicate keys"
        )

    cols = [
        "subtype",
        "_pair_key",
    ]
    for c in [
        "skeleton_gene_a",
        "skeleton_gene_b",
    ]:
        if c in df.columns:
            cols.append(c)

    out = df[cols].copy()
    out["candidate_selected"] = True
    return out


def pattern_code(n: bool, c: bool, e: bool) -> str:
    return f"{int(n)}{int(c)}{int(e)}"


def build_seed_overlap(
    seed: int,
    out_dir: Path,
    resume: bool,
) -> None:
    target = (
        out_dir
        / "01_truth_blind_overlap"
        / f"seed_{seed}_component_patterns.parquet"
    )
    if resume and target.exists():
        print(f"[SKIP] seed={seed} overlap exists")
        return

    base = candidate_identity(seed)

    n = selected_flag(
        variant_path(seed, "native_only"),
        "N_native",
    )
    c = selected_flag(
        variant_path(seed, "context_only"),
        "C_context",
    )
    e = selected_flag(
        variant_path(seed, "external_only"),
        "E_external",
    )

    merged = (
        base.merge(
            n,
            on=["subtype", "_pair_key"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            c,
            on=["subtype", "_pair_key"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            e,
            on=["subtype", "_pair_key"],
            how="left",
            validate="one_to_one",
        )
    )

    for col in [
        "N_native",
        "C_context",
        "E_external",
    ]:
        if merged[col].isna().any():
            raise RuntimeError(
                f"seed={seed}: component selection missing candidate keys "
                f"for {col}"
            )
        merged[col] = merged[col].astype(bool)

    merged["pattern"] = [
        pattern_code(nv, cv, ev)
        for nv, cv, ev in zip(
            merged["N_native"],
            merged["C_context"],
            merged["E_external"],
        )
    ]
    merged["pattern_label"] = merged["pattern"].map(
        PATTERN_LABELS
    )

    # Derived scientific groups.
    merged["full_primary_from_components"] = (
        merged["E_external"]
        & (
            merged["N_native"]
            | merged["C_context"]
        )
    )

    merged["native_unique_primary_rescue"] = (
        merged["E_external"]
        & merged["N_native"]
        & ~merged["C_context"]
    )
    merged["context_unique_primary_rescue"] = (
        merged["E_external"]
        & ~merged["N_native"]
        & merged["C_context"]
    )
    merged["redundant_native_context_primary"] = (
        merged["E_external"]
        & merged["N_native"]
        & merged["C_context"]
    )
    merged["external_secondary_no_computational"] = (
        merged["E_external"]
        & ~merged["N_native"]
        & ~merged["C_context"]
    )
    merged["computational_only_no_external"] = (
        ~merged["E_external"]
        & (
            merged["N_native"]
            | merged["C_context"]
        )
    )
    merged["unsupported_by_all_three"] = (
        ~merged["N_native"]
        & ~merged["C_context"]
        & ~merged["E_external"]
    )

    # Exact QC against Step115 Full.
    full = selected_flag(
        variant_path(seed, "full"),
        "full_selected_step115",
    )
    merged = merged.merge(
        full,
        on=["subtype", "_pair_key"],
        how="left",
        validate="one_to_one",
    )
    if merged["full_selected_step115"].isna().any():
        raise RuntimeError(
            f"seed={seed}: Full selection missing candidate keys"
        )
    mismatch = (
        merged["full_primary_from_components"]
        != merged["full_selected_step115"]
    )
    if mismatch.any():
        raise RuntimeError(
            f"seed={seed}: component-derived Full mismatch rows="
            f"{int(mismatch.sum())}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(target, index=False)

    counts = (
        merged["pattern"]
        .value_counts()
        .reindex(PATTERN_ORDER, fill_value=0)
    )

    write_json(
        {
            "protocol": "FULL9_SGT_COMPONENT_COMPLEMENTARITY_V1_0",
            "created_at_utc": now(),
            "status": "PASS",
            "seed": seed,
            "truth_content_read": False,
            "candidate_rows": int(len(merged)),
            "pattern_counts": {
                p: int(counts.loc[p])
                for p in PATTERN_ORDER
            },
            "full_component_vs_step115_mismatch_rows": 0,
            "output": str(target),
        },
        out_dir
        / "01_truth_blind_overlap"
        / f"seed_{seed}_build_manifest.json",
    )

    print(
        f"[PASS] seed={seed} truth-blind overlap rows={len(merged)}"
    )


def command_build(args) -> None:
    out_dir = args.out_dir.resolve()
    preflight = out_dir / "00_preflight/preflight.json"

    if not preflight.exists():
        command_preflight(args)

    if read_json(preflight).get("status") != "PASS":
        raise RuntimeError("Preflight is not PASS")

    for seed in args.seeds:
        build_seed_overlap(
            seed,
            out_dir,
            args.resume,
        )

    write_json(
        {
            "protocol": "FULL9_SGT_COMPONENT_COMPLEMENTARITY_V1_0",
            "created_at_utc": now(),
            "status": "PASS",
            "seeds": args.seeds,
            "truth_content_read": False,
            "full_selection_exactly_reconstructed_from_N_C_E": True,
            "definitions": {
                "N": "Native-only selected",
                "C": "Context-only selected after Native removal/recompute",
                "E": "External-only qualified support",
                "Full": "E AND (N OR C)",
                "Native_unique_primary_rescue": "E AND N AND NOT C",
                "Context_unique_primary_rescue": "E AND C AND NOT N",
                "Redundant_primary": "E AND N AND C",
                "External_secondary": "E AND NOT N AND NOT C",
            },
        },
        out_dir / "01_truth_blind_overlap/build_manifest.json",
    )

    print("[PASS] component-overlap truth-blind build")
    print("[TRUTH CONTENT READ] False")


# Truth evaluation

def pattern_metrics(group: pd.DataFrame) -> pd.DataFrame:
    rows = []

    candidate_total = len(group)
    candidate_true = int(group["is_true_skeleton_edge"].sum())
    candidate_nontruth = candidate_total - candidate_true

    ext_true = int(
        (
            group["E_external"]
            & group["is_true_skeleton_edge"]
        ).sum()
    )
    full_true = int(
        (
            group["full_primary_from_components"]
            & group["is_true_skeleton_edge"]
        ).sum()
    )

    for pattern in PATTERN_ORDER:
        sub = group[group["pattern"].eq(pattern)]
        total = len(sub)
        true = int(sub["is_true_skeleton_edge"].sum())
        nontruth = total - true

        rows.append(
            {
                "pattern": pattern,
                "pattern_label": PATTERN_LABELS[pattern],
                "edge_count": int(total),
                "true_edge_count": true,
                "nontruth_edge_count": nontruth,
                "pattern_precision": safe_rate(true, total),
                "candidate_edge_fraction": safe_rate(
                    total,
                    candidate_total,
                ),
                "candidate_true_fraction": safe_rate(
                    true,
                    candidate_true,
                ),
                "candidate_nontruth_fraction": safe_rate(
                    nontruth,
                    candidate_nontruth,
                ),
                "external_supported_true_fraction": (
                    safe_rate(true, ext_true)
                    if pattern[2] == "1"
                    else float("nan")
                ),
                "full_primary_true_fraction": (
                    safe_rate(true, full_true)
                    if pattern in {"101", "011", "111"}
                    else float("nan")
                ),
            }
        )

    return pd.DataFrame(rows)


def pairwise_overlap_metrics(group: pd.DataFrame) -> dict[str, float]:
    n = group["N_native"].astype(bool)
    c = group["C_context"].astype(bool)
    e = group["E_external"].astype(bool)
    truth = group["is_true_skeleton_edge"].astype(bool)

    def jaccard(a: pd.Series, b: pd.Series) -> float:
        inter = int((a & b).sum())
        union = int((a | b).sum())
        return safe_rate(inter, union)

    def true_jaccard(a: pd.Series, b: pd.Series) -> float:
        at = a & truth
        bt = b & truth
        inter = int((at & bt).sum())
        union = int((at | bt).sum())
        return safe_rate(inter, union)

    return {
        "N_fraction": float(n.mean()),
        "C_fraction": float(c.mean()),
        "E_fraction": float(e.mean()),
        "N_C_jaccard": jaccard(n, c),
        "N_E_jaccard": jaccard(n, e),
        "C_E_jaccard": jaccard(c, e),
        "N_C_true_jaccard": true_jaccard(n, c),
        "N_E_true_jaccard": true_jaccard(n, e),
        "C_E_true_jaccard": true_jaccard(c, e),
        "N_C_E_triple_fraction": float((n & c & e).mean()),
    }


def rescue_metrics(group: pd.DataFrame) -> dict[str, float]:
    truth = group["is_true_skeleton_edge"].astype(bool)
    nontruth = ~truth

    ext_true = group["E_external"] & truth
    full_true = group["full_primary_from_components"] & truth

    n_unique_true = (
        group["native_unique_primary_rescue"] & truth
    )
    c_unique_true = (
        group["context_unique_primary_rescue"] & truth
    )
    both_true = (
        group["redundant_native_context_primary"] & truth
    )
    secondary_true = (
        group["external_secondary_no_computational"] & truth
    )

    n_unique_nontruth = (
        group["native_unique_primary_rescue"] & nontruth
    )
    c_unique_nontruth = (
        group["context_unique_primary_rescue"] & nontruth
    )
    both_nontruth = (
        group["redundant_native_context_primary"] & nontruth
    )
    secondary_nontruth = (
        group["external_secondary_no_computational"] & nontruth
    )

    candidate_true_n = int(truth.sum())
    ext_true_n = int(ext_true.sum())
    full_true_n = int(full_true.sum())

    return {
        "candidate_true_edges": candidate_true_n,
        "external_supported_true_edges": ext_true_n,
        "full_primary_true_edges": full_true_n,

        "native_unique_primary_true_edges": int(n_unique_true.sum()),
        "context_unique_primary_true_edges": int(c_unique_true.sum()),
        "redundant_primary_true_edges": int(both_true.sum()),
        "external_secondary_true_edges": int(secondary_true.sum()),

        "native_unique_share_of_full_primary_true": safe_rate(
            int(n_unique_true.sum()),
            full_true_n,
        ),
        "context_unique_share_of_full_primary_true": safe_rate(
            int(c_unique_true.sum()),
            full_true_n,
        ),
        "redundant_share_of_full_primary_true": safe_rate(
            int(both_true.sum()),
            full_true_n,
        ),

        "external_secondary_share_of_external_true": safe_rate(
            int(secondary_true.sum()),
            ext_true_n,
        ),
        "full_primary_share_of_external_true": safe_rate(
            full_true_n,
            ext_true_n,
        ),

        "native_unique_precision": safe_rate(
            int(n_unique_true.sum()),
            int(n_unique_true.sum()) + int(n_unique_nontruth.sum()),
        ),
        "context_unique_precision": safe_rate(
            int(c_unique_true.sum()),
            int(c_unique_true.sum()) + int(c_unique_nontruth.sum()),
        ),
        "redundant_primary_precision": safe_rate(
            int(both_true.sum()),
            int(both_true.sum()) + int(both_nontruth.sum()),
        ),
        "external_secondary_precision": safe_rate(
            int(secondary_true.sum()),
            int(secondary_true.sum()) + int(secondary_nontruth.sum()),
        ),
    }


def command_evaluate(args) -> None:
    out_dir = args.out_dir.resolve()

    build_manifest = (
        out_dir
        / "01_truth_blind_overlap"
        / "build_manifest.json"
    )
    if not build_manifest.exists():
        raise FileNotFoundError(
            "Run build first: " + str(build_manifest)
        )

    if read_json(build_manifest).get("status") != "PASS":
        raise RuntimeError("Truth-blind build is not PASS")

    # FIRST truth-content read in this protocol.
    truth = add_key(pd.read_parquet(TRUTH))
    if "is_true_skeleton_edge" not in truth.columns:
        raise KeyError(
            "Truth universe lacks is_true_skeleton_edge"
        )
    truth["is_true_skeleton_edge"] = truth[
        "is_true_skeleton_edge"
    ].map(to_bool)

    if truth.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            "Truth universe has duplicate subtype/pair rows"
        )

    pattern_rows = []
    rescue_rows = []
    overlap_rows = []

    eval_assignments = []

    for seed in args.seeds:
        path = (
            out_dir
            / "01_truth_blind_overlap"
            / f"seed_{seed}_component_patterns.parquet"
        )
        table = add_key(pd.read_parquet(path))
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
            counts = joined["_merge"].value_counts().to_dict()
            raise RuntimeError(
                f"seed={seed}: incomplete truth join: {counts}"
            )
        joined = joined.drop(columns=["_merge"])
        joined["outer_seed"] = seed
        eval_assignments.append(joined)

        for subtype in HOLDOUTS:
            sub = joined[joined["subtype"].eq(subtype)].copy()
            if sub.empty:
                raise RuntimeError(
                    f"seed={seed}: condition {subtype} empty"
                )

            pm = pattern_metrics(sub)
            pm["outer_seed"] = seed
            pm["subtype"] = subtype
            pattern_rows.append(pm)

            rescue_rows.append(
                {
                    "outer_seed": seed,
                    "subtype": subtype,
                    **rescue_metrics(sub),
                }
            )

            overlap_rows.append(
                {
                    "outer_seed": seed,
                    "subtype": subtype,
                    **pairwise_overlap_metrics(sub),
                }
            )

    eval_dir = out_dir / "02_truth_evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    pattern_df = pd.concat(pattern_rows, ignore_index=True)
    rescue_df = pd.DataFrame(rescue_rows)
    overlap_df = pd.DataFrame(overlap_rows)

    pattern_df.to_csv(
        eval_dir / "per_seed_condition_pattern_metrics.csv",
        index=False,
    )
    rescue_df.to_csv(
        eval_dir / "per_seed_condition_rescue_metrics.csv",
        index=False,
    )
    overlap_df.to_csv(
        eval_dir / "per_seed_condition_pairwise_overlap.csv",
        index=False,
    )

    pd.concat(
        eval_assignments,
        ignore_index=True,
    ).to_parquet(
        eval_dir / "evaluated_component_patterns_holdout.parquet",
        index=False,
    )

    # Seed-level macro: first average conditions 1-4 inside each seed.
    pattern_metric_cols = [
        "pattern_precision",
        "candidate_edge_fraction",
        "candidate_true_fraction",
        "candidate_nontruth_fraction",
        "external_supported_true_fraction",
        "full_primary_true_fraction",
    ]
    seed_pattern_macro = (
        pattern_df.groupby(
            ["outer_seed", "pattern", "pattern_label"],
            as_index=False,
        )[pattern_metric_cols]
        .mean(numeric_only=True)
    )
    seed_pattern_macro.to_csv(
        eval_dir / "per_seed_macro_pattern_metrics.csv",
        index=False,
    )

    rescue_metric_cols = [
        c for c in rescue_df.columns
        if c not in {"outer_seed", "subtype"}
    ]
    seed_rescue_macro = (
        rescue_df.groupby(
            "outer_seed",
            as_index=False,
        )[rescue_metric_cols]
        .mean(numeric_only=True)
    )
    seed_rescue_macro.to_csv(
        eval_dir / "per_seed_macro_rescue_metrics.csv",
        index=False,
    )

    overlap_metric_cols = [
        c for c in overlap_df.columns
        if c not in {"outer_seed", "subtype"}
    ]
    seed_overlap_macro = (
        overlap_df.groupby(
            "outer_seed",
            as_index=False,
        )[overlap_metric_cols]
        .mean(numeric_only=True)
    )
    seed_overlap_macro.to_csv(
        eval_dir / "per_seed_macro_pairwise_overlap.csv",
        index=False,
    )

    write_json(
        {
            "protocol": "FULL9_SGT_COMPONENT_COMPLEMENTARITY_V1_0",
            "created_at_utc": now(),
            "status": "PASS",
            "truth_content_read": True,
            "truth_first_read_stage": "evaluate",
            "truth_sha256": sha256_file(TRUTH),
            "holdout_conditions": HOLDOUTS,
            "condition0_included": False,
            "seeds": args.seeds,
        },
        eval_dir / "evaluation_manifest.json",
    )

    print("[PASS] component complementarity truth evaluation")
    print("[TRUTH CONTENT READ] True")


# Aggregate

def summarize_metric_table(
    df: pd.DataFrame,
    id_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    rows = []

    if id_cols:
        grouped = df.groupby(id_cols, sort=True)
    else:
        grouped = [((), df)]

    for key, sub in grouped:
        if not isinstance(key, tuple):
            key = (key,)

        row = {
            col: value
            for col, value in zip(id_cols, key)
        }

        for metric in metric_cols:
            m, s = mean_sd(sub[metric])
            row[f"{metric}_mean"] = m
            row[f"{metric}_sd"] = s

        rows.append(row)

    return pd.DataFrame(rows)


def command_aggregate(args) -> None:
    out_dir = args.out_dir.resolve()
    eval_dir = out_dir / "02_truth_evaluation"

    pattern_path = (
        eval_dir / "per_seed_macro_pattern_metrics.csv"
    )
    rescue_path = (
        eval_dir / "per_seed_macro_rescue_metrics.csv"
    )
    overlap_path = (
        eval_dir / "per_seed_macro_pairwise_overlap.csv"
    )

    for p in [
        pattern_path,
        rescue_path,
        overlap_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                "Run evaluate first: " + str(p)
            )

    # Preserve zero-padded three-bit evidence-pattern codes.
    # Without dtype=str, pandas parses 000/001/010/011 as integers and
    # silently drops leading zeros during the CSV round trip.
    pattern = pd.read_csv(
        pattern_path,
        dtype={"pattern": str},
    )
    pattern["pattern"] = (
        pattern["pattern"].astype(str).str.zfill(3)
    )

    rescue = pd.read_csv(rescue_path)
    overlap = pd.read_csv(overlap_path)

    observed = sorted(
        pd.to_numeric(
            rescue["outer_seed"],
            errors="raise",
        ).astype(int).unique().tolist()
    )
    if observed != sorted(args.seeds):
        raise RuntimeError(
            f"Seed mismatch: observed={observed}, "
            f"requested={sorted(args.seeds)}"
        )

    agg_dir = out_dir / "03_aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)

    pattern_metrics = [
        "pattern_precision",
        "candidate_edge_fraction",
        "candidate_true_fraction",
        "candidate_nontruth_fraction",
        "external_supported_true_fraction",
        "full_primary_true_fraction",
    ]

    pattern_summary = summarize_metric_table(
        pattern,
        ["pattern", "pattern_label"],
        pattern_metrics,
    )

    # Preserve scientific ordering.
    pattern_summary["_order"] = (
        pattern_summary["pattern"]
        .map({p: i for i, p in enumerate(PATTERN_ORDER)})
    )
    pattern_summary = (
        pattern_summary
        .sort_values("_order")
        .drop(columns="_order")
    )

    pattern_summary.to_csv(
        agg_dir / "cross_seed_pattern_summary.csv",
        index=False,
    )

    rescue_metrics_cols = [
        c for c in rescue.columns
        if c != "outer_seed"
    ]
    rescue_summary = summarize_metric_table(
        rescue,
        [],
        rescue_metrics_cols,
    )
    rescue_summary.to_csv(
        agg_dir / "cross_seed_rescue_summary.csv",
        index=False,
    )

    overlap_metrics_cols = [
        c for c in overlap.columns
        if c != "outer_seed"
    ]
    overlap_summary = summarize_metric_table(
        overlap,
        [],
        overlap_metrics_cols,
    )
    overlap_summary.to_csv(
        agg_dir / "cross_seed_pairwise_overlap_summary.csv",
        index=False,
    )

    r = rescue_summary.iloc[0]

    headline_rows = [
        {
            "Component role": "Native-unique Primary rescue",
            "Definition": "E=1, N=1, C=0",
            "Share of Full PRIMARY true edges": fmt_pct(
                r["native_unique_share_of_full_primary_true_mean"],
                r["native_unique_share_of_full_primary_true_sd"],
            ),
            "Within-pattern precision": fmt_pct(
                r["native_unique_precision_mean"],
                r["native_unique_precision_sd"],
            ),
        },
        {
            "Component role": "Context-unique Primary rescue",
            "Definition": "E=1, N=0, C=1",
            "Share of Full PRIMARY true edges": fmt_pct(
                r["context_unique_share_of_full_primary_true_mean"],
                r["context_unique_share_of_full_primary_true_sd"],
            ),
            "Within-pattern precision": fmt_pct(
                r["context_unique_precision_mean"],
                r["context_unique_precision_sd"],
            ),
        },
        {
            "Component role": "Redundant Native+Context Primary",
            "Definition": "E=1, N=1, C=1",
            "Share of Full PRIMARY true edges": fmt_pct(
                r["redundant_share_of_full_primary_true_mean"],
                r["redundant_share_of_full_primary_true_sd"],
            ),
            "Within-pattern precision": fmt_pct(
                r["redundant_primary_precision_mean"],
                r["redundant_primary_precision_sd"],
            ),
        },
        {
            "Component role": "External-supported Secondary true",
            "Definition": "E=1, N=0, C=0",
            "Share of Full PRIMARY true edges": "N/A",
            "Within-pattern precision": fmt_pct(
                r["external_secondary_precision_mean"],
                r["external_secondary_precision_sd"],
            ),
        },
    ]
    headline = pd.DataFrame(headline_rows)
    headline.to_csv(
        agg_dir / "headline_component_roles.csv",
        index=False,
    )

    lines = [
        "# Full9 DREAM4 SGT — Component Complementarity / Overlap Analysis v1.0",
        "",
        "- Status: **PASS**",
        f"- Seeds: `{', '.join(map(str, args.seeds))}`",
        "- Holdout conditions: `1,2,3,4`",
        "- Condition 0 included: **False**",
        "- Network models rerun: **False**",
        "- Audit modules rerun: **False**",
        "- Source: Step115 v1.2 truth-blind single-component selections",
        "- Truth used to define component patterns: **False**",
        "",
        "## Component definitions",
        "",
        "- `N`: Native-only selected",
        "- `C`: Context-only selected after Native removal and Context recomputation",
        "- `E`: External-only qualified support",
        "- `Full PRIMARY`: `E AND (N OR C)`",
        "",
        "## Headline component roles",
        "",
        headline.to_markdown(index=False),
        "",
        "## Eight mutually exclusive evidence patterns",
        "",
        "| Pattern | Meaning |",
        "|---|---|",
    ]

    for p in PATTERN_ORDER:
        lines.append(
            f"| `{p}` | {PATTERN_LABELS[p]} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "`101` quantifies true edges that enter Full PRIMARY only "
                "because Native supplies computational corroboration."
            ),
            (
                "`011` quantifies true edges that enter Full PRIMARY only "
                "because Context supplies computational corroboration."
            ),
            (
                "`111` is redundant computational support: both Native and "
                "Context independently satisfy the computational side while "
                "External is also present."
            ),
            (
                "`001` is the key Secondary set: External-supported edges "
                "that lack both Native and Context corroboration."
            ),
            "",
            (
                "These patterns are mutually exclusive and exhaustive over "
                "the fixed candidate universe."
            ),
            "",
        ]
    )

    summary_path = agg_dir / "summary.md"
    summary_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol": "FULL9_SGT_COMPONENT_COMPLEMENTARITY_V1_0",
            "created_at_utc": now(),
            "status": "PASS",
            "seeds": args.seeds,
            "holdout_conditions": HOLDOUTS,
            "condition0_included": False,
            "truth_used_for_pattern_definition": False,
            "source_step115": str(STEP115),
            "outputs": {
                "pattern_summary": str(
                    agg_dir / "cross_seed_pattern_summary.csv"
                ),
                "rescue_summary": str(
                    agg_dir / "cross_seed_rescue_summary.csv"
                ),
                "pairwise_overlap_summary": str(
                    agg_dir
                    / "cross_seed_pairwise_overlap_summary.csv"
                ),
                "headline_component_roles": str(
                    agg_dir / "headline_component_roles.csv"
                ),
                "summary": str(summary_path),
            },
        },
        agg_dir / "validation.json",
    )

    print(headline.to_string(index=False))
    print("[PASS] component complementarity aggregate")
    print("[SUMMARY]", summary_path)


# Validate

def command_validate(args) -> None:
    out_dir = args.out_dir.resolve()

    required = [
        out_dir / "00_preflight/preflight.json",
        out_dir / "01_truth_blind_overlap/build_manifest.json",
        out_dir / "02_truth_evaluation/evaluation_manifest.json",
        out_dir / "03_aggregate/cross_seed_pattern_summary.csv",
        out_dir / "03_aggregate/cross_seed_rescue_summary.csv",
        out_dir / "03_aggregate/cross_seed_pairwise_overlap_summary.csv",
        out_dir / "03_aggregate/headline_component_roles.csv",
        out_dir / "03_aggregate/summary.md",
        out_dir / "03_aggregate/validation.json",
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    for p in [
        required[0],
        required[1],
        required[2],
        required[-1],
    ]:
        if read_json(p).get("status") != "PASS":
            raise RuntimeError(
                f"Validation dependency not PASS: {p}"
            )

    for seed in args.seeds:
        p = (
            out_dir
            / "01_truth_blind_overlap"
            / f"seed_{seed}_build_manifest.json"
        )
        if not p.exists():
            raise FileNotFoundError(p)
        meta = read_json(p)
        if meta.get("status") != "PASS":
            raise RuntimeError(
                f"seed={seed}: build not PASS"
            )
        if int(
            meta["full_component_vs_step115_mismatch_rows"]
        ) != 0:
            raise RuntimeError(
                f"seed={seed}: Full reconstruction mismatch"
            )

    pattern = pd.read_csv(
        out_dir
        / "03_aggregate/cross_seed_pattern_summary.csv",
        dtype={"pattern": str},
    )
    pattern["pattern"] = (
        pattern["pattern"].astype(str).str.zfill(3)
    )
    if set(pattern["pattern"]) != set(PATTERN_ORDER):
        observed_patterns = sorted(set(pattern["pattern"]))
        raise RuntimeError(
            "Not all 8 evidence patterns are represented after "
            "zero-padding normalization. "
            f"Observed={observed_patterns}, "
            f"Expected={PATTERN_ORDER}"
        )

    print("[PASS] component complementarity validation")
    print("[SEEDS]", args.seeds)
    print("[PATTERNS]", PATTERN_ORDER)
    print("[FULL RECONSTRUCTION MISMATCH] 0")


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
