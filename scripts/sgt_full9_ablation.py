#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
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
TRUTH = RUN / "90_ground_truth_private/truth_pair_universe.parquet"
FROZEN_POLICY = (
    RUN
    / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
)
EXPECTED_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)

DEFAULT_OUT = RUN / "92_ablation/full9_multiseed_primary_gate_ablation_v1_1"

DEFAULT_SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
HOLDOUTS = [1, 2, 3, 4]

METHODS = [
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
    "dagma",
    "grnformer",
    "regdiffusion",
]

PRIMARY_TIERS = {
    "A_MULTILAYER_STRONG",
    "B_MULTILAYER_SUPPORTED",
}

VARIANTS = [
    {
        "variant": "candidate_all",
        "label": "Candidate only",
        "analysis_family": "baseline",
        "rule": "all candidate-union skeletons",
    },
    {
        "variant": "native_only",
        "label": "Native only",
        "analysis_family": "singleton_control",
        "rule": "native_positive",
    },
    {
        "variant": "context_only",
        "label": "Context only",
        "analysis_family": "singleton_control",
        "rule": "high_local_topology OR supporting_method_count>=2",
    },
    {
        "variant": "external_only",
        "label": "External only",
        "analysis_family": "singleton_control",
        "rule": "qualified_external",
    },
    {
        "variant": "native_context",
        "label": "Native + Context",
        "analysis_family": "progressive_and_leave_one_out",
        "rule": "native_positive OR context_corroboration",
    },
    {
        "variant": "native_external",
        "label": "Native + External",
        "analysis_family": "leave_one_out",
        "rule": "native_positive AND qualified_external",
    },
    {
        "variant": "context_external",
        "label": "Context + External",
        "analysis_family": "leave_one_out",
        "rule": "context_corroboration AND qualified_external",
    },
    {
        "variant": "full",
        "label": "Full",
        "analysis_family": "full",
        "rule": (
            "qualified_external AND "
            "(native_positive OR context_corroboration)"
        ),
    },
]

PROGRESSIVE_ORDER = [
    "candidate_all",
    "native_only",
    "native_context",
    "full",
]

LEAVE_ONE_OUT_ORDER = [
    "full",
    "context_external",  # w/o Native
    "native_external",   # w/o Context
    "native_context",    # w/o External
]

LOO_DISPLAY = {
    "full": "Full",
    "context_external": "w/o Native",
    "native_external": "w/o Context",
    "native_context": "w/o External",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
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


def seed_root(seed: int) -> Path:
    return MULTISEED / f"seed_{seed}"


def external_file(seed: int) -> Path:
    return (
        seed_root(seed)
        / "04_synthetic_external_validation"
        / "synthetic_external_evidence_all_conditions.parquet"
    )


def external_validation(seed: int) -> Path:
    return (
        seed_root(seed)
        / "04_synthetic_external_validation"
        / "validation.json"
    )


def final_file(seed: int) -> Path:
    return (
        seed_root(seed)
        / "05_final_integration_v2_frozen"
        / "final_audited_edges_v2_all_conditions.parquet"
    )


def final_validation(seed: int) -> Path:
    return (
        seed_root(seed)
        / "05_final_integration_v2_frozen"
        / "validation.json"
    )


def full9_manifest(seed: int) -> Path:
    return seed_root(seed) / "full9_seed_manifest.json"


def assignment_file(out_dir: Path, seed: int) -> Path:
    return out_dir / "truth_blind_assignments" / f"seed_{seed}.parquet"


def to_tokens(value: Any) -> list[str]:
    # Kept semantically aligned with Frozen Policy-v2.
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(x).strip() for x in value if str(x).strip()]
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    text = str(value).strip()
    if not text or text in ("[]", "nan", "None"):
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass

    cleaned = text.replace("[", " ").replace("]", " ")
    cleaned = cleaned.replace("'", " ").replace('"', " ")
    cleaned = cleaned.replace("|", " ").replace(";", " ").replace(",", " ")
    return [x.strip() for x in cleaned.split() if x.strip()]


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
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def canonical_pair(a: Any, b: Any) -> str:
    x, y = sorted([str(a).strip().upper(), str(b).strip().upper()])
    if not x or not y or x == y:
        raise ValueError(f"Invalid pair: {a}, {b}")
    return f"{x}__PAIR__{y}"


def add_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if {"skeleton_gene_a", "skeleton_gene_b"} <= set(out.columns):
        a, b = "skeleton_gene_a", "skeleton_gene_b"
    elif {"gene_a", "gene_b"} <= set(out.columns):
        a, b = "gene_a", "gene_b"
    elif {"pair_gene1", "pair_gene2"} <= set(out.columns):
        a, b = "pair_gene1", "pair_gene2"
    else:
        raise KeyError(
            "Cannot resolve pair columns. Available="
            + ", ".join(map(str, out.columns))
        )

    out["_pair_key"] = [
        canonical_pair(x, y) for x, y in zip(out[a], out[b])
    ]
    out["subtype"] = pd.to_numeric(out["subtype"], errors="raise").astype(int)
    return out


def require_columns(df: pd.DataFrame, required: set[str], where: str) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(f"{where} missing columns: {missing}")


def json_pass(path: Path) -> bool:
    if not path.exists():
        return False
    status = str(read_json(path).get("status", "")).upper()
    return status in {"PASS", "PASSED"}


def validate_seed_provenance(seed: int) -> dict[str, Any]:
    manifest_path = full9_manifest(seed)
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = read_json(manifest_path)
    if str(manifest.get("status", "")).upper() not in {"PASS", "PASSED"}:
        raise RuntimeError(f"seed={seed}: full9 manifest is not PASS")

    all9 = bool(
        manifest.get(
            "all_nine_native_audits_executed_per_seed",
            manifest.get("all_nine_native_audits_executed", False),
        )
    )
    if not all9:
        raise RuntimeError(
            f"seed={seed}: full9 manifest does not certify all nine Native Audits"
        )

    methods = set(map(str.lower, manifest.get("methods", METHODS)))
    if methods != set(METHODS):
        raise RuntimeError(
            f"seed={seed}: method roster mismatch: {sorted(methods)}"
        )

    for p in [
        external_file(seed),
        external_validation(seed),
        final_file(seed),
        final_validation(seed),
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    if not json_pass(external_validation(seed)):
        raise RuntimeError(f"seed={seed}: external validation not PASS")
    if not json_pass(final_validation(seed)):
        raise RuntimeError(f"seed={seed}: final validation not PASS")

    return {
        "seed": seed,
        "status": "PASS",
        "all_nine_native_audits_executed": True,
        "external_sha256": sha256_file(external_file(seed)),
        "final_sha256": sha256_file(final_file(seed)),
    }


def derive_components(external: pd.DataFrame) -> pd.DataFrame:
    required = {
        "subtype",
        "supporting_methods",
        "positive_native_method_count",
        "local_topology_status",
        "qualified_any_external_support",
    }
    require_columns(external, required, "synthetic external table")

    out = add_key(external)

    positive = pd.to_numeric(
        out["positive_native_method_count"], errors="coerce"
    ).fillna(0).astype(int)
    out["component_native_positive"] = positive.gt(0)

    out["supporting_method_count_ablation"] = out["supporting_methods"].map(
        lambda x: len(set(to_tokens(x)))
    )
    out["component_multi_method"] = out[
        "supporting_method_count_ablation"
    ].ge(2)

    out["component_high_topology"] = (
        out["local_topology_status"].astype(str)
        == "HIGH_LOCAL_TOPOLOGY_SUPPORT"
    )

    out["component_context_corroboration"] = (
        out["component_high_topology"]
        | out["component_multi_method"]
    )

    out["component_qualified_external"] = out[
        "qualified_any_external_support"
    ].map(to_bool)

    out["component_computational"] = (
        out["component_native_positive"]
        | out["component_context_corroboration"]
    )

    out["select_candidate_all"] = True
    out["select_native_only"] = out["component_native_positive"]
    out["select_context_only"] = out["component_context_corroboration"]
    out["select_external_only"] = out["component_qualified_external"]
    out["select_native_context"] = out["component_computational"]
    out["select_native_external"] = (
        out["component_native_positive"]
        & out["component_qualified_external"]
    )
    out["select_context_external"] = (
        out["component_context_corroboration"]
        & out["component_qualified_external"]
    )
    out["select_full"] = (
        out["component_computational"]
        & out["component_qualified_external"]
    )

    return out


def check_full_matches_frozen_policy(
    assignments: pd.DataFrame,
    final: pd.DataFrame,
    seed: int,
) -> dict[str, Any]:
    final2 = add_key(final)
    require_columns(
        final2,
        {"subtype", "_pair_key", "integration_tier_v2"},
        "frozen final table",
    )

    if assignments.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            f"seed={seed}: duplicate external assignment skeletons"
        )
    if final2.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError(
            f"seed={seed}: duplicate frozen-policy skeletons"
        )

    final2 = final2[
        ["subtype", "_pair_key", "integration_tier_v2"]
    ].copy()
    final2["frozen_primary"] = final2["integration_tier_v2"].isin(
        PRIMARY_TIERS
    )

    merged = assignments[
        ["subtype", "_pair_key", "select_full"]
    ].merge(
        final2,
        on=["subtype", "_pair_key"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise RuntimeError(
            f"seed={seed}: external/final key mismatch: {counts}"
        )

    mismatches = merged[
        merged["select_full"].astype(bool)
        != merged["frozen_primary"].astype(bool)
    ]

    if len(mismatches):
        raise RuntimeError(
            f"seed={seed}: Full ablation rule != frozen A/B PRIMARY "
            f"for {len(mismatches)} rows"
        )

    return {
        "seed": seed,
        "rows": int(len(merged)),
        "full_primary_mismatch_rows": 0,
        "full_primary_count": int(merged["select_full"].sum()),
    }


def command_preflight(args) -> None:
    out_dir = args.out_dir.resolve()
    errors = []
    rows = []

    if not MULTISEED.exists():
        errors.append(f"Missing multi-seed root: {MULTISEED}")

    if not FROZEN_POLICY.exists():
        errors.append(f"Missing frozen policy: {FROZEN_POLICY}")
    else:
        observed = sha256_file(FROZEN_POLICY)
        if observed != EXPECTED_POLICY_SHA256:
            errors.append(
                "Frozen Policy-v2 SHA mismatch: "
                f"observed={observed}, expected={EXPECTED_POLICY_SHA256}"
            )

    # Truth path existence is checked, but content is intentionally not read.
    if not TRUTH.exists():
        errors.append(f"Missing private truth file: {TRUTH}")

    for seed in args.seeds:
        try:
            rows.append(validate_seed_provenance(seed))
        except Exception as exc:
            errors.append(f"seed={seed}: {type(exc).__name__}: {exc}")

    result = {
        "protocol": "FULL9_SGT_PRIMARY_GATE_ABLATION_V1_1",
        "created_at_utc": now(),
        "status": "PASS" if not errors else "FAIL",
        "seeds": args.seeds,
        "holdout_conditions": HOLDOUTS,
        "methods": METHODS,
        "frozen_policy_sha256_expected": EXPECTED_POLICY_SHA256,
        "frozen_policy_sha256_observed": (
            sha256_file(FROZEN_POLICY) if FROZEN_POLICY.exists() else None
        ),
        "truth_path_exists": TRUTH.exists(),
        "truth_content_read": False,
        "seed_provenance": rows,
        "errors": errors,
    }

    write_json(result, out_dir / "00_preflight/preflight.json")
    pd.DataFrame(rows).to_csv(
        out_dir / "00_preflight/seed_provenance.csv",
        index=False,
    )

    if errors:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        raise RuntimeError(
            "Preflight failed:\n- " + "\n- ".join(errors)
        )

    print("[PASS] SGT Full9 ablation preflight")
    print("[SEEDS]", args.seeds)
    print("[HOLDOUTS]", HOLDOUTS)
    print("[TRUTH CONTENT READ] False")
    print("[POLICY SHA]", EXPECTED_POLICY_SHA256)


def command_build(args) -> None:
    out_dir = args.out_dir.resolve()
    preflight_path = out_dir / "00_preflight/preflight.json"
    if not preflight_path.exists():
        command_preflight(args)

    preflight = read_json(preflight_path)
    if preflight.get("status") != "PASS":
        raise RuntimeError("Preflight is not PASS")

    qc_rows = []

    for seed in args.seeds:
        target = assignment_file(out_dir, seed)
        if args.resume and target.exists():
            print(f"[SKIP] seed={seed} truth-blind assignments exist")
            continue

        ext = pd.read_parquet(external_file(seed))
        assignments = derive_components(ext)

        # v1.1: explicitly create the per-seed assignment output directory
        # before pandas.to_parquet().
        target.parent.mkdir(parents=True, exist_ok=True)

        final = pd.read_parquet(final_file(seed))
        qc = check_full_matches_frozen_policy(
            assignments, final, seed
        )
        qc_rows.append(qc)

        # Retain original evidence columns plus explicit ablation components.
        assignments.to_parquet(target, index=False)

        print(
            f"[PASS] seed={seed} build rows={len(assignments)} "
            f"full_primary={int(assignments['select_full'].sum())}"
        )

    # Reconstruct QC also for resume-skipped seeds.
    all_qc = []
    for seed in args.seeds:
        p = assignment_file(out_dir, seed)
        if not p.exists():
            raise FileNotFoundError(p)
        assignments = pd.read_parquet(p)
        final = pd.read_parquet(final_file(seed))
        all_qc.append(
            check_full_matches_frozen_policy(
                assignments, final, seed
            )
        )

    (out_dir / "01_truth_blind_build").mkdir(
        parents=True, exist_ok=True
    )
    pd.DataFrame(all_qc).to_csv(
        out_dir / "01_truth_blind_build/build_qc.csv",
        index=False,
    )
    write_json(
        {
            "protocol": "FULL9_SGT_PRIMARY_GATE_ABLATION_V1_1",
            "created_at_utc": now(),
            "status": "PASS",
            "seeds": args.seeds,
            "truth_content_read": False,
            "rules_frozen_before_truth": True,
            "variants": VARIANTS,
            "full_rule_reproduces_frozen_policy_primary": True,
            "assignment_files": {
                str(seed): str(assignment_file(out_dir, seed))
                for seed in args.seeds
            },
        },
        out_dir / "01_truth_blind_build/build_manifest.json",
    )

    print("[PASS] truth-blind ablation assignments built")
    print("[TRUTH CONTENT READ] False")


def safe_rate(num: int | float, den: int | float) -> float:
    if den == 0:
        return float("nan")
    return float(num / den)


def evaluate_one_group(
    group: pd.DataFrame,
    variant: str,
) -> dict[str, Any]:
    select_col = f"select_{variant}"
    if select_col not in group.columns:
        raise KeyError(select_col)

    selected = group[group[select_col].astype(bool)]

    candidate_edges = int(len(group))
    candidate_true = int(group["is_true_skeleton_edge"].sum())
    candidate_nontruth = candidate_edges - candidate_true

    selected_edges = int(len(selected))
    selected_true = int(selected["is_true_skeleton_edge"].sum())
    selected_nontruth = selected_edges - selected_true

    candidate_precision = safe_rate(candidate_true, candidate_edges)
    selected_precision = safe_rate(selected_true, selected_edges)

    enrichment = (
        safe_rate(selected_precision, candidate_precision)
        if not math.isnan(candidate_precision) and candidate_precision > 0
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
        "selected_fraction": safe_rate(selected_edges, candidate_edges),
        "selected_precision": selected_precision,
        "enrichment_vs_candidate": enrichment,
        "truth_retention": safe_rate(selected_true, candidate_true),
        "nontruth_promotion": safe_rate(
            selected_nontruth, candidate_nontruth
        ),
    }


def command_evaluate(args) -> None:
    out_dir = args.out_dir.resolve()
    build_manifest = out_dir / "01_truth_blind_build/build_manifest.json"
    if not build_manifest.exists():
        raise FileNotFoundError(
            f"Run build first: {build_manifest}"
        )
    build_meta = read_json(build_manifest)
    if build_meta.get("status") != "PASS":
        raise RuntimeError("Truth-blind build is not PASS")
    if build_meta.get("truth_content_read") is not False:
        raise RuntimeError("Truth-blind build provenance is invalid")

    # This is the first point in this protocol that opens private truth content.
    truth = pd.read_parquet(TRUTH)
    truth = add_key(truth)
    require_columns(
        truth,
        {
            "subtype",
            "_pair_key",
            "is_true_skeleton_edge",
        },
        "truth universe",
    )

    truth["is_true_skeleton_edge"] = truth[
        "is_true_skeleton_edge"
    ].map(to_bool)

    if truth.duplicated(["subtype", "_pair_key"]).any():
        raise RuntimeError("Truth universe has duplicate subtype/pair rows")

    all_metric_rows = []
    joined_rows = []

    for seed in args.seeds:
        assignments = pd.read_parquet(assignment_file(out_dir, seed))
        assignments = add_key(assignments)
        assignments = assignments[
            assignments["subtype"].isin(HOLDOUTS)
        ].copy()

        join = assignments.merge(
            truth[
                [
                    c for c in [
                        "subtype",
                        "_pair_key",
                        "is_true_skeleton_edge",
                        "pair_type",
                        "truth_presence_count_across_conditions",
                    ]
                    if c in truth.columns
                ]
            ],
            on=["subtype", "_pair_key"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        if not join["_merge"].eq("both").all():
            bad = join["_merge"].value_counts().to_dict()
            raise RuntimeError(
                f"seed={seed}: truth join incomplete: {bad}"
            )
        join = join.drop(columns=["_merge"])
        join["outer_seed"] = int(seed)
        joined_rows.append(join)

        for subtype in HOLDOUTS:
            sub = join[join["subtype"].eq(subtype)].copy()
            if sub.empty:
                raise RuntimeError(
                    f"seed={seed}: condition {subtype} has no candidates"
                )

            for spec in VARIANTS:
                metrics = evaluate_one_group(
                    sub, spec["variant"]
                )
                all_metric_rows.append(
                    {
                        "outer_seed": int(seed),
                        "subtype": int(subtype),
                        "variant": spec["variant"],
                        "label": spec["label"],
                        "analysis_family": spec["analysis_family"],
                        **metrics,
                    }
                )

    metrics = pd.DataFrame(all_metric_rows)
    (out_dir / "02_truth_evaluation").mkdir(
        parents=True, exist_ok=True
    )
    metrics.to_csv(
        out_dir / "02_truth_evaluation/per_seed_condition_metrics.csv",
        index=False,
    )

    # Seed-level macro metrics: exact formal hierarchy used by Full9 SGT.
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
            ["outer_seed", "variant", "label", "analysis_family"],
            as_index=False,
        )[metric_cols]
        .mean(numeric_only=True)
    )
    seed_macro.to_csv(
        out_dir / "02_truth_evaluation/per_seed_macro_metrics.csv",
        index=False,
    )

    # Store a compact evaluated table for audit/reproducibility.
    joined = pd.concat(joined_rows, ignore_index=True)
    joined.to_parquet(
        out_dir / "02_truth_evaluation/evaluated_assignments_holdout.parquet",
        index=False,
    )

    write_json(
        {
            "protocol": "FULL9_SGT_PRIMARY_GATE_ABLATION_V1_1",
            "created_at_utc": now(),
            "status": "PASS",
            "truth_content_read": True,
            "truth_first_read_in_this_protocol": "evaluate",
            "holdout_conditions": HOLDOUTS,
            "condition0_included": False,
            "seeds": args.seeds,
            "variants": VARIANTS,
            "metric_definitions": {
                "candidate_precision": "candidate_true / candidate_edges",
                "selected_precision": "selected_true / selected_edges",
                "enrichment_vs_candidate": (
                    "selected_precision / candidate_precision"
                ),
                "truth_retention": (
                    "selected_true / candidate_true"
                ),
                "nontruth_promotion": (
                    "selected_nontruth / candidate_nontruth"
                ),
                "selected_fraction": (
                    "selected_edges / candidate_edges"
                ),
            },
        },
        out_dir / "02_truth_evaluation/evaluation_manifest.json",
    )

    print("[PASS] ablation truth evaluation")
    print("[TRUTH CONTENT READ] True")
    print("[ROWS]", len(metrics))


def mean_sd(series: pd.Series) -> tuple[float, float]:
    x = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(x) == 0:
        return float("nan"), float("nan")
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    return mean, sd


def fmt_pct(mean: float, sd: float) -> str:
    return f"{mean * 100:.2f} ± {sd * 100:.2f}%"


def fmt_x(mean: float, sd: float) -> str:
    return f"{mean:.2f} ± {sd:.2f}×"


def build_cross_seed_summary(seed_macro: pd.DataFrame) -> pd.DataFrame:
    rows = []
    label_map = {v["variant"]: v["label"] for v in VARIANTS}
    family_map = {v["variant"]: v["analysis_family"] for v in VARIANTS}

    for variant in [v["variant"] for v in VARIANTS]:
        sub = seed_macro[seed_macro["variant"].eq(variant)]
        if len(sub) != len(DEFAULT_SEEDS):
            # Do not hard-fail here for custom --seeds; caller validates count.
            pass

        values = {}
        for c in [
            "selected_fraction",
            "selected_precision",
            "enrichment_vs_candidate",
            "truth_retention",
            "nontruth_promotion",
        ]:
            m, s = mean_sd(sub[c])
            values[c + "_mean"] = m
            values[c + "_sd"] = s

        rows.append(
            {
                "variant": variant,
                "label": label_map[variant],
                "analysis_family": family_map[variant],
                **values,
            }
        )

    return pd.DataFrame(rows)


def paired_component_deltas(seed_macro: pd.DataFrame) -> pd.DataFrame:
    full = seed_macro[
        seed_macro["variant"].eq("full")
    ].set_index("outer_seed")

    comparisons = [
        ("context_external", "w/o Native"),
        ("native_external", "w/o Context"),
        ("native_context", "w/o External"),
    ]

    metric_cols = [
        "selected_precision",
        "enrichment_vs_candidate",
        "truth_retention",
        "nontruth_promotion",
        "selected_fraction",
    ]

    rows = []
    for variant, label in comparisons:
        ab = seed_macro[
            seed_macro["variant"].eq(variant)
        ].set_index("outer_seed")
        common = full.index.intersection(ab.index)
        if len(common) == 0:
            continue

        row = {
            "comparison": f"Full - {label}",
            "ablated_variant": variant,
            "removed_component": {
                "context_external": "Native",
                "native_external": "Context",
                "native_context": "External",
            }[variant],
            "seed_count": int(len(common)),
        }

        for metric in metric_cols:
            delta = full.loc[common, metric] - ab.loc[common, metric]
            row[f"delta_{metric}_mean"] = float(delta.mean())
            row[f"delta_{metric}_sd"] = (
                float(delta.std(ddof=1))
                if len(delta) > 1 else float("nan")
            )
            row[f"delta_{metric}_positive_seeds"] = int((delta > 0).sum())
            row[f"delta_{metric}_negative_seeds"] = int((delta < 0).sum())
            row[f"delta_{metric}_zero_seeds"] = int((delta == 0).sum())

        rows.append(row)

    return pd.DataFrame(rows)


def command_aggregate(args) -> None:
    out_dir = args.out_dir.resolve()
    path = out_dir / "02_truth_evaluation/per_seed_macro_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run evaluate first: {path}")

    seed_macro = pd.read_csv(path)
    observed_seeds = sorted(
        pd.to_numeric(seed_macro["outer_seed"], errors="raise")
        .astype(int).unique().tolist()
    )
    if observed_seeds != sorted(args.seeds):
        raise RuntimeError(
            f"Seed mismatch: observed={observed_seeds}, requested={args.seeds}"
        )

    expected_variants = {v["variant"] for v in VARIANTS}
    if set(seed_macro["variant"]) != expected_variants:
        raise RuntimeError(
            "Variant coverage mismatch: "
            f"observed={sorted(set(seed_macro['variant']))}"
        )

    # Require one seed-macro row per seed × variant.
    counts = seed_macro.groupby("variant")["outer_seed"].nunique()
    if not counts.eq(len(args.seeds)).all():
        raise RuntimeError(
            "Not every ablation variant has all requested seeds: "
            + str(counts.to_dict())
        )

    (out_dir / "03_aggregate").mkdir(
        parents=True, exist_ok=True
    )
    cross = build_cross_seed_summary(seed_macro)
    cross.to_csv(
        out_dir / "03_aggregate/cross_seed_variant_summary.csv",
        index=False,
    )

    deltas = paired_component_deltas(seed_macro)
    deltas.to_csv(
        out_dir / "03_aggregate/leave_one_out_paired_deltas.csv",
        index=False,
    )

    progressive = cross[
        cross["variant"].isin(PROGRESSIVE_ORDER)
    ].copy()
    progressive["_order"] = progressive["variant"].map(
        {v: i for i, v in enumerate(PROGRESSIVE_ORDER)}
    )
    progressive = progressive.sort_values("_order").drop(columns="_order")
    progressive.to_csv(
        out_dir / "03_aggregate/progressive_ablation_summary.csv",
        index=False,
    )

    loo = cross[
        cross["variant"].isin(LEAVE_ONE_OUT_ORDER)
    ].copy()
    loo["display"] = loo["variant"].map(LOO_DISPLAY)
    loo["_order"] = loo["variant"].map(
        {v: i for i, v in enumerate(LEAVE_ONE_OUT_ORDER)}
    )
    loo = loo.sort_values("_order").drop(columns="_order")
    loo.to_csv(
        out_dir / "03_aggregate/leave_one_out_summary.csv",
        index=False,
    )

    # Human-readable compact table.
    display_rows = []
    for _, r in cross.iterrows():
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

    # Full row consistency checks relative to the previously frozen main SGT
    # should be approximate numerically; exact truth metrics are recomputed here
    # from the same final selection definition.
    full_row = cross[cross["variant"].eq("full")].iloc[0]

    lines = [
        "# Full9 DREAM4 SGT — Primary-Gate Ablation v1.1",
        "",
        f"- Status: **PASS**",
        f"- Seeds: `{', '.join(map(str, args.seeds))}`",
        "- Holdout conditions: `1,2,3,4`",
        "- Condition 0 used in formal ablation metrics: **False**",
        "- Network models rerun for ablation: **False**",
        "- Native Audit rerun for ablation: **False**",
        "- Truth used to define ablation rules: **False**",
        "- Full rule reproduces Frozen Policy-v2 A/B PRIMARY membership: **Yes**",
        "",
        "## Variant definitions",
        "",
        "| Variant | Rule |",
        "|---|---|",
    ]
    for spec in VARIANTS:
        lines.append(
            f"| {spec['label']} | `{spec['rule']}` |"
        )

    lines.extend(
        [
            "",
            "## Cross-seed ablation headline",
            "",
            display.to_markdown(index=False),
            "",
            "## Progressive ablation",
            "",
            "Primary chain: `Candidate only → Native only → Native + Context → Full`.",
            "",
            "## Leave-one-component-out",
            "",
            "Comparisons are paired by outer seed:",
            "`Full vs w/o Native`, `Full vs w/o Context`, and "
            "`Full vs w/o External`.",
            "",
            "## Full reference row",
            "",
            (
                "- Full primary precision: **"
                + fmt_pct(
                    full_row["selected_precision_mean"],
                    full_row["selected_precision_sd"],
                )
                + "**"
            ),
            (
                "- Full truth enrichment: **"
                + fmt_x(
                    full_row["enrichment_vs_candidate_mean"],
                    full_row["enrichment_vs_candidate_sd"],
                )
                + "**"
            ),
            (
                "- Full truth retention: **"
                + fmt_pct(
                    full_row["truth_retention_mean"],
                    full_row["truth_retention_sd"],
                )
                + "**"
            ),
            (
                "- Full nontruth promotion: **"
                + fmt_pct(
                    full_row["nontruth_promotion_mean"],
                    full_row["nontruth_promotion_sd"],
                )
                + "**"
            ),
            "",
            "## Interpretation boundary",
            "",
            (
                "This experiment ablates the evidence components used to select "
                "Frozen Policy-v2 A/B PRIMARY candidates. It does not recalibrate "
                "thresholds, redefine truth, retrain network models, or retune "
                "Policy-v2 after opening holdout truth."
            ),
            "",
            (
                "Context corroboration here means the PRIMARY-gate context signal "
                "used by Frozen Policy-v2: HIGH_LOCAL_TOPOLOGY_SUPPORT OR proposal "
                "by at least two methods. Direction/conflict evidence affects the "
                "A-vs-B distinction in the frozen policy but does not remove an "
                "edge from A/B PRIMARY membership, so it is not a separate gate "
                "in this primary-selection ablation."
            ),
            "",
        ]
    )

    summary_path = out_dir / "03_aggregate/summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    validation = {
        "protocol": "FULL9_SGT_PRIMARY_GATE_ABLATION_V1_1",
        "created_at_utc": now(),
        "status": "PASS",
        "seeds": args.seeds,
        "holdout_conditions": HOLDOUTS,
        "condition0_included": False,
        "truth_used_for_rule_definition": False,
        "network_models_rerun": False,
        "native_audit_rerun": False,
        "graph_context_rerun": False,
        "synthetic_external_rerun": False,
        "frozen_policy_modified": False,
        "full_rule_matches_frozen_primary_membership": True,
        "seed_macro_then_cross_seed_sample_sd": True,
        "outputs": {
            "cross_seed_variant_summary": str(
                out_dir / "03_aggregate/cross_seed_variant_summary.csv"
            ),
            "progressive_ablation_summary": str(
                out_dir / "03_aggregate/progressive_ablation_summary.csv"
            ),
            "leave_one_out_summary": str(
                out_dir / "03_aggregate/leave_one_out_summary.csv"
            ),
            "leave_one_out_paired_deltas": str(
                out_dir / "03_aggregate/leave_one_out_paired_deltas.csv"
            ),
            "summary": str(summary_path),
        },
    }
    write_json(
        validation,
        out_dir / "03_aggregate/validation.json",
    )

    print(display.to_string(index=False))
    print("[PASS] Full9 SGT ablation aggregate")
    print("[SUMMARY]", summary_path)


def command_validate(args) -> None:
    out_dir = args.out_dir.resolve()

    required = [
        out_dir / "00_preflight/preflight.json",
        out_dir / "01_truth_blind_build/build_manifest.json",
        out_dir / "02_truth_evaluation/evaluation_manifest.json",
        out_dir / "02_truth_evaluation/per_seed_condition_metrics.csv",
        out_dir / "02_truth_evaluation/per_seed_macro_metrics.csv",
        out_dir / "03_aggregate/cross_seed_variant_summary.csv",
        out_dir / "03_aggregate/leave_one_out_paired_deltas.csv",
        out_dir / "03_aggregate/validation.json",
        out_dir / "03_aggregate/summary.md",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    if read_json(required[0]).get("status") != "PASS":
        raise RuntimeError("preflight not PASS")
    if read_json(required[1]).get("status") != "PASS":
        raise RuntimeError("build not PASS")
    if read_json(required[2]).get("status") != "PASS":
        raise RuntimeError("evaluation not PASS")
    if read_json(required[-2]).get("status") != "PASS":
        raise RuntimeError("aggregate validation not PASS")

    build_qc = pd.read_csv(
        out_dir / "01_truth_blind_build/build_qc.csv"
    )
    if not build_qc["full_primary_mismatch_rows"].eq(0).all():
        raise RuntimeError("Full/frozen PRIMARY mismatch exists")

    seed_macro = pd.read_csv(
        out_dir / "02_truth_evaluation/per_seed_macro_metrics.csv"
    )
    expected = len(args.seeds) * len(VARIANTS)
    if len(seed_macro) != expected:
        raise RuntimeError(
            f"seed macro rows={len(seed_macro)}, expected={expected}"
        )

    print("[PASS] Full9 SGT ablation validation")
    print("[SEEDS]", args.seeds)
    print("[VARIANTS]", [v["variant"] for v in VARIANTS])
    print("[FULL/FROZEN PRIMARY MISMATCH] 0")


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
        default=DEFAULT_OUT,
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
    )
    ap.add_argument("--resume", action="store_true")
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
