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
from typing import Any, Optional

import numpy as np
import pandas as pd


PROTOCOL = "CROSS_CANCER_FEI_FROZEN_POLICY_V2_SYNTHESIS_V1_0"

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_STEP270B = (
    DEFAULT_ROOT
    / "runs"
    / "multicancer_fei"
    / "270b_fei_policy_v2_reassessment_v1_0"
)
DEFAULT_OUTPUT = (
    DEFAULT_ROOT
    / "runs"
    / "multicancer_fei"
    / "280b_cross_cancer_fei_policy_v2_v1_0"
)

FROZEN_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)

DATASETS_NEW3 = ["GBM", "LGG", "OV"]
DATASETS_ALL4 = ["BRCA", "GBM", "LGG", "OV"]
RATIOS = [5, 10, 20]
SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]

# Canonical frozen BRCA comparator.
# Source:
#   summary(20260922-072901).md
# These are not re-estimated here. They are the final frozen BRCA
# Policy-v2 paper-facing values and are embedded only to build the unified
# four-cancer table.
BRCA_CANONICAL_SOURCE = "summary(20260922-072901).md"
BRCA_CANONICAL_POLICY_SHA256 = FROZEN_POLICY_SHA256

BRCA_FROZEN = [
    {
        "dataset": "BRCA",
        "ratio_percent": 5,
        "injected_relations": 3190,
        "primary_mean": 0.1031,
        "primary_sd": 0.0095,
        "preservation_mean": 0.9663,
        "preservation_sd": 0.0023,
        "semantic_mean": 0.9470,
        "semantic_sd": 0.0042,
        "exact_mean": 0.9275,
        "exact_sd": 0.0044,
    },
    {
        "dataset": "BRCA",
        "ratio_percent": 10,
        "injected_relations": 6415,
        "primary_mean": 0.1010,
        "primary_sd": 0.0069,
        "preservation_mean": 0.9540,
        "preservation_sd": 0.0027,
        "semantic_mean": 0.9306,
        "semantic_sd": 0.0037,
        "exact_mean": 0.9114,
        "exact_sd": 0.0044,
    },
    {
        "dataset": "BRCA",
        "ratio_percent": 20,
        "injected_relations": 12805,
        "primary_mean": 0.1037,
        "primary_sd": 0.0040,
        "preservation_mean": 0.9356,
        "preservation_sd": 0.0072,
        "semantic_mean": 0.9006,
        "semantic_sd": 0.0035,
        "exact_mean": 0.8794,
        "exact_sd": 0.0054,
    },
]

STEP270B_REQUIRED = {
    "manifest": "run_manifest.json",
    "summary": "summary.md",
    "run_level": "01_run_level_policy_v2_metrics.csv",
    "seed_level": "02_seed_level_weighted_policy_v2_metrics.csv",
    "ratio_stats": "03_dataset_ratio_mean_std_policy_v2.csv",
    "subtype_stats": "04_subtype_mean_std_policy_v2.csv",
    "method_seed": "05_method_ratio_seed_policy_v2.csv",
    "method_stats": "06_method_ratio_mean_std_policy_v2.csv",
    "paper_numeric": "09_paper_main_table_numeric.csv",
    "paper_formatted": "10_paper_main_table_formatted.csv",
    "baseline_tiers": "11_clean_policy_v2_tier_distribution.csv",
    "tier_transitions": "12_clean_supported_tier_transitions_policy_v2.csv",
    "semantic_transitions":
        "13_clean_supported_semantic_transitions_policy_v2.csv",
}

HEADLINE_METRICS = {
    "primary_mechanism_promotion_rate":
        ("primary_mean", "primary_sd", "Primary-mechanism promotion ↓"),
    "baseline_supported_evidence_preservation_rate":
        (
            "preservation_mean",
            "preservation_sd",
            "Baseline supported-evidence preservation ↑",
        ),
    "semantic_group_stability_rate":
        ("semantic_mean", "semantic_sd", "Semantic-group stability ↑"),
    "exact_tier_stability_rate":
        ("exact_mean", "exact_sd", "Exact-tier stability ↑"),
}

DOSE_METRICS = list(HEADLINE_METRICS)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def fmt_pct(mean: float, sd: float) -> str:
    if pd.isna(mean):
        return "N/A"
    if pd.isna(sd):
        return f"{100.0 * float(mean):.2f}%"
    return f"{100.0 * float(mean):.2f}% ± {100.0 * float(sd):.2f}%"


def sample_sd(values: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if len(vals) < 2:
        return float("nan")
    return float(vals.std(ddof=1))


def validate_step270b(
    step270b: Path,
) -> tuple[dict[str, Any], dict[str, Path], dict[str, str]]:
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}

    for key, rel in STEP270B_REQUIRED.items():
        p = step270b / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        paths[key] = p
        hashes[key] = sha256_file(p)

    manifest = read_json(paths["manifest"])

    if manifest.get("status") != "PASS":
        raise RuntimeError(
            f"Step270B global status is not PASS: {manifest.get('status')}"
        )

    if manifest.get("protocol") != (
        "MULTICANCER_FEI_FROZEN_POLICY_V2_REASSESSMENT_V1_0"
    ):
        raise RuntimeError(
            "Unexpected Step270B protocol: "
            f"{manifest.get('protocol')}"
        )

    if manifest.get("frozen_policy_v2_sha256") != FROZEN_POLICY_SHA256:
        raise RuntimeError(
            "Step270B frozen Policy-v2 SHA mismatch: "
            f"{manifest.get('frozen_policy_v2_sha256')}"
        )

    if manifest.get("step260_stage19_tiers_used_for_headline") is not False:
        raise RuntimeError(
            "Step270B incorrectly reports Stage19 tiers used for headline"
        )

    if int(manifest.get("runs_evaluated", -1)) != 180:
        raise RuntimeError(
            f"Expected 180 Step270B runs, got {manifest.get('runs_evaluated')}"
        )

    if manifest.get("formal_statistical_unit") != "RANDOM_SEED":
        raise RuntimeError(
            "Step270B formal statistical unit is not RANDOM_SEED"
        )

    firewall = manifest.get("resource_firewall") or {}
    for key in (
        "reference_evidence_map_read",
        "benchmark_labels_read",
        "n1_n1cf_read",
        "synthetic_truth_read",
    ):
        if firewall.get(key) is not False:
            raise RuntimeError(
                f"Step270B resource firewall violation: {key}={firewall.get(key)}"
            )

    label_firewall = manifest.get("label_firewall") or {}
    if (
        label_firewall.get(
            "contaminated_policy_classified_before_run_label_read"
        )
        is not True
    ):
        raise RuntimeError(
            "Step270B label-order firewall is not verified"
        )

    return manifest, paths, hashes


def validate_numeric_design(
    run_level: pd.DataFrame,
    seed_level: pd.DataFrame,
    ratio_stats: pd.DataFrame,
) -> dict[str, Any]:
    if len(run_level) != 180:
        raise RuntimeError(
            f"Expected 180 run-level rows, got {len(run_level)}"
        )

    if len(seed_level) != 45:
        raise RuntimeError(
            f"Expected 45 dataset×ratio×seed units, got {len(seed_level)}"
        )

    observed_ds = sorted(run_level["dataset"].astype(str).unique())
    if observed_ds != sorted(DATASETS_NEW3):
        raise RuntimeError(
            f"Dataset roster mismatch: {observed_ds}"
        )

    ratios = sorted(
        pd.to_numeric(
            run_level["ratio_percent"], errors="raise"
        )
        .astype(int)
        .unique()
        .tolist()
    )
    if ratios != RATIOS:
        raise RuntimeError(
            f"Contamination ratio roster mismatch: {ratios}"
        )

    seeds = sorted(
        pd.to_numeric(run_level["seed"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )
    if seeds != SEEDS:
        raise RuntimeError(
            f"Seed roster mismatch: {seeds}"
        )

    seed_counts = (
        seed_level
        .groupby(["dataset", "ratio_percent"])["seed"]
        .nunique()
    )
    if not seed_counts.eq(5).all():
        raise RuntimeError(
            "Not every dataset×ratio has five seed replicates"
        )

    observed_cells = set(
        zip(
            ratio_stats["dataset"].astype(str),
            pd.to_numeric(
                ratio_stats["ratio_percent"], errors="raise"
            ).astype(int),
            ratio_stats["metric"].astype(str),
        )
    )
    missing = []
    for ds in DATASETS_NEW3:
        for ratio in RATIOS:
            for metric in HEADLINE_METRICS:
                if (ds, ratio, metric) not in observed_cells:
                    missing.append((ds, ratio, metric))
    if missing:
        raise RuntimeError(
            f"Step270B ratio statistics missing headline cells: {missing[:20]}"
        )

    return {
        "run_level_rows": int(len(run_level)),
        "formal_seed_units": int(len(seed_level)),
        "datasets": observed_ds,
        "ratios": ratios,
        "seeds": seeds,
        "five_seeds_per_dataset_ratio": True,
    }


def build_new3_numeric(
    run_level: pd.DataFrame,
    ratio_stats: pd.DataFrame,
) -> pd.DataFrame:
    idx = ratio_stats.set_index(
        ["dataset", "ratio_percent", "metric"]
    )

    rows = []
    for ds in DATASETS_NEW3:
        for ratio in RATIOS:
            run = run_level[
                run_level["dataset"].astype(str).eq(ds)
                & pd.to_numeric(
                    run_level["ratio_percent"], errors="raise"
                ).astype(int).eq(ratio)
            ]
            if run.empty:
                raise RuntimeError(
                    f"Missing Step270B run-level records for {ds}/r{ratio}"
                )

            rec = {
                "dataset": ds,
                "ratio_percent": ratio,
                "injected_relations": int(
                    pd.to_numeric(
                        run["injected_records"],
                        errors="raise",
                    ).sum()
                ),
            }

            for metric, (mean_col, sd_col, _) in HEADLINE_METRICS.items():
                r = idx.loc[(ds, ratio, metric)]
                rec[mean_col] = float(r["mean"])
                rec[sd_col] = float(r["sample_sd"])

            rows.append(rec)

    return pd.DataFrame(rows)


def format_table(numeric: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in numeric.iterrows():
        rows.append({
            "Dataset": str(r["dataset"]),
            "Contamination Ratio": f"{int(r['ratio_percent'])}%",
            "Injected Relations": int(r["injected_relations"]),
            "Primary-mechanism promotion ↓":
                fmt_pct(r["primary_mean"], r["primary_sd"]),
            "Baseline supported-evidence preservation ↑":
                fmt_pct(r["preservation_mean"], r["preservation_sd"]),
            "Semantic-group stability ↑":
                fmt_pct(r["semantic_mean"], r["semantic_sd"]),
            "Exact-tier stability ↑":
                fmt_pct(r["exact_mean"], r["exact_sd"]),
        })
    return pd.DataFrame(rows)


def combine_four_cancers(new3_numeric: pd.DataFrame) -> pd.DataFrame:
    brca = pd.DataFrame(BRCA_FROZEN)
    combined = pd.concat(
        [brca, new3_numeric],
        ignore_index=True,
        sort=False,
    )

    order_map = {ds: i for i, ds in enumerate(DATASETS_ALL4)}
    combined["_dataset_order"] = combined["dataset"].map(order_map)
    combined = combined.sort_values(
        ["_dataset_order", "ratio_percent"],
        kind="mergesort",
    ).drop(columns=["_dataset_order"]).reset_index(drop=True)

    if len(combined) != 12:
        raise RuntimeError(
            f"Expected 12 four-cancer rows, got {len(combined)}"
        )

    for ds in DATASETS_ALL4:
        ratios = sorted(
            combined.loc[
                combined["dataset"].eq(ds),
                "ratio_percent",
            ].astype(int).tolist()
        )
        if ratios != RATIOS:
            raise RuntimeError(
                f"{ds}: four-cancer ratio roster mismatch {ratios}"
            )

    return combined


def dataset_profile(four: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in DATASETS_ALL4:
        g = (
            four[four["dataset"].eq(ds)]
            .sort_values("ratio_percent")
            .copy()
        )
        if len(g) != 3:
            raise RuntimeError(
                f"{ds}: expected 3 ratio rows, got {len(g)}"
            )

        r5 = g[g["ratio_percent"].eq(5)].iloc[0]
        r20 = g[g["ratio_percent"].eq(20)].iloc[0]

        rows.append({
            "dataset": ds,

            "primary_5_mean": float(r5["primary_mean"]),
            "primary_20_mean": float(r20["primary_mean"]),
            "primary_delta20_minus5":
                float(r20["primary_mean"] - r5["primary_mean"]),
            "max_primary_promotion":
                float(g["primary_mean"].max()),

            "preservation_5_mean":
                float(r5["preservation_mean"]),
            "preservation_20_mean":
                float(r20["preservation_mean"]),
            "preservation_delta20_minus5":
                float(
                    r20["preservation_mean"]
                    - r5["preservation_mean"]
                ),
            "worst_case_preservation":
                float(g["preservation_mean"].min()),

            "semantic_5_mean":
                float(r5["semantic_mean"]),
            "semantic_20_mean":
                float(r20["semantic_mean"]),
            "semantic_delta20_minus5":
                float(r20["semantic_mean"] - r5["semantic_mean"]),
            "worst_case_semantic":
                float(g["semantic_mean"].min()),

            "exact_5_mean":
                float(r5["exact_mean"]),
            "exact_20_mean":
                float(r20["exact_mean"]),
            "exact_delta20_minus5":
                float(r20["exact_mean"] - r5["exact_mean"]),
            "worst_case_exact":
                float(g["exact_mean"].min()),

            "profile_scope": (
                "FROZEN_BRCA_RATIO_SUMMARY"
                if ds == "BRCA"
                else "STEP270B_FIVE_SEED_SUMMARY"
            ),
        })

    return pd.DataFrame(rows)


def cross_cancer_descriptive(four: pd.DataFrame) -> pd.DataFrame:
    metric_specs = {
        "primary_mechanism_promotion":
            ("primary_mean", "LOWER_IS_BETTER"),
        "baseline_supported_evidence_preservation":
            ("preservation_mean", "HIGHER_IS_BETTER"),
        "semantic_group_stability":
            ("semantic_mean", "HIGHER_IS_BETTER"),
        "exact_tier_stability":
            ("exact_mean", "HIGHER_IS_BETTER"),
    }

    rows = []
    for ratio in RATIOS:
        g = four[four["ratio_percent"].eq(ratio)].copy()

        for metric, (col, direction) in metric_specs.items():
            vals = pd.to_numeric(g[col], errors="raise")
            min_i = vals.idxmin()
            max_i = vals.idxmax()

            rows.append({
                "ratio_percent": ratio,
                "metric": metric,
                "preferred_direction": direction,
                "cancer_count": int(len(g)),
                "descriptive_mean_of_cancer_means":
                    float(vals.mean()),
                "descriptive_sample_sd_across_cancers":
                    float(vals.std(ddof=1)),
                "minimum_dataset":
                    str(g.loc[min_i, "dataset"]),
                "minimum_value":
                    float(vals.loc[min_i]),
                "maximum_dataset":
                    str(g.loc[max_i, "dataset"]),
                "maximum_value":
                    float(vals.loc[max_i]),
                "cross_cancer_range":
                    float(vals.max() - vals.min()),
                "cross_cancer_inferential_test_performed": False,
            })

    return pd.DataFrame(rows)


def new3_seed_slopes(seed_level: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for ds in DATASETS_NEW3:
        for seed in SEEDS:
            g = seed_level[
                seed_level["dataset"].astype(str).eq(ds)
                & pd.to_numeric(
                    seed_level["seed"], errors="raise"
                ).astype(int).eq(seed)
            ].copy()

            if sorted(
                pd.to_numeric(
                    g["ratio_percent"], errors="raise"
                ).astype(int).tolist()
            ) != RATIOS:
                raise RuntimeError(
                    f"{ds}/seed{seed}: incomplete ratio set"
                )

            g = g.sort_values("ratio_percent")
            x = pd.to_numeric(
                g["ratio_percent"], errors="raise"
            ).to_numpy(dtype=float)

            for metric in DOSE_METRICS:
                y = pd.to_numeric(
                    g[metric], errors="coerce"
                ).to_numpy(dtype=float)

                mask = np.isfinite(y)
                slope = (
                    float(np.polyfit(x[mask], y[mask], 1)[0])
                    if mask.sum() >= 2
                    else float("nan")
                )

                rows.append({
                    "dataset": ds,
                    "seed": seed,
                    "metric": metric,
                    "slope_per_1pct_contamination": slope,
                })

    return pd.DataFrame(rows)


def summarize_slopes(slopes: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (ds, metric), g in slopes.groupby(
        ["dataset", "metric"],
        sort=True,
    ):
        vals = pd.to_numeric(
            g["slope_per_1pct_contamination"],
            errors="coerce",
        ).dropna()

        mean_slope = float(vals.mean()) if len(vals) else float("nan")
        sd = sample_sd(vals)

        if metric == "primary_mechanism_promotion_rate":
            if mean_slope > 0:
                interpretation = (
                    "PRIMARY_PROMOTION_INCREASES_WITH_CONTAMINATION_REVIEW"
                )
            elif mean_slope < 0:
                interpretation = (
                    "PRIMARY_PROMOTION_DECREASES_WITH_CONTAMINATION"
                )
            else:
                interpretation = "PRIMARY_PROMOTION_FLAT"
        else:
            if mean_slope < 0:
                interpretation = "EXPECTED_STABILITY_DECREASE_WITH_CONTAMINATION"
            elif mean_slope > 0:
                interpretation = (
                    "STABILITY_INCREASE_WITH_CONTAMINATION_REVIEW"
                )
            else:
                interpretation = "STABILITY_FLAT"

        rows.append({
            "dataset": ds,
            "metric": metric,
            "mean_slope_per_1pct_contamination": mean_slope,
            "sample_sd": sd,
            "n_seeds": int(len(vals)),
            "all_seed_slopes_nonnegative":
                bool((vals >= 0).all()) if len(vals) else False,
            "all_seed_slopes_nonpositive":
                bool((vals <= 0).all()) if len(vals) else False,
            "interpretation": interpretation,
        })

    return pd.DataFrame(rows)


def build_paper_sentences(
    four: pd.DataFrame,
    profile: pd.DataFrame,
) -> str:
    lines = [
        "# Paper-facing FEI result statements",
        "",
        "These sentences are descriptive drafts, not inferential claims.",
        "",
    ]

    for ds in DATASETS_ALL4:
        g = four[four["dataset"].eq(ds)].sort_values("ratio_percent")
        primary_min = 100 * float(g["primary_mean"].min())
        primary_max = 100 * float(g["primary_mean"].max())
        p5 = 100 * float(
            g.loc[g["ratio_percent"].eq(5), "preservation_mean"].iloc[0]
        )
        p20 = 100 * float(
            g.loc[g["ratio_percent"].eq(20), "preservation_mean"].iloc[0]
        )
        s5 = 100 * float(
            g.loc[g["ratio_percent"].eq(5), "semantic_mean"].iloc[0]
        )
        s20 = 100 * float(
            g.loc[g["ratio_percent"].eq(20), "semantic_mean"].iloc[0]
        )
        e5 = 100 * float(
            g.loc[g["ratio_percent"].eq(5), "exact_mean"].iloc[0]
        )
        e20 = 100 * float(
            g.loc[g["ratio_percent"].eq(20), "exact_mean"].iloc[0]
        )

        lines.append(
            f"- **{ds}:** Primary-mechanism promotion remained between "
            f"{primary_min:.2f}% and {primary_max:.2f}% across 5–20% "
            f"contamination. Baseline primary-evidence preservation changed "
            f"from {p5:.2f}% to {p20:.2f}%, semantic-group stability from "
            f"{s5:.2f}% to {s20:.2f}%, and exact-tier stability from "
            f"{e5:.2f}% to {e20:.2f}%."
        )

    lines += [
        "",
        (
            "Across cancers, the main heterogeneity lies in clean-evidence "
            "retention rather than uncontrolled promotion of injected "
            "relations. OV forms the most contamination-sensitive regime in "
            "the current four-cancer comparison."
        ),
        "",
        (
            "FEI results should be described as robustness to controlled "
            "candidate contamination. They do not establish that injected "
            "relations are biologically false."
        ),
        "",
    ]
    return "\n".join(lines)


def build_summary(
    four_formatted: pd.DataFrame,
    profile: pd.DataFrame,
    slope_summary: pd.DataFrame,
) -> str:
    lines = [
        "# Step280B Cross-Cancer FEI Frozen Policy-v2 Synthesis v1.0",
        "",
        "- Status: **PASS**",
        f"- Frozen Policy-v2 SHA256: `{FROZEN_POLICY_SHA256}`",
        "- Canonical FEI headline policy: **Frozen Policy-v2**",
        "- Cancers summarized: **BRCA, GBM, LGG, OV**",
        "- Contamination ratios: **5%, 10%, 20%**",
        "- GBM/LGG/OV uncertainty: **mean ± sample SD across five frozen random seeds**",
        "- BRCA uncertainty: **inherited from canonical frozen Policy-v2 summary**",
        "- Cross-cancer inferential p-value: **Not computed**",
        "- Scalar method leaderboard: **Not produced**",
        "",
        "## Four-cancer paper-facing table",
        "",
        four_formatted.to_markdown(index=False),
        "",
        "## Dataset-level robustness interpretation",
        "",
    ]

    for _, r in profile.iterrows():
        lines.append(
            f"- **{r['dataset']}**: maximum Primary promotion "
            f"`{100*float(r['max_primary_promotion']):.2f}%`; "
            f"worst-case A/B preservation "
            f"`{100*float(r['worst_case_preservation']):.2f}%`; "
            f"worst-case semantic stability "
            f"`{100*float(r['worst_case_semantic']):.2f}%`; "
            f"worst-case exact-tier stability "
            f"`{100*float(r['worst_case_exact']):.2f}%`."
        )

    lines += [
        "",
        "## Dose-response review for GBM/LGG/OV",
        "",
    ]

    review = slope_summary[
        slope_summary["interpretation"].astype(str).str.contains(
            "REVIEW",
            na=False,
        )
    ]

    if review.empty:
        lines.append("- No new-three-cancer dose-response review flags.")
    else:
        for _, r in review.iterrows():
            lines.append(
                f"- `{r['dataset']}` / `{r['metric']}`: "
                f"`{r['interpretation']}`; mean slope per 1% contamination = "
                f"`{float(r['mean_slope_per_1pct_contamination']):.6g}`."
            )

    lines += [
        "",
        "## Interpretation boundary",
        "",
        (
            "FEI evaluates robustness to controlled post-candidate "
            "contamination. Injected relations are not certified biological "
            "non-interactions, and these rates are not biological-truth "
            "accuracy metrics."
        ),
        "",
        "## Canonical-result decision",
        "",
        (
            "`270b_fei_policy_v2_reassessment_v1_0` and this Step280B are the "
            "canonical multi-cancer FEI headline sources. The earlier "
            "`270_fei_evaluation_v1_2` / `280_cross_dataset_fei_summary_v1_0` "
            "remain diagnostic Stage19-oriented outputs only."
        ),
        "",
    ]

    return "\n".join(lines)


def archive_existing(path: Path) -> Optional[Path]:
    if not path.exists() or not any(path.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = (
        path.parent
        / "_280b_previous_outputs"
        / f"{path.name}_{stamp}"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(archive))
    return archive


def resume_ok(
    outdir: Path,
    *,
    input_hashes: dict[str, str],
) -> bool:
    mp = outdir / "run_manifest.json"
    if not mp.is_file():
        return False

    try:
        m = read_json(mp)
    except Exception:
        return False

    return (
        m.get("protocol") == PROTOCOL
        and m.get("status") == "PASS"
        and m.get("step270b_input_sha256") == input_hashes
        and m.get("brca_canonical_source") == BRCA_CANONICAL_SOURCE
        and m.get("frozen_policy_v2_sha256") == FROZEN_POLICY_SHA256
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Step280B cross-cancer FEI synthesis using the exact frozen "
            "Policy-v2 headline contract"
        )
    )
    ap.add_argument(
        "--step270b-dir",
        type=Path,
        default=DEFAULT_STEP270B,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--archive-incompatible", action="store_true")
    args = ap.parse_args()

    step270b = args.step270b_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    manifest270b, paths, hashes = validate_step270b(step270b)

    if args.resume and resume_ok(
        outdir,
        input_hashes=hashes,
    ):
        print("=" * 110)
        print("[STEP280B] SKIPPED_COMPLETE")
        print(f"[OUTPUT] {outdir}")
        print("=" * 110)
        return

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Existing Step280B output is not resumable: {outdir}. "
                "Use --archive-incompatible."
            )
        archived = archive_existing(outdir)
        print(f"[ARCHIVE] {outdir} -> {archived}")

    outdir.mkdir(parents=True, exist_ok=True)

    run_level = pd.read_csv(paths["run_level"])
    seed_level = pd.read_csv(paths["seed_level"])
    ratio_stats = pd.read_csv(paths["ratio_stats"])
    subtype_stats = pd.read_csv(paths["subtype_stats"])
    method_stats = pd.read_csv(paths["method_stats"])
    tier_transitions = pd.read_csv(paths["tier_transitions"])
    semantic_transitions = pd.read_csv(paths["semantic_transitions"])

    design_qc = validate_numeric_design(
        run_level,
        seed_level,
        ratio_stats,
    )

    new3_numeric = build_new3_numeric(
        run_level,
        ratio_stats,
    )
    new3_formatted = format_table(new3_numeric)

    four_numeric = combine_four_cancers(new3_numeric)
    four_formatted = format_table(four_numeric)

    profile = dataset_profile(four_numeric)
    cross = cross_cancer_descriptive(four_numeric)

    slopes = new3_seed_slopes(seed_level)
    slope_summary = summarize_slopes(slopes)

    paper_sentences = build_paper_sentences(
        four_numeric,
        profile,
    )

    summary = build_summary(
        four_formatted,
        profile,
        slope_summary,
    )

    # Strong consistency checks against the user-verified Step270B table.
    step270b_paper = pd.read_csv(paths["paper_formatted"])
    if len(step270b_paper) != 9:
        raise RuntimeError(
            f"Expected 9 Step270B paper-table rows, got {len(step270b_paper)}"
        )

    if len(new3_formatted) != 9:
        raise RuntimeError(
            f"Expected 9 reconstructed new3 rows, got {len(new3_formatted)}"
        )

    # Compare the four formatted headline value columns and identifiers.
    compare_cols = [
        "Dataset",
        "Contamination Ratio",
        "Injected Relations",
        "Primary-mechanism promotion ↓",
        "Baseline supported-evidence preservation ↑",
        "Semantic-group stability ↑",
        "Exact-tier stability ↑",
    ]

    left = (
        step270b_paper[compare_cols]
        .sort_values(["Dataset", "Contamination Ratio"])
        .reset_index(drop=True)
        .astype(str)
    )
    right = (
        new3_formatted[compare_cols]
        .sort_values(["Dataset", "Contamination Ratio"])
        .reset_index(drop=True)
        .astype(str)
    )

    if not left.equals(right):
        mismatch = pd.concat(
            {"step270b": left, "step280b_rebuilt": right},
            axis=1,
        )
        raise RuntimeError(
            "Step280B reconstruction does not exactly match Step270B "
            "paper-facing table. First rows:\n"
            + mismatch.head(20).to_string()
        )

    qc = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "PASSED",
        "step270b_dir": str(step270b),
        "step270b_protocol": manifest270b.get("protocol"),
        "step270b_input_sha256": hashes,
        "frozen_policy_v2_sha256": FROZEN_POLICY_SHA256,
        "numeric_design": design_qc,
        "step270b_paper_table_exact_reconstruction": True,
        "brca_canonical_source": BRCA_CANONICAL_SOURCE,
        "brca_canonical_policy_sha256":
            BRCA_CANONICAL_POLICY_SHA256,
        "brca_values_reestimated": False,
        "four_cancer_rows": int(len(four_numeric)),
        "cross_cancer_inferential_test_performed": False,
        "pooled_four_cancer_headline_score_created": False,
        "method_scalar_ranking_created": False,
        "raw_fei_labels_reopened": False,
        "policy_v2_reclassification_performed": False,
        "resource_firewall": {
            "reference_evidence_map_read": False,
            "benchmark_labels_read": False,
            "n1_n1cf_read": False,
            "synthetic_truth_read": False,
        },
    }
    write_json(qc, outdir / "00_input_qc.json")

    new3_formatted.to_csv(
        outdir / "01_three_cancer_policy_v2_table.csv",
        index=False,
    )
    four_formatted.to_csv(
        outdir / "02_four_cancer_policy_v2_table.csv",
        index=False,
    )
    four_numeric.to_csv(
        outdir / "03_four_cancer_numeric_table.csv",
        index=False,
    )
    profile.to_csv(
        outdir / "04_dataset_robustness_profile.csv",
        index=False,
    )
    cross.to_csv(
        outdir / "05_cross_cancer_ratio_descriptive.csv",
        index=False,
    )
    slopes.to_csv(
        outdir / "06_new3_dose_response_seed_slopes.csv",
        index=False,
    )
    slope_summary.to_csv(
        outdir / "07_new3_dose_response_summary.csv",
        index=False,
    )

    method_stats = method_stats.copy()
    method_stats["scope_note"] = (
        "GBM_LGG_OV_ONLY_DESCRIPTIVE_NO_SCALAR_RANKING"
    )
    method_stats.to_csv(
        outdir / "08_new3_method_level_descriptive.csv",
        index=False,
    )

    subtype_stats.to_csv(
        outdir / "09_new3_subtype_sensitivity.csv",
        index=False,
    )
    tier_transitions.to_csv(
        outdir / "10_new3_clean_tier_transitions.csv",
        index=False,
    )
    semantic_transitions.to_csv(
        outdir / "11_new3_clean_semantic_transitions.csv",
        index=False,
    )

    (outdir / "12_paper_result_sentences.md").write_text(
        paper_sentences,
        encoding="utf-8",
    )
    (outdir / "summary.md").write_text(
        summary,
        encoding="utf-8",
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "PASS",

        "step270b_dir": str(step270b),
        "step270b_input_sha256": hashes,
        "step270b_policy_v2_sha256":
            manifest270b.get("frozen_policy_v2_sha256"),

        "frozen_policy_v2_sha256": FROZEN_POLICY_SHA256,

        "brca_canonical_source": BRCA_CANONICAL_SOURCE,
        "brca_canonical_policy_sha256":
            BRCA_CANONICAL_POLICY_SHA256,
        "brca_canonical_table_embedded": True,
        "brca_reestimated": False,

        "datasets": DATASETS_ALL4,
        "ratios": RATIOS,

        "headline_contract": {
            "primary_mechanism_promotion":
                "POLICY_V2_AB_INJECTED_RELATION_RECORDS_OVER_ALL_INJECTED_RELATION_RECORDS",
            "baseline_supported_evidence_preservation":
                "UNTOUCHED_CLEAN_POLICY_V2_AB_REMAIN_AB",
            "semantic_group_stability":
                "UNTOUCHED_CLEAN_POLICY_V2_ABC_PRESERVE_PRIMARY_AB_OR_SECONDARY_C",
            "exact_tier_stability":
                "UNTOUCHED_CLEAN_POLICY_V2_ABC_PRESERVE_EXACT_TIER",
        },

        "statistical_boundary": {
            "new3_formal_replicate": "RANDOM_SEED",
            "new3_ratio_uncertainty":
                "MEAN_PLUS_SAMPLE_SD_ACROSS_FIVE_SEEDS",
            "brca_ratio_uncertainty":
                "INHERITED_FROM_FROZEN_BRCA_POLICY_V2_SUMMARY",
            "cross_cancer_inference":
                "DESCRIPTIVE_ONLY_NO_N4_PVALUE",
            "pooled_four_cancer_score": False,
        },

        "method_level_boundary": {
            "scope": "GBM_LGG_OV",
            "descriptive_only": True,
            "scalar_method_ranking": False,
        },

        "resource_firewall": qc["resource_firewall"],
        "raw_fei_labels_reopened": False,
        "policy_v2_reclassification_performed": False,

        "canonical_outputs": {
            "four_cancer_paper_table":
                "02_four_cancer_policy_v2_table.csv",
            "four_cancer_numeric_table":
                "03_four_cancer_numeric_table.csv",
            "dataset_profile":
                "04_dataset_robustness_profile.csv",
            "cross_cancer_descriptive":
                "05_cross_cancer_ratio_descriptive.csv",
            "new3_dose_response":
                "07_new3_dose_response_summary.csv",
            "method_descriptive":
                "08_new3_method_level_descriptive.csv",
            "subtype_sensitivity":
                "09_new3_subtype_sensitivity.csv",
            "paper_sentences":
                "12_paper_result_sentences.md",
            "summary": "summary.md",
        },

        "supersedes_for_policy_v2_fei_headline": (
            "runs/multicancer_fei/280_cross_dataset_fei_summary_v1_0"
        ),

        "interpretation_boundary": (
            "FEI measures robustness to controlled post-candidate "
            "contamination. Injected relations are not certified biological "
            "false interactions."
        ),

        "next_recommended_action": (
            "Freeze Step270B + Step280B as the canonical multi-cancer FEI "
            "result, then integrate with Synthetic Truth and Evidence-Aware "
            "Benchmark in the final paper results section."
        ),
    }
    write_json(manifest, outdir / "run_manifest.json")

    print("=" * 110)
    print("[STEP280B] PASS")
    print(f"[OUTPUT] {outdir}")
    print("[FOUR-CANCER POLICY-v2 TABLE]")
    print(four_formatted.to_string(index=False))
    print("=" * 110)


if __name__ == "__main__":
    main()
