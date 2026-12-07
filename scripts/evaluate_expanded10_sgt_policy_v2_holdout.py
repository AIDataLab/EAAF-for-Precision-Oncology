#!/usr/bin/env python3


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DATASET = "SGT_DREAM4_FULL_seed20260811"
RUN = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / DATASET
)

FINAL = (
    RUN
    / "05_final_integration_v2_frozen_expanded10_roster_v1_0"
    / "final_audited_edges_v2_all_conditions.parquet"
)
FINAL_VALIDATION = (
    RUN
    / "05_final_integration_v2_frozen_expanded10_roster_v1_0"
    / "validation.json"
)
FINAL_MANIFEST = (
    RUN
    / "05_final_integration_v2_frozen_expanded10_roster_v1_0"
    / "run_manifest.json"
)

TRUTH = RUN / "90_ground_truth_private/truth_pair_universe.parquet"

HISTORICAL_EVALUATOR = ROOT / "scripts/frozen/evaluate_sgt_policy_v2_holdout.py"
EXPECTED_EVALUATOR_SHA = (
    "93c0337cc739f32214aae7a1165fa72ea715204256fae3486bd594631fceb944"
)

OUT = (
    RUN
    / "91_ground_truth_evaluation"
    / "policy_v2_holdout_expanded10_roster_v1_0"
)

HOLDOUT = [1, 2, 3, 4]
EXPECTED_FINAL_COUNTS = {
    0: 1123,
    1: 1045,
    2: 936,
    3: 921,
    4: 964,
}

EXPECTED_POLICY_SHA = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_historical_evaluator(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    actual = sha256_file(path)
    if actual != EXPECTED_EVALUATOR_SHA:
        raise RuntimeError(
            "Historical Step-58 SHA256 mismatch:\n"
            f"  expected={EXPECTED_EVALUATOR_SHA}\n"
            f"  observed={actual}"
        )

    spec = importlib.util.spec_from_file_location(
        "historical_sgt_policy_v2_holdout_evaluator",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise ImportError(path)

    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    for name in ["pair_key", "rate", "one_subtype", "HOLDOUT"]:
        if not hasattr(mod, name):
            raise RuntimeError(
                f"Historical Step-58 missing required symbol: {name}"
            )

    if list(mod.HOLDOUT) != HOLDOUT:
        raise RuntimeError(
            f"Historical holdout definition changed: {mod.HOLDOUT}"
        )

    return mod


def verify_frozen_final(
    final_path: Path,
    validation_path: Path,
    manifest_path: Path,
) -> pd.DataFrame:
    for p in [final_path, validation_path, manifest_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    validation = json.loads(
        validation_path.read_text(encoding="utf-8")
    )
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if validation.get("status") != "PASS":
        raise RuntimeError("112H validation is not PASS.")

    if validation.get("truth_accessed") not in (False, 0):
        raise RuntimeError(
            "112H does not certify truth_accessed=False."
        )

    if validation.get("policy_retuned") not in (False, 0):
        raise RuntimeError("112H reports policy_retuned=True.")

    if manifest.get("frozen_policy_sha256") != EXPECTED_POLICY_SHA:
        raise RuntimeError(
            "112H frozen Policy-v2 SHA does not match the frozen contract."
        )

    if manifest.get("condition0_used_for_new_tuning") not in (False, 0):
        raise RuntimeError(
            "112H reports condition 0 was used for new tuning."
        )

    if not manifest.get(
        "all_conditions_classified_before_holdout_truth", False
    ):
        raise RuntimeError(
            "112H does not certify all conditions were classified "
            "before holdout truth."
        )

    df = pd.read_parquet(final_path).copy()

    counts = {
        int(k): int(v)
        for k, v in df.groupby("subtype").size().to_dict().items()
    }
    if counts != EXPECTED_FINAL_COUNTS:
        raise RuntimeError(
            f"Final candidate counts changed: {counts}"
        )

    required = {
        "subtype",
        "skeleton_gene_a",
        "skeleton_gene_b",
        "integration_tier_v2",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(
            "Frozen final table missing fields: "
            + ", ".join(missing)
        )

    return df


def preflight(args: argparse.Namespace) -> None:
    final = verify_frozen_final(
        args.final.resolve(),
        args.final_validation.resolve(),
        args.final_manifest.resolve(),
    )
    evaluator = load_historical_evaluator(
        args.historical_evaluator.resolve()
    )

    truth_path = args.truth.resolve()
    if not truth_path.exists():
        raise FileNotFoundError(truth_path)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "protocol": "EXPANDED10_ROSTER_SGT_POLICY_V2_HOLDOUT_V1_0",
        "stage": "preflight",
        "status": "PASS",
        "created_at_utc": utcnow(),
        "private_truth_content_read": False,
        "truth_path_exists": True,
        "formal_holdout_conditions": HOLDOUT,
        "development_condition_excluded": 0,
        "source_final": str(args.final.resolve()),
        "source_final_sha256": sha256_file(args.final.resolve()),
        "source_final_rows": int(len(final)),
        "historical_evaluator": str(
            args.historical_evaluator.resolve()
        ),
        "historical_evaluator_sha256": sha256_file(
            args.historical_evaluator.resolve()
        ),
        "expected_evaluator_sha256": EXPECTED_EVALUATOR_SHA,
        "metric_function_origin": (
            "Historical Step-58 one_subtype() and rate() imported unchanged."
        ),
        "historical_holdout": list(evaluator.HOLDOUT),
        "policy_modified_after_truth": False,
    }
    write_json(
        manifest,
        out_dir / "preflight_manifest.json",
    )

    print("[PASS] 112I preflight")
    print("[FINAL ROWS]", len(final))
    print("[HOLDOUT]", HOLDOUT)
    print(
        "[HISTORICAL EVALUATOR SHA256]",
        sha256_file(args.historical_evaluator.resolve()),
    )
    print("[PRIVATE TRUTH CONTENT READ] False")


def run_eval(args: argparse.Namespace) -> None:
    final = verify_frozen_final(
        args.final.resolve(),
        args.final_validation.resolve(),
        args.final_manifest.resolve(),
    )
    hist = load_historical_evaluator(
        args.historical_evaluator.resolve()
    )

    truth_path = args.truth.resolve()
    if not truth_path.exists():
        raise FileNotFoundError(truth_path)

    out_dir = args.out_dir.resolve()
    metrics_path = out_dir / "holdout_metrics_by_condition.csv"

    if metrics_path.exists():
        if not args.force:
            raise RuntimeError(
                f"Holdout output already exists: {metrics_path}. "
                "Use --force only to rebuild this version."
            )
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    # PRIVATE TRUTH FIRST OPENED HERE FOR EXPANDED10-ROSTER HOLDOUT.
    universe = pd.read_parquet(truth_path).copy()

    # Strict holdout filter: conditions 1..4 only.
    final_holdout = final[
        final["subtype"].astype(int).isin(HOLDOUT)
    ].copy()
    universe_holdout = universe[
        universe["subtype"].astype(int).isin(HOLDOUT)
    ].copy()

    if final_holdout[
        "subtype"
    ].astype(int).eq(0).any():
        raise RuntimeError(
            "Development condition 0 leaked into holdout final table."
        )

    if universe_holdout[
        "subtype"
    ].astype(int).eq(0).any():
        raise RuntimeError(
            "Development condition 0 leaked into holdout truth table."
        )

    # Use historical Step-58 pair_key unchanged.
    final_holdout["_key"] = [
        "%d::%s"
        % (
            int(s),
            hist.pair_key(a, b),
        )
        for s, a, b in zip(
            final_holdout["subtype"],
            final_holdout["skeleton_gene_a"],
            final_holdout["skeleton_gene_b"],
        )
    ]

    universe_holdout["_key"] = [
        "%d::%s"
        % (
            int(s),
            hist.pair_key(a, b),
        )
        for s, a, b in zip(
            universe_holdout["subtype"],
            universe_holdout["pair_gene1"],
            universe_holdout["pair_gene2"],
        )
    ]

    if final_holdout["_key"].duplicated().any():
        raise RuntimeError(
            "Duplicate holdout final condition+pair keys."
        )
    if universe_holdout["_key"].duplicated().any():
        raise RuntimeError(
            "Duplicate holdout truth condition+pair keys."
        )

    aligned = final_holdout.merge(
        universe_holdout[
            [
                "_key",
                "is_true_skeleton_edge",
                "pair_type",
            ]
        ],
        on="_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (aligned["_merge"] != "both").any():
        bad = aligned.loc[
            aligned["_merge"] != "both",
            [
                "subtype",
                "skeleton_gene_a",
                "skeleton_gene_b",
            ],
        ].head(20)
        raise RuntimeError(
            "Some final holdout edges are absent from truth universe:\n"
            + bad.to_string(index=False)
        )

    aligned = aligned.drop(columns=["_merge"])

    # Exact historical Step-58 per-condition metric function.
    rows = [
        hist.one_subtype(
            aligned,
            universe_holdout,
            s,
        )
        for s in HOLDOUT
    ]
    per = pd.DataFrame(rows)
    per.to_csv(
        metrics_path,
        index=False,
    )

    # Exact historical macro selection rule.
    metric_cols = [
        c
        for c in per.columns
        if c != "subtype"
        and any(
            k in c
            for k in [
                "precision",
                "enrichment",
                "retention",
                "promotion",
                "coverage",
            ]
        )
    ]

    macro_rows = []
    for c in metric_cols:
        vals = pd.to_numeric(
            per[c],
            errors="coerce",
        ).dropna()

        macro_rows.append(
            {
                "metric": c,
                "macro_mean": float(vals.mean()),
                "sample_sd": (
                    float(vals.std(ddof=1))
                    if len(vals) > 1
                    else float("nan")
                ),
                "n_subtypes": int(len(vals)),
            }
        )

    macro = pd.DataFrame(macro_rows)
    macro.to_csv(
        out_dir / "holdout_macro_mean_sd.csv",
        index=False,
    )

    # Exact historical pooled definitions.
    cand_n = int(per["candidate_union_edges"].sum())
    cand_t = int(
        per["candidate_union_true_edges"].sum()
    )
    cand_f = int(
        per["candidate_union_nontruth_edges"].sum()
    )

    prim_n = int(per["primary_edges"].sum())
    prim_t = int(per["primary_true_edges"].sum())
    prim_f = int(
        per["primary_nontruth_edges"].sum()
    )

    cand_p = hist.rate(cand_t, cand_n)
    prim_p = hist.rate(prim_t, prim_n)

    pooled = {
        "candidate_union_edges": cand_n,
        "candidate_union_true_edges": cand_t,
        "candidate_union_precision": cand_p,
        "primary_edges": prim_n,
        "primary_true_edges": prim_t,
        "primary_precision": prim_p,
        "primary_enrichment_vs_candidate": (
            prim_p / cand_p
            if cand_p > 0
            else float("nan")
        ),
        "primary_truth_retention": hist.rate(
            prim_t,
            cand_t,
        ),
        "primary_nontruth_promotion": hist.rate(
            prim_f,
            cand_f,
        ),
    }

    write_json(
        pooled,
        out_dir / "pooled_summary.json",
    )

    aligned.drop(
        columns=["_key"]
    ).to_parquet(
        out_dir / "holdout_truth_alignment.parquet",
        index=False,
    )

    # Technical/protocol checks, not performance tuning.
    holdout_candidate_counts = {
        int(row["subtype"]): int(row["candidate_union_edges"])
        for _, row in per.iterrows()
    }
    expected_holdout_counts = {
        s: EXPECTED_FINAL_COUNTS[s]
        for s in HOLDOUT
    }
    if holdout_candidate_counts != expected_holdout_counts:
        raise RuntimeError(
            "Holdout candidate counts changed during truth alignment: "
            f"{holdout_candidate_counts}"
        )

    lines = [
        "# Expanded10-roster SGT Policy-v2 Holdout Evaluation",
        "",
        "- Holdout conditions: `1,2,3,4`",
        "- Condition 0 included in formal holdout metrics: **False**",
        "- Private truth first read for Expanded10-roster holdout here: **True**",
        "- Policy modified after opening holdout truth: **False**",
        f"- Historical Step-58 SHA256: `{sha256_file(args.historical_evaluator.resolve())}`",
        "",
        "## Per-condition metrics",
        "",
        per.to_markdown(index=False),
        "",
        "## Macro mean ± sample SD",
        "",
        macro.to_markdown(index=False),
        "",
        "## Pooled secondary summary",
        "",
    ]

    for k, v in pooled.items():
        lines.append(
            "- %s: `%s`"
            % (
                k,
                ("%.6f" % v)
                if isinstance(v, float)
                else v,
            )
        )

    lines += [
        "",
        "## Historical interpretation rule",
        "",
        (
            "As in historical Step 58, the directional framework-validity "
            "criterion is Primary A/B truth enrichment > 1 and truth "
            "retention greater than nontruth promotion. Full-truth candidate "
            "coverage remains descriptive only."
        ),
        "",
        "No threshold, tier rule, candidate set, or metric definition was "
        "changed after opening holdout truth.",
        "",
    ]

    (out_dir / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    write_json(
        {
            "protocol": "EXPANDED10_ROSTER_SGT_POLICY_V2_HOLDOUT_V1_0",
            "status": "PASS",
            "created_at_utc": utcnow(),
            "truth_accessed": True,
            "truth_first_access_stage": "112I_run",
            "holdout_conditions": HOLDOUT,
            "development_condition_excluded": 0,
            "policy_modified_after_holdout_truth": False,
            "policy_retuned_after_holdout_truth": False,
            "candidate_set_changed_after_truth": False,
            "metric_definition_changed": False,
            "historical_evaluator": str(
                args.historical_evaluator.resolve()
            ),
            "historical_evaluator_sha256": sha256_file(
                args.historical_evaluator.resolve()
            ),
            "expected_evaluator_sha256": EXPECTED_EVALUATOR_SHA,
            "metric_function_origin": (
                "Historical Step-58 one_subtype(), rate(), and pair_key()."
            ),
            "source_final": str(args.final.resolve()),
            "source_final_sha256": sha256_file(
                args.final.resolve()
            ),
            "truth_universe": str(truth_path),
            "truth_universe_sha256": sha256_file(
                truth_path
            ),
            "pooled_summary": pooled,
            "next_stage_if_pass": (
                "112J same-protocol Base6 vs Expanded9 SGT comparison."
            ),
        },
        out_dir / "run_manifest.json",
    )

    print("[PASS] 112I strict holdout evaluation")
    print(per.to_string(index=False))
    print(
        "[POOLED PRIMARY ENRICHMENT]",
        "%.6f" % pooled["primary_enrichment_vs_candidate"],
    )
    print(
        "[POOLED PRIMARY TRUTH RETENTION]",
        "%.6f" % pooled["primary_truth_retention"],
    )
    print(
        "[POOLED PRIMARY NONTRUTH PROMOTION]",
        "%.6f" % pooled["primary_nontruth_promotion"],
    )
    print("[SUMMARY]", out_dir / "summary.md")


def validate(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    per_path = (
        out_dir
        / "holdout_metrics_by_condition.csv"
    )
    macro_path = (
        out_dir
        / "holdout_macro_mean_sd.csv"
    )
    pooled_path = (
        out_dir
        / "pooled_summary.json"
    )
    aligned_path = (
        out_dir
        / "holdout_truth_alignment.parquet"
    )
    manifest_path = (
        out_dir
        / "run_manifest.json"
    )

    for p in [
        per_path,
        macro_path,
        pooled_path,
        aligned_path,
        manifest_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    per = pd.read_csv(per_path)
    aligned = pd.read_parquet(aligned_path)
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    errors = []

    if manifest.get("status") != "PASS":
        errors.append(
            "run_manifest status is not PASS"
        )
    if manifest.get("truth_accessed") is not True:
        errors.append(
            "truth_accessed is not True"
        )
    if manifest.get(
        "policy_modified_after_holdout_truth"
    ) not in (False, 0):
        errors.append(
            "policy modified after holdout truth"
        )
    if manifest.get(
        "candidate_set_changed_after_truth"
    ) not in (False, 0):
        errors.append(
            "candidate set changed after truth"
        )
    if manifest.get(
        "metric_definition_changed"
    ) not in (False, 0):
        errors.append(
            "metric definition changed"
        )
    if (
        manifest.get("historical_evaluator_sha256")
        != EXPECTED_EVALUATOR_SHA
    ):
        errors.append(
            "historical evaluator SHA mismatch"
        )

    observed_conditions = sorted(
        per["subtype"].astype(int).tolist()
    )
    if observed_conditions != HOLDOUT:
        errors.append(
            f"Formal holdout conditions={observed_conditions}"
        )

    if aligned[
        "subtype"
    ].astype(int).eq(0).any():
        errors.append(
            "condition 0 found in holdout truth alignment"
        )

    expected_holdout_counts = {
        s: EXPECTED_FINAL_COUNTS[s]
        for s in HOLDOUT
    }
    observed_counts = {
        int(k): int(v)
        for k, v in aligned.groupby(
            "subtype"
        ).size().to_dict().items()
    }
    if observed_counts != expected_holdout_counts:
        errors.append(
            "aligned holdout row counts mismatch: "
            f"{observed_counts}"
        )

    status = (
        "PASS"
        if not errors
        else "FAIL"
    )

    write_json(
        {
            "protocol": "EXPANDED10_ROSTER_SGT_POLICY_V2_HOLDOUT_V1_0",
            "status": status,
            "validated_at_utc": utcnow(),
            "truth_accessed": True,
            "holdout_conditions": HOLDOUT,
            "development_condition_excluded": 0,
            "historical_evaluator_sha256": EXPECTED_EVALUATOR_SHA,
            "policy_modified_after_holdout_truth": False,
            "candidate_set_changed_after_truth": False,
            "metric_definition_changed": False,
            "aligned_counts_by_condition": observed_counts,
            "errors": errors,
        },
        out_dir / "validation.json",
    )

    print(f"[{status}] 112I validate")
    print(per.to_string(index=False))

    if errors:
        raise RuntimeError(
            "112I validation failed:\n- "
            + "\n- ".join(errors)
        )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=[
            "preflight",
            "run",
            "validate",
            "all",
        ],
    )
    ap.add_argument(
        "--final",
        type=Path,
        default=FINAL,
    )
    ap.add_argument(
        "--final-validation",
        type=Path,
        default=FINAL_VALIDATION,
    )
    ap.add_argument(
        "--final-manifest",
        type=Path,
        default=FINAL_MANIFEST,
    )
    ap.add_argument(
        "--truth",
        type=Path,
        default=TRUTH,
    )
    ap.add_argument(
        "--historical-evaluator",
        type=Path,
        default=HISTORICAL_EVALUATOR,
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=OUT,
    )
    ap.add_argument(
        "--force",
        action="store_true",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    if args.command == "preflight":
        preflight(args)
    elif args.command == "run":
        run_eval(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "all":
        preflight(args)
        run_eval(args)
        validate(args)


if __name__ == "__main__":
    main()
