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

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP355_DIR0 = ROOT0 / "runs/fourcancer_mechanism/355_reactome_hallmark_corroboration_v1_1"
STEP372_DIR0 = ROOT0 / "runs/fourcancer_mechanism/372_external_internal_subtype_transfer_v1_1"
OUT0 = ROOT0 / "runs/fourcancer_mechanism/372B_external_replication_eligibility_gate_v1_0"

SMALL_SUBTYPE_THRESHOLD = 30
DATASETS = ["GBM", "LGG", "OV"]

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def write_json(obj: Any, path: Path):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

def normalized_entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    if counts.sum() <= 0:
        return np.nan
    p = counts[counts > 0] / counts.sum()
    if len(counts) <= 1:
        return 0.0
    h = -(p * np.log(p)).sum()
    return float(h / np.log(len(counts)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step355-dir", type=Path, default=STEP355_DIR0)
    ap.add_argument("--step372-dir", type=Path, default=STEP372_DIR0)
    ap.add_argument("--output-dir", type=Path, default=OUT0)
    args = ap.parse_args()

    s355 = args.step355_dir.expanduser().resolve()
    s372 = args.step372_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    profile_path = s355 / "04_fourcancer_reactome_hallmark_profile.csv"
    pred_path = s372 / "04_external_subtype_predictions.csv"
    dist_path = s372 / "05_external_subtype_distribution.csv"
    cv_path = s372 / "02_internal_cv_exact_feature_summary.csv"
    manifest_path = s372 / "run_manifest.json"

    for p in [profile_path, pred_path, dist_path, cv_path, manifest_path]:
        if not p.is_file():
            raise FileNotFoundError(p)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in {
        "PASS_READY_FOR_FROZEN_MODULE_EXTERNAL_REPLICATION",
        "PASS_WITH_TRANSFER_SIGNAL_LIMITATION",
    }:
        raise RuntimeError(f"Unexpected Step372 status: {manifest.get('status')}")

    profile = pd.read_csv(profile_path)
    candidates = profile[profile["dataset"].astype(str).isin(DATASETS)].copy()
    pred = pd.read_csv(pred_path)
    dist = pd.read_csv(dist_path)
    cv = pd.read_csv(cv_path)

    if len(candidates) != 12:
        raise RuntimeError(f"Expected 12 new-cancer candidates, observed={len(candidates)}")

    # Ensure transferred subtype can be safely read despite CSV float representation.
    pred = pred[pred["transfer_available"].astype(bool)].copy()
    pred["transferred_internal_subtype"] = pd.to_numeric(
        pred["transferred_internal_subtype"], errors="raise"
    ).astype(int)

    dataset_rows = []
    candidate_rows = []

    for ds in DATASETS:
        p = pred[pred["dataset"].astype(str).eq(ds)].copy()
        d = dist[dist["dataset"].astype(str).eq(ds)].copy()
        c = candidates[candidates["dataset"].astype(str).eq(ds)].copy()
        cvrow = cv[cv["dataset"].astype(str).eq(ds)]
        if len(cvrow) != 1:
            raise RuntimeError(f"{ds}: missing/duplicate Step372 CV row")

        counts = (
            p["transferred_internal_subtype"]
            .value_counts()
            .sort_index()
        )

        discovery_subtypes = sorted(
            d["internal_subtype"].astype(int).unique().tolist()
        )
        arr = np.array([counts.get(s, 0) for s in discovery_subtypes], dtype=int)
        available_n = int(arr.sum())
        occupied = int((arr > 0).sum())
        max_fraction = float(arr.max() / available_n) if available_n else np.nan
        ent = normalized_entropy(arr)

        eligible_candidate_count = 0

        for _, r in c.iterrows():
            subtype = int(r["subtype"])
            target_n = int(counts.get(subtype, 0))
            rest_n = int(available_n - target_n)

            target_ok = target_n >= SMALL_SUBTYPE_THRESHOLD
            rest_ok = rest_n >= SMALL_SUBTYPE_THRESHOLD
            eligible = bool(target_ok and rest_ok)
            eligible_candidate_count += int(eligible)

            if eligible:
                reason = "PASS_TARGET_AND_REST_N_GE_30"
                status = "ELIGIBLE_FOR_EXTERNAL_MODULE_REPLICATION"
            elif not target_ok and not rest_ok:
                reason = "TARGET_AND_REST_BELOW_FROZEN_SMALL_SUBTYPE_THRESHOLD"
                status = "BLOCKED_INSUFFICIENT_TRANSFERRED_SAMPLE_SUPPORT"
            elif not target_ok:
                reason = "TARGET_BELOW_FROZEN_SMALL_SUBTYPE_THRESHOLD"
                status = "BLOCKED_INSUFFICIENT_TRANSFERRED_TARGET_SUPPORT"
            else:
                reason = "REST_BELOW_FROZEN_SMALL_SUBTYPE_THRESHOLD"
                status = "BLOCKED_INSUFFICIENT_TRANSFERRED_REST_SUPPORT"

            candidate_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "module_instance_id": str(r["module_instance_id"]),
                "frozen_mechanism_class": str(r["frozen_mechanism_class"]),
                "effect_direction": str(r["effect_direction"]),
                "external_transfer_available_n": available_n,
                "external_target_n": target_n,
                "external_rest_n": rest_n,
                "frozen_small_subtype_threshold": SMALL_SUBTYPE_THRESHOLD,
                "target_n_pass": target_ok,
                "rest_n_pass": rest_ok,
                "external_replication_eligible": eligible,
                "external_replication_status": status,
                "eligibility_reason": reason,
                "frozen_mechanism_class_modified": False,
            })

        dataset_status = (
            "READY_FOR_CANDIDATE_REPLICATION"
            if eligible_candidate_count == len(c)
            else (
                "PARTIAL_CANDIDATE_REPLICATION_ONLY"
                if eligible_candidate_count > 0
                else "TRANSFER_DISTRIBUTION_BLOCKS_ALL_FROZEN_CANDIDATES"
            )
        )

        dataset_rows.append({
            "dataset": ds,
            "external_transfer_available_n": available_n,
            "discovery_subtype_count": len(discovery_subtypes),
            "occupied_external_transferred_subtypes": occupied,
            "max_external_subtype_fraction": max_fraction,
            "normalized_external_subtype_entropy": ent,
            "internal_cv_macro_f1_mean": float(cvrow.iloc[0]["repeated_cv_macro_f1_mean"]),
            "internal_cv_permutation_p": float(cvrow.iloc[0]["permutation_empirical_p"]),
            "frozen_candidate_count": len(c),
            "eligible_candidate_count": eligible_candidate_count,
            "blocked_candidate_count": int(len(c) - eligible_candidate_count),
            "dataset_external_replication_status": dataset_status,
            "note": (
                "Distribution diagnostics are descriptive. Formal candidate eligibility "
                "uses only the frozen n>=30 target/rest rule."
            ),
        })

    preflight = pd.DataFrame([{
        "step355_profile": str(profile_path),
        "step355_profile_sha256": sha256(profile_path),
        "step372_predictions": str(pred_path),
        "step372_predictions_sha256": sha256(pred_path),
        "step372_manifest": str(manifest_path),
        "step372_manifest_sha256": sha256(manifest_path),
        "frozen_small_subtype_threshold": SMALL_SUBTYPE_THRESHOLD,
        "new_posthoc_model_quality_threshold_added": False,
        "status": "PASS",
    }])

    dsdiag = pd.DataFrame(dataset_rows)
    elig = pd.DataFrame(candidate_rows)

    preflight.to_csv(outdir / "00_preflight.csv", index=False)
    dsdiag.to_csv(outdir / "01_dataset_transfer_diagnostics.csv", index=False)
    elig.to_csv(outdir / "02_candidate_external_replication_eligibility.csv", index=False)

    eligible_total = int(elig["external_replication_eligible"].sum())
    blocked_total = len(elig) - eligible_total

    md = [
        "# Step372B External Replication Eligibility Gate v1.0",
        "",
        "- Status: **PASS**",
        f"- Frozen candidates evaluated: **{len(elig)}**",
        f"- Eligible for external module replication: **{eligible_total}**",
        f"- Blocked by transferred target/rest sample support: **{blocked_total}**",
        f"- Frozen small-subtype threshold: **n={SMALL_SUBTYPE_THRESHOLD}**",
        "- New post-hoc classifier-performance threshold introduced: **False**",
        "- Frozen mechanism classes modified: **False**",
        "",
        "## Dataset transfer diagnostics",
        "",
        dsdiag.to_markdown(index=False),
        "",
        "## Candidate replication eligibility",
        "",
        elig[
            [
                "dataset",
                "subtype",
                "module_instance_id",
                "external_target_n",
                "external_rest_n",
                "external_replication_status",
            ]
        ].to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        (
            "Significant internal CV does not rescue an external transfer that places "
            "almost all external samples into one subtype. External module replication "
            "is run only where the frozen target-vs-rest sample-support rule is met. "
            "Blocked candidates are reported as structurally unavailable, not as failed "
            "biological replication."
        ),
        "",
        "## Next step",
        "",
        "Run Step373 only for candidates marked ELIGIBLE_FOR_EXTERNAL_MODULE_REPLICATION.",
        "",
    ]
    (outdir / "summary.md").write_text("\n".join(md), encoding="utf-8")

    write_json({
        "protocol": "EXTERNAL_REPLICATION_ELIGIBILITY_GATE_V1_0",
        "created_at_utc": utc_now(),
        "status": "PASS",
        "frozen_small_subtype_threshold": SMALL_SUBTYPE_THRESHOLD,
        "candidate_counts": {
            "total": len(elig),
            "eligible": eligible_total,
            "blocked": blocked_total,
        },
        "dataset_status": {
            r["dataset"]: r["dataset_external_replication_status"]
            for r in dataset_rows
        },
        "scientific_firewall": {
            "new_posthoc_model_quality_threshold_added": False,
            "mechanism_class_modified": False,
            "blocked_candidate_interpreted_as_replication_failure": False,
            "named_subtype_mapping_invented": False,
        },
        "next_step": "STEP373_ELIGIBLE_FROZEN_MODULE_EXTERNAL_REPLICATION",
    }, outdir / "run_manifest.json")

    print("[STEP372B] PASS")
    print(dsdiag.to_string(index=False))
    print()
    print(elig[
        ["dataset","subtype","module_instance_id","external_target_n","external_rest_n","external_replication_status"]
    ].to_string(index=False))
    print("[OUTPUT]", outdir)

if __name__ == "__main__":
    main()
