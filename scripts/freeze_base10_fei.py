#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root

import pandas as pd

ROOT = project_root()
DEFAULT_SOURCE = (
    ROOT / "runs/BRCA_results/validation/false_edge_injection"
    / "_framework_validity_qc"
    / "18_base10_fei_frozen_policy_v2_reassessment_v1_1"
)
DEFAULT_TARGET = (
    ROOT / "runs/BRCA_results/validation/false_edge_injection"
    / "_framework_validity_qc"
    / "19_BASE10_FEI_FROZEN_POLICY_V2_V1_0"
)
EXPECTED_POLICY_SHA = "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"

REQUIRED_FILES = [
    "09_ratio_mean_sd_headline_metrics.csv",
    "10_paper_table_policy_v2_base6_compatible.csv",
    "11_run_qc.csv",
    "15_metric_contract.json",
    "run_manifest.json",
    "summary.md",
]

OPTIONAL_FILES = [
    "03_ratio_pooled_promotion.csv",
    "04_method_normalized_promotion.csv",
    "05_injection_type_promotion.csv",
    "07_clean_retention_per_run.csv",
    "08_seed_level_headline_metrics.csv",
    "12_supported_tier_transitions.csv",
    "13_supported_semantic_group_transitions.csv",
    "14_v1_to_v2_injected_tier_transition.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    src = args.source_dir.resolve()
    dst = args.target_dir.resolve()

    errors = []
    for name in REQUIRED_FILES:
        if not (src / name).exists():
            errors.append(f"missing required file: {src / name}")

    if errors:
        raise RuntimeError("\n".join(errors))

    manifest = load_json(src / "run_manifest.json")
    if manifest.get("status") != "PASS":
        errors.append(f"source manifest status={manifest.get('status')!r}, expected PASS")
    if int(manifest.get("runs_evaluated", -1)) != 75:
        errors.append(f"runs_evaluated={manifest.get('runs_evaluated')}, expected 75")
    if str(manifest.get("policy_v2_sha256")) != EXPECTED_POLICY_SHA:
        errors.append(
            "Policy-v2 SHA mismatch: "
            f"{manifest.get('policy_v2_sha256')} != {EXPECTED_POLICY_SHA}"
        )
    if manifest.get("network_methods_rerun") not in (False, 0):
        errors.append("network_methods_rerun must be False")
    if manifest.get("native_audit_rerun") not in (False, 0):
        errors.append("native_audit_rerun must be False")
    if manifest.get("graph_context_rerun") not in (False, 0):
        errors.append("graph_context_rerun must be False")
    if manifest.get("biological_validation_rerun") not in (False, 0):
        errors.append("biological_validation_rerun must be False")
    if manifest.get("injection_labels_used_only_after_policy_v2_classification") not in (True, 1):
        errors.append("injection labels were not confirmed post-classification-only")

    qc = pd.read_csv(src / "11_run_qc.csv")
    if len(qc) != 75:
        errors.append(f"QC rows={len(qc)}, expected 75")
    if "status" not in qc.columns or not qc["status"].astype(str).eq("PASSED").all():
        errors.append("not all QC rows are PASSED")
    if "expanded4_method_tables_found" not in qc.columns:
        errors.append("QC missing expanded4_method_tables_found")
    elif not pd.to_numeric(qc["expanded4_method_tables_found"], errors="coerce").eq(4).all():
        errors.append("some QC rows did not recover all 4 Expanded4 labeled tables")
    if "expanded4_touched_skeletons_sum_before_union" not in qc.columns:
        errors.append("QC missing expanded4_touched_skeletons_sum_before_union")
    elif not (pd.to_numeric(qc["expanded4_touched_skeletons_sum_before_union"], errors="coerce") > 0).all():
        errors.append("some QC rows recovered zero Expanded4 touched skeletons")
    if "touched_baseline_skeletons" in qc.columns:
        if not (pd.to_numeric(qc["touched_baseline_skeletons"], errors="coerce") > 0).all():
            errors.append("some QC rows have zero total touched baseline skeletons")

    paper = pd.read_csv(src / "10_paper_table_policy_v2_base6_compatible.csv")
    if len(paper) != 3:
        errors.append(f"paper table rows={len(paper)}, expected 3")
    expected_ratios = {"5%", "10%", "20%"}
    ratio_col = "Contamination Ratio"
    if ratio_col not in paper.columns or set(paper[ratio_col].astype(str)) != expected_ratios:
        errors.append("paper table contamination ratios are not exactly 5%,10%,20%")

    if errors:
        raise RuntimeError(
            "FEI freeze validation FAILED:\n- " + "\n- ".join(errors)
        )

    if dst.exists():
        if not args.force:
            raise FileExistsError(
                f"freeze target already exists: {dst}\n"
                "Use --force only after manually confirming replacement is intended."
            )
        shutil.rmtree(dst)

    dst.mkdir(parents=True, exist_ok=False)

    copied = []
    hashes = {}
    for name in REQUIRED_FILES + OPTIONAL_FILES:
        p = src / name
        if not p.exists():
            continue
        q = dst / name
        shutil.copy2(p, q)
        copied.append(name)
        hashes[name] = sha256(q)

    freeze_manifest = {
        "status": "FROZEN",
        "freeze_protocol": "BASE10_FEI_FROZEN_POLICY_V2_V1_0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(src),
        "source_run_manifest_sha256": sha256(src / "run_manifest.json"),
        "policy_v2_sha256": EXPECTED_POLICY_SHA,
        "runs_evaluated": 75,
        "ratios_percent": [5, 10, 20],
        "seeds": [20260729, 20260730, 20260731, 20260801, 20260802],
        "subtypes": [0, 1, 2, 3, 4],
        "headline_metrics": [
            "Primary-mechanism promotion",
            "Baseline supported-evidence preservation",
            "Semantic-group stability",
            "Exact-tier stability",
        ],
        "clean_retention_rule": (
            "Frozen Policy-v2; exclude directly replaced baseline skeletons, "
            "including recovered Base6 + Expanded4 replacements."
        ),
        "interpretation_boundary": (
            "Injected relations are controlled candidate contaminants, "
            "not certified biological non-interactions."
        ),
        "copied_files": copied,
        "sha256": hashes,
    }
    (dst / "FREEZE_MANIFEST.json").write_text(
        json.dumps(freeze_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (dst / "FROZEN.txt").write_text(
        "BASE10 FEI FROZEN\n"
        f"Policy-v2 SHA256: {EXPECTED_POLICY_SHA}\n"
        "Do not modify this directory in place. Create a new version for any change.\n",
        encoding="utf-8",
    )

    print("[PASS] Base10 FEI freeze validation passed.")
    print("[FROZEN]", dst)
    print("[QC] rows=75; all PASSED; Expanded4 replacement provenance recovered.")
    print("[POLICY]", EXPECTED_POLICY_SHA)


if __name__ == "__main__":
    main()
