#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
SGT_RUN_ID = "SGT_DREAM4_FULL_seed20260811"
DEFAULT_SGT_RUN = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs" / SGT_RUN_ID
)
EXPECTED_POLICY_SHA = "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"

NEW4 = {
    "dagma": ["*dagma*native*audit*.py", "*run_dagma*.py"],
    "grnformer": ["*grnformer*native*audit*.py", "*run_grnformer*.py"],
    "regdiffusion": ["*regdiffusion*native*audit*.py", "*run_regdiffusion*.py"],
    "giraffe": ["*giraffe*native*audit*.py", "*run_giraffe*.py"],
}

BASE6 = ["pearson", "spearman", "wgcna", "genie3", "grnboost2", "gesubnet"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def discover(root: Path, patterns):
    hits = []
    for pattern in patterns:
        hits.extend((root / "scripts").glob(pattern))
        hits.extend(root.glob(pattern))
    return sorted(set(p.resolve() for p in hits if p.is_file()))


def source_risks(path: Path):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return {}
    checks = {
        "hardcoded_BRCA_token": bool(re.search(r"\bBRCA\b", text)),
        "hardcoded_network_inputs_BRCA": "network_inputs/BRCA" in text or "network_inputs\" / \"BRCA" in text,
        "hardcoded_102": bool(re.search(r"(?<!\d)102(?!\d)", text)),
        "mentions_expression_path": "expression" in text.lower(),
        "mentions_labels_path": "label" in text.lower(),
        "mentions_subtype": "subtype" in text.lower(),
        "supports_root_arg": "--root" in text,
        "writes_audited_edges": "audited_edges.parquet" in text,
    }
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--sgt-run", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    sgt = args.sgt_run.resolve() if args.sgt_run else (
        root / "runs/BRCA_results/validation/synthetic_ground_truth/runs" / SGT_RUN_ID
    )
    out = args.output_dir.resolve() if args.output_dir else (
        root / "runs/BRCA_results/validation/synthetic_ground_truth"
        / "_expanded10_qc/01_preflight_v1_0"
    )
    out.mkdir(parents=True, exist_ok=True)

    errors = []
    warnings = []

    policy_candidates = [
        sgt / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py",
        root / "scripts/54_run_sgt_evidence_policy_v2.py",
    ]
    policy = next((p for p in policy_candidates if p.exists()), None)
    if policy is None:
        errors.append("Frozen Policy-v2 script not found.")
        policy_sha = None
    else:
        policy_sha = sha256(policy)
        if policy_sha != EXPECTED_POLICY_SHA:
            errors.append(
                f"Frozen Policy-v2 SHA mismatch: {policy_sha} != {EXPECTED_POLICY_SHA}"
            )

    truth = sgt / "90_ground_truth_private/truth_pair_universe.parquet"
    if not truth.exists():
        errors.append(f"Missing private truth universe: {truth}")
        truth_rows = None
        truth_cols = []
    else:
        truth_df = pd.read_parquet(truth)
        truth_rows = int(len(truth_df))
        truth_cols = list(map(str, truth_df.columns))

    data_assets = sgt / "00_data/assets"
    if not data_assets.exists():
        errors.append(f"Missing SGT data assets directory: {data_assets}")

    # Inventory useful synthetic inputs without assuming exact filenames.
    asset_inventory = []
    if data_assets.exists():
        for p in sorted(data_assets.rglob("*")):
            if p.is_file() and p.suffix.lower() in {
                ".csv", ".tsv", ".txt", ".npy", ".npz", ".parquet", ".json"
            }:
                asset_inventory.append(
                    {
                        "path": str(p),
                        "suffix": p.suffix.lower(),
                        "bytes": int(p.stat().st_size),
                        "sha256": sha256(p),
                    }
                )

    # Historical Base6 coverage.  We do not require a single rigid directory
    # layout; this is an inventory/QC stage.
    base6_presence = []
    for method in BASE6:
        matches = [
            p for p in sgt.rglob("*")
            if p.is_file()
            and method in p.as_posix().lower()
            and (
                p.name == "audited_edges.parquet"
                or "native" in p.name.lower()
                or "candidate" in p.name.lower()
            )
        ]
        base6_presence.append(
            {
                "method": method,
                "matching_historical_assets": len(matches),
                "examples": "|".join(str(p) for p in matches[:5]),
                "historical_assets_found": bool(matches),
            }
        )

    # New4 runner discovery/adaptation risks.
    new4_rows = []
    for method, patterns in NEW4.items():
        hits = discover(root, patterns)
        if not hits:
            new4_rows.append(
                {
                    "method": method,
                    "runner_found": False,
                    "preferred_runner": "",
                    "sha256": "",
                    "hardcoded_BRCA_token": None,
                    "hardcoded_network_inputs_BRCA": None,
                    "hardcoded_102": None,
                    "mentions_expression_path": None,
                    "mentions_labels_path": None,
                    "mentions_subtype": None,
                    "supports_root_arg": None,
                    "writes_audited_edges": None,
                    "readiness": "BLOCKED_RUNNER_NOT_FOUND",
                }
            )
            continue

        preferred = hits[-1]
        risks = source_risks(preferred)
        requires_adapter = bool(
            risks.get("hardcoded_network_inputs_BRCA")
            or risks.get("hardcoded_BRCA_token")
        )
        readiness = (
            "READY_FOR_SGT_ADAPTER_REVIEW"
            if requires_adapter
            else "LIKELY_PARAMETERIZABLE_FOR_SGT"
        )
        new4_rows.append(
            {
                "method": method,
                "runner_found": True,
                "preferred_runner": str(preferred),
                "sha256": sha256(preferred),
                **risks,
                "readiness": readiness,
            }
        )

    new4_df = pd.DataFrame(new4_rows)
    base6_df = pd.DataFrame(base6_presence)
    assets_df = pd.DataFrame(asset_inventory)

    if (~new4_df["runner_found"].fillna(False)).any():
        errors.append(
            "At least one New4 native-audit runner was not discovered."
        )
    if not base6_df["historical_assets_found"].all():
        warnings.append(
            "Some Base6 historical SGT assets were not found by filename heuristic; "
            "do not rerun them until the exact historical layout is checked."
        )

    # Freeze policy: subtype0 was the development condition historically;
    # conditions/subtypes 1-4 must stay holdout-like under the same Policy-v2.
    protocol = {
        "expanded10_sgt_protocol": "EXPANDED10_SGT_EXTENSION_V1_0",
        "historical_run_id": SGT_RUN_ID,
        "reuse_existing_dream4_assets": True,
        "reuse_existing_private_truth_universe": True,
        "reuse_base6_historical_sgt_outputs_when_compatible": True,
        "new_methods_to_add": list(NEW4),
        "policy_v2_reselection_allowed": False,
        "policy_v2_sha256": EXPECTED_POLICY_SHA,
        "development_condition": 0,
        "holdout_conditions": [1, 2, 3, 4],
        "truth_access_rule": (
            "Truth must not enter candidate generation, Native Audit, registry, "
            "graph-context, biological-evidence construction, or Policy-v2 classification. "
            "Truth is evaluation-only."
        ),
        "planned_pipeline": [
            "New4 synthetic-data candidate/network construction",
            "New4 Native Audit with frozen native criteria",
            "Expanded10 synthetic Native Registry",
            "Expanded10 Graph Context",
            "synthetic external evidence / biological evidence",
            "Frozen Policy-v2 classification",
            "truth-only evaluation",
            "Base6-vs-Base10 same-metric comparison",
        ],
        "headline_truth_metrics_to_preserve": [
            "candidate-conditioned AUPRC",
            "candidate-conditioned AUROC",
            "final primary precision",
            "final primary truth enrichment vs candidate",
            "final primary truth retention",
            "final primary nontruth promotion",
            "final supported precision A/B/C",
            "final supported truth retention A/B/C",
            "precision@30",
            "precision@100",
        ],
    }

    assets_df.to_csv(out / "01_sgt_asset_inventory.csv", index=False)
    base6_df.to_csv(out / "02_base6_historical_asset_inventory.csv", index=False)
    new4_df.to_csv(out / "03_new4_runner_readiness.csv", index=False)
    (out / "04_expanded10_sgt_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    status = "PASS" if not errors else "FAIL"
    manifest = {
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "sgt_run": str(sgt),
        "frozen_policy": str(policy) if policy else None,
        "frozen_policy_sha256": policy_sha,
        "expected_policy_sha256": EXPECTED_POLICY_SHA,
        "truth_universe": str(truth),
        "truth_rows": truth_rows,
        "truth_columns": truth_cols,
        "asset_files": int(len(assets_df)),
        "errors": errors,
        "warnings": warnings,
    }
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Expanded10 Synthetic Ground-Truth Preflight v1.0",
        "",
        f"- Status: **{status}**",
        f"- Historical SGT run: `{sgt}`",
        f"- Frozen Policy-v2 SHA256: `{policy_sha}`",
        f"- Private truth universe rows: `{truth_rows}`",
        f"- Inventoried SGT asset files: `{len(assets_df)}`",
        "",
        "## New4 runner readiness",
        "",
        new4_df.to_markdown(index=False),
        "",
        "## Base6 historical SGT asset inventory",
        "",
        base6_df.to_markdown(index=False),
        "",
        "## Protocol decision",
        "",
        "- Reuse the existing DREAM4 synthetic assets and private truth universe.",
        "- Reuse compatible Base6 SGT outputs; do not rebuild them merely because New4 is added.",
        "- Add DAGMA, GRNFormer, RegDiffusion, and GIRAFFE under the same frozen audit/policy rules.",
        "- Do **not** reselect or tune Frozen Policy-v2.",
        "- Truth remains evaluation-only.",
        "- Subtype/condition 0 remains the historical development condition; 1–4 remain holdout-like.",
        "",
        "## Errors",
        "",
        *(["- " + x for x in errors] if errors else ["- None"]),
        "",
        "## Warnings",
        "",
        *(["- " + x for x in warnings] if warnings else ["- None"]),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 96)
    print(f"[{status}] Expanded10 Synthetic Ground-Truth preflight")
    print(new4_df[["method", "runner_found", "readiness", "preferred_runner"]].to_string(index=False))
    print("[OUTPUT]", out)
    print("=" * 96)

    if errors:
        raise RuntimeError(
            "Synthetic Ground-Truth preflight failed:\n- " + "\n- ".join(errors)
        )


if __name__ == "__main__":
    main()
