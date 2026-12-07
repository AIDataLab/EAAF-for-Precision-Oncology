#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP371_DIR0 = ROOT0 / "runs/fourcancer_mechanism/371_external_cohort_acquisition_harmonization_v1_0"
OUT0 = ROOT0 / "runs/fourcancer_mechanism/371B_corrected_external_sample_eligibility_v1_0"

EXPECTED_COUNTS = {
    "GBM": {"eligible": 228, "total": 550},
    "LGG": {"eligible": 109, "total": 284},
    "OV": {"eligible": 285, "total": 285},
}

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def write_json(obj: Any, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

def characteristic_values(row: pd.Series, cols: list[str]) -> list[str]:
    out = []
    for c in cols:
        v = row.get(c)
        if pd.notna(v):
            out.append(str(v).strip())
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step371-dir", type=Path, default=STEP371_DIR0)
    ap.add_argument("--output-dir", type=Path, default=OUT0)
    args = ap.parse_args()

    step371 = args.step371_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    metadata_path = step371 / "05_sample_metadata_all.csv"
    manifest_path = step371 / "run_manifest.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in {
        "PASS_HARMONIZED_SAMPLE_REVIEW_REQUIRED",
        "PASS_READY_FOR_SUBTYPE_TRANSFER",
    }:
        raise RuntimeError(f"Unexpected Step371 status: {manifest.get('status')}")

    meta = pd.read_csv(metadata_path)
    required = {"dataset", "geo_accession"}
    if not required.issubset(meta.columns):
        raise RuntimeError(f"Metadata missing required columns: {required - set(meta.columns)}")

    char_cols = [c for c in meta.columns if c.startswith("Sample_characteristics")]
    if not char_cols:
        raise RuntimeError("No Sample_characteristics columns found")

    rows = []

    for _, r in meta.iterrows():
        ds = str(r["dataset"])
        vals = characteristic_values(r, char_cols)
        lower = [x.lower() for x in vals]

        if ds == "GBM":
            disease = next((x for x in vals if x.lower().startswith("disease:")), "")
            eligible = disease.lower() == "disease: glioblastoma multiforme"
            status = "ELIGIBLE_EXPLICIT_GBM" if eligible else "EXCLUDE_NON_GBM_OR_UNRESOLVED"
            reason = disease or "no explicit GBM disease field"

        elif ds == "LGG":
            hist = next((x for x in vals if x.lower().startswith("histology:")), "")
            h = hist.lower()
            eligible = (("grade ii" in h) or ("grade iii" in h)) and ("gbm" not in h)
            status = "ELIGIBLE_EXPLICIT_GRADE_II_III" if eligible else "EXCLUDE_NOT_GRADE_II_III"
            reason = hist or "no explicit grade II/III histology"

        elif ds == "OV":
            eligible = True
            status = "ELIGIBLE_BY_SERIES_DESIGN"
            reason = "GSE9891 ovarian tumor series design"

        else:
            raise RuntimeError(f"Unexpected dataset: {ds}")

        rows.append({
            "dataset": ds,
            "geo_accession": str(r["geo_accession"]),
            "corrected_eligibility": bool(eligible),
            "corrected_eligibility_status": status,
            "corrected_eligibility_reason": reason,
        })

    out = pd.DataFrame(rows)

    summary_rows = []
    for ds in ["GBM", "LGG", "OV"]:
        q = out[out["dataset"].eq(ds)]
        eligible_n = int(q["corrected_eligibility"].sum())
        total_n = len(q)
        expected = EXPECTED_COUNTS[ds]
        passed = eligible_n == expected["eligible"] and total_n == expected["total"]
        summary_rows.append({
            "dataset": ds,
            "total_samples": total_n,
            "eligible_samples": eligible_n,
            "excluded_samples": total_n - eligible_n,
            "expected_total_samples": expected["total"],
            "expected_eligible_samples": expected["eligible"],
            "count_regression_pass": passed,
        })
        if not passed:
            raise RuntimeError(
                f"{ds}: eligibility regression failed. "
                f"Observed total/eligible={total_n}/{eligible_n}; "
                f"expected={expected['total']}/{expected['eligible']}"
            )

    summary = pd.DataFrame(summary_rows)

    input_qc = pd.DataFrame([{
        "step371_dir": str(step371),
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "step371_manifest_path": str(manifest_path),
        "step371_manifest_sha256": sha256(manifest_path),
        "known_step371_v1_0_gbm_filter_bug_corrected": True,
        "status": "PASS",
    }])

    input_qc.to_csv(outdir / "00_input_qc.csv", index=False)
    out.to_csv(outdir / "01_corrected_sample_eligibility.csv", index=False)
    summary.to_csv(outdir / "02_dataset_eligibility_summary.csv", index=False)

    md = [
        "# Step371B Corrected External Sample Eligibility v1.0",
        "",
        "- Status: **PASS**",
        "- Step371 downloads/harmonization recomputed: **False**",
        "- GBM Step371 v1.0 eligibility bug corrected: **True**",
        "- Frozen mechanism candidates modified: **False**",
        "",
        "## Frozen eligible sample counts",
        "",
        summary.to_markdown(index=False),
        "",
        "## Rules",
        "",
        "- GBM: explicit `disease: glioblastoma multiforme` only.",
        "- LGG: explicit grade II/III histology only; grade I, grade IV GBM and controls excluded.",
        "- OV: all GSE9891 ovarian-tumor series samples retained.",
        "",
        "## Next step",
        "",
        "Use this frozen eligibility file for Step372 candidate-gene-excluded external subtype transfer.",
        "",
    ]
    (outdir / "summary.md").write_text("\n".join(md), encoding="utf-8")

    write_json({
        "protocol": "CORRECT_EXTERNAL_SAMPLE_ELIGIBILITY_V1_0",
        "created_at_utc": utc_now(),
        "status": "PASS",
        "known_bug": (
            "Step371 v1.0 flattened the inserted dataset column into GBM sample metadata, "
            "making token `gbm` true for every REMBRANDT row."
        ),
        "eligible_counts": {
            r["dataset"]: int(r["eligible_samples"])
            for r in summary_rows
        },
        "scientific_firewall": {
            "gene_harmonization_modified": False,
            "candidate_modules_modified": False,
            "named_subtype_mapping_performed": False,
            "external_subtype_transfer_executed": False,
        },
        "next_step": "STEP372_EXTERNAL_INTERNAL_SUBTYPE_TRANSFER",
    }, outdir / "run_manifest.json")

    print("[STEP371B] PASS")
    print(summary.to_string(index=False))
    print("[OUTPUT]", outdir)

if __name__ == "__main__":
    main()
