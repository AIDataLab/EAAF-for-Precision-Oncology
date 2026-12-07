#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run the frozen GENIE3 baseline for all BRCA subtypes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expression_csv", type=Path, required=True)
    parser.add_argument("--labels_csv", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument(
        "--subtypes",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--threads_per_worker", type=int, default=1)
    parser.add_argument("--memory_limit", type=str, default="4GB")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    baseline_runner = root / "tree_grn" / "run_genie3_baseline.py"
    if not baseline_runner.exists():
        raise FileNotFoundError(baseline_runner)

    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for subtype in args.subtypes:
        out_dir = output_root / f"subtype_{int(subtype)}" / "final"
        expected = out_dir / "full_directed_network.parquet"

        if expected.exists() and not args.force:
            print(f"[SKIP] subtype {subtype}: {expected}")
        else:
            command = [
                sys.executable,
                str(baseline_runner),
                "--expression_csv",
                str(expression_csv),
                "--labels_csv",
                str(labels_csv),
                "--out_dir",
                str(out_dir),
                "--subtype",
                str(int(subtype)),
                "--seed",
                str(int(args.seed)),
                "--variance_tol",
                "1e-12",
                "--n_workers",
                str(int(args.n_workers)),
                "--threads_per_worker",
                str(int(args.threads_per_worker)),
                "--memory_limit",
                str(args.memory_limit),
                "--processes",
                "--candidate_per_target",
                "3",
                "--display_top_n",
                "30",
            ]
            print("[RUN] " + " ".join(command))
            subprocess.run(command, check=True)

        diagnostics_path = (
            out_dir / "diagnostics" / "network_diagnostics.json"
        )
        if not diagnostics_path.exists():
            raise FileNotFoundError(diagnostics_path)

        diagnostics = json.loads(
            diagnostics_path.read_text(encoding="utf-8")
        )
        summary_rows.append({
            "subtype": int(subtype),
            "status": diagnostics.get("status"),
            "n_samples": diagnostics.get("n_samples"),
            "n_genes": diagnostics.get("n_genes"),
            "returned_nonzero_edges": diagnostics.get(
                "returned_nonzero_edges"
            ),
            "theoretical_directed_nonself_universe": diagnostics.get(
                "theoretical_directed_nonself_universe"
            ),
            "returned_target_count": diagnostics.get(
                "returned_target_count"
            ),
            "returned_regulator_count": diagnostics.get(
                "returned_regulator_count"
            ),
            "candidate_edges": diagnostics.get("candidate_edges"),
            "expected_candidate_edges": diagnostics.get(
                "expected_candidate_edges"
            ),
            "candidate_target_coverage": diagnostics.get(
                "candidate_target_coverage"
            ),
            "self_loops": diagnostics.get("self_loops"),
            "duplicate_directed_edges": diagnostics.get(
                "duplicate_directed_edges"
            ),
            "small_subtype_warning": diagnostics.get(
                "small_subtype_warning"
            ),
            "elapsed_seconds": diagnostics.get("elapsed_seconds"),
            "output_dir": str(out_dir),
        })

    summary = pd.DataFrame(summary_rows).sort_values("subtype")
    summary.to_csv(
        output_root / "genie3_all_subtypes_summary.csv",
        index=False,
    )

    required_checks = {
        "all_completed": bool(
            summary["status"].eq("COMPLETED").all()
        ),
        "all_102_genes": bool(
            summary["n_genes"].eq(102).all()
        ),
        "all_102_targets": bool(
            summary["returned_target_count"].eq(102).all()
        ),
        "all_102_regulators": bool(
            summary["returned_regulator_count"].eq(102).all()
        ),
        "all_10302_edges": bool(
            summary["returned_nonzero_edges"].eq(10302).all()
        ),
        "all_306_candidates": bool(
            summary["candidate_edges"].eq(306).all()
        ),
        "all_102_candidate_targets": bool(
            summary["candidate_target_coverage"].eq(102).all()
        ),
        "all_zero_self_loops": bool(
            summary["self_loops"].eq(0).all()
        ),
        "all_zero_duplicates": bool(
            summary["duplicate_directed_edges"].eq(0).all()
        ),
    }
    gate_passed = bool(all(required_checks.values()))

    result = {
        "dataset": "BRCA",
        "method": "genie3",
        "subtypes": [int(v) for v in summary["subtype"]],
        "checks": required_checks,
        "gate_passed": gate_passed,
    }
    (
        output_root / "genie3_all_subtypes_validation.json"
    ).write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# GENIE3 All-Subtype Baseline Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Validation gate",
        "",
    ]
    for key, value in required_checks.items():
        lines.append(f"- {key}: `{value}`")

    lines.extend([
        "",
        f"- gate_passed: `{gate_passed}`",
        "",
        "## Interpretation",
        "",
        (
            "GENIE3 returns all 102 × 101 directed non-self links "
            "because RandomForest feature importance is positive for "
            "every regulator-target pair in these fitted models. The "
            "full network is therefore a ranked importance universe; "
            "the 306 per-target Top-3 links form the candidate set for "
            "native auditing."
        ),
        "",
        (
            "Subtype 4 should retain SMALL_SUBTYPE_WARNING because it "
            "contains fewer than 30 patients."
        ),
        "",
    ])

    (
        output_root / "genie3_all_subtypes_summary.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("=" * 80)
    print(summary.to_string(index=False))
    print(f"[RESULT] gate_passed={gate_passed}")
    print(
        "[OUTPUT] "
        + str(output_root / "genie3_all_subtypes_summary.md")
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
