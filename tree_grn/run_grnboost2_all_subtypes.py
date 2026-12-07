#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run the frozen GRNBoost2 baseline for all BRCA subtypes."""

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
    parser.add_argument(
        "--expression_csv",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--subtypes",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument(
        "--threads_per_worker",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--memory_limit",
        type=str,
        default="4GB",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    runner = root / "tree_grn" / "run_grnboost2_baseline.py"
    if not runner.exists():
        raise FileNotFoundError(runner)

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for subtype in args.subtypes:
        out_dir = (
            output_root
            / f"subtype_{int(subtype)}"
            / "final"
        )
        expected = out_dir / "full_directed_network.parquet"

        if expected.exists() and not args.force:
            print(f"[SKIP] subtype {subtype}: {expected}")
        else:
            command = [
                sys.executable,
                str(runner),
                "--expression_csv",
                str(args.expression_csv.resolve()),
                "--labels_csv",
                str(args.labels_csv.resolve()),
                "--out_dir",
                str(out_dir),
                "--subtype",
                str(int(subtype)),
                "--seed",
                str(int(args.seed)),
                "--variance_tol",
                "1e-12",
                "--early_stop_window_length",
                "25",
                "--n_workers",
                str(int(args.n_workers)),
                "--threads_per_worker",
                str(int(args.threads_per_worker)),
                "--memory_limit",
                str(args.memory_limit),
                "--processes",
                "--candidate_per_target",
                "3",
                "--candidate_max_edges",
                "306",
                "--display_top_n",
                "30",
            ]
            print("[RUN] " + " ".join(command))
            subprocess.run(command, check=True)

        diagnostics_path = (
            out_dir
            / "diagnostics"
            / "network_diagnostics.json"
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
            "returned_target_count": diagnostics.get(
                "returned_target_count"
            ),
            "returned_regulator_count": diagnostics.get(
                "returned_regulator_count"
            ),
            "candidate_edges": diagnostics.get(
                "candidate_edges"
            ),
            "candidate_target_coverage": diagnostics.get(
                "candidate_target_coverage"
            ),
            "self_loops": diagnostics.get("self_loops"),
            "duplicate_directed_edges": diagnostics.get(
                "duplicate_directed_edges"
            ),
            "elapsed_seconds": diagnostics.get(
                "elapsed_seconds"
            ),
            "output_dir": str(out_dir),
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        "subtype"
    )
    summary.to_csv(
        output_root / "grnboost2_all_subtypes_summary.csv",
        index=False,
    )

    lines = [
        "# GRNBoost2 All-Subtype Baseline Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Gate",
        "",
        (
            "All rows should have status COMPLETED, 102 targets, "
            "102 regulators, zero self-loops, zero duplicate links, "
            "and 306 candidate edges."
        ),
        "",
    ]
    (output_root / "grnboost2_all_subtypes_summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("=" * 80)
    print(summary.to_string(index=False))
    print(
        f"[OUTPUT] "
        f"{output_root / 'grnboost2_all_subtypes_summary.md'}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
