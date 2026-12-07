#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Compare two complete GRNBoost2 baseline runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEY_COLUMNS = ["subtype", "regulator", "target", "edge_key"]
IGNORED_DIAGNOSTIC_FIELDS = {"elapsed_seconds"}


def load_network(run_dir: Path) -> pd.DataFrame:
    parquet = run_dir / "full_directed_network.parquet"
    csv = run_dir / "full_directed_network.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv, low_memory=False)
    raise FileNotFoundError(
        f"No full network was found under {run_dir}"
    )


def bool_value(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).lower() == "true"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_1", type=Path, required=True)
    parser.add_argument("--run_2", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()

    run_1 = args.run_1.resolve()
    run_2 = args.run_2.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    first = load_network(run_1)
    second = load_network(run_2)

    missing_keys_1 = sorted(set(KEY_COLUMNS) - set(first.columns))
    missing_keys_2 = sorted(set(KEY_COLUMNS) - set(second.columns))
    if missing_keys_1 or missing_keys_2:
        raise ValueError(
            f"Missing key columns: run1={missing_keys_1}, "
            f"run2={missing_keys_2}"
        )

    first = first.sort_values(
        KEY_COLUMNS,
        kind="mergesort",
    ).reset_index(drop=True)
    second = second.sort_values(
        KEY_COLUMNS,
        kind="mergesort",
    ).reset_index(drop=True)

    same_columns = list(first.columns) == list(second.columns)
    same_shape = first.shape == second.shape

    row_records = []
    exact_all = bool(same_columns and same_shape)

    if same_columns and same_shape:
        for column in first.columns:
            a = first[column]
            b = second[column]

            if pd.api.types.is_bool_dtype(a):
                mismatch = a.ne(b).to_numpy()
                max_abs_error = None
            elif pd.api.types.is_numeric_dtype(a):
                av = a.to_numpy(dtype=float)
                bv = b.to_numpy(dtype=float)
                mismatch = ~np.isclose(
                    av,
                    bv,
                    atol=float(args.atol),
                    rtol=float(args.rtol),
                    equal_nan=True,
                )
                exact_mismatch = ~np.isclose(
                    av,
                    bv,
                    atol=0.0,
                    rtol=0.0,
                    equal_nan=True,
                )
                max_abs_error = (
                    float(np.nanmax(np.abs(av - bv)))
                    if len(av)
                    else 0.0
                )
                if exact_mismatch.any():
                    exact_all = False
            else:
                mismatch = (
                    a.astype(str).to_numpy()
                    != b.astype(str).to_numpy()
                )
                max_abs_error = None
                if mismatch.any():
                    exact_all = False

            mismatch_count = int(mismatch.sum())
            if mismatch_count:
                exact_all = False

            row_records.append({
                "column": column,
                "dtype_run_1": str(a.dtype),
                "dtype_run_2": str(b.dtype),
                "mismatch_count": mismatch_count,
                "max_absolute_error": max_abs_error,
            })

    column_comparison = pd.DataFrame(row_records)
    column_comparison.to_csv(
        out_dir / "full_network_column_comparison.csv",
        index=False,
    )

    diag_differences = []
    diag_1_path = (
        run_1 / "diagnostics" / "network_diagnostics.json"
    )
    diag_2_path = (
        run_2 / "diagnostics" / "network_diagnostics.json"
    )
    if diag_1_path.exists() and diag_2_path.exists():
        diag_1 = json.loads(
            diag_1_path.read_text(encoding="utf-8")
        )
        diag_2 = json.loads(
            diag_2_path.read_text(encoding="utf-8")
        )
        for key in sorted(set(diag_1) | set(diag_2)):
            if key in IGNORED_DIAGNOSTIC_FIELDS:
                continue
            if diag_1.get(key) != diag_2.get(key):
                diag_differences.append({
                    "field": key,
                    "run_1_value": json.dumps(
                        diag_1.get(key),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "run_2_value": json.dumps(
                        diag_2.get(key),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                })

    diag_df = pd.DataFrame(diag_differences)
    diag_df.to_csv(
        out_dir / "diagnostic_differences.csv",
        index=False,
    )

    mismatch_columns = int(
        (column_comparison["mismatch_count"] > 0).sum()
    ) if len(column_comparison) else 0
    mismatch_cells = int(
        column_comparison["mismatch_count"].sum()
    ) if len(column_comparison) else 0

    result = {
        "run_1": str(run_1),
        "run_2": str(run_2),
        "same_columns": bool(same_columns),
        "same_shape": bool(same_shape),
        "run_1_rows": int(len(first)),
        "run_2_rows": int(len(second)),
        "mismatch_columns": mismatch_columns,
        "mismatch_cells": mismatch_cells,
        "diagnostic_differences_excluding_runtime": int(
            len(diag_df)
        ),
        "atol": float(args.atol),
        "rtol": float(args.rtol),
        "exactly_identical": bool(
            exact_all
            and same_columns
            and same_shape
            and len(diag_df) == 0
        ),
        "passed": bool(
            same_columns
            and same_shape
            and mismatch_cells == 0
            and len(diag_df) == 0
        ),
    }
    (out_dir / "comparison_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = [
        "# GRNBoost2 Full-Run Reproducibility Check",
        "",
        f"- Run 1 rows: `{result['run_1_rows']}`",
        f"- Run 2 rows: `{result['run_2_rows']}`",
        f"- Same columns: `{result['same_columns']}`",
        f"- Same shape: `{result['same_shape']}`",
        f"- Mismatching columns: `{mismatch_columns}`",
        f"- Mismatching cells: `{mismatch_cells}`",
        (
            "- Diagnostic differences excluding runtime: "
            f"`{len(diag_df)}`"
        ),
        f"- Exactly identical: `{result['exactly_identical']}`",
        f"- Passed: `{result['passed']}`",
        "",
        "## Column comparison",
        "",
        (
            column_comparison.to_markdown(index=False)
            if len(column_comparison)
            else "No comparable columns."
        ),
        "",
        "## Diagnostic differences",
        "",
        (
            diag_df.to_markdown(index=False)
            if len(diag_df)
            else "No diagnostic differences except runtime."
        ),
        "",
    ]
    (out_dir / "comparison_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("=" * 80)
    print(f"[RESULT] passed={result['passed']}")
    print(
        f"[RESULT] exactly_identical="
        f"{result['exactly_identical']}"
    )
    print(
        f"[RESULT] rows="
        f"{result['run_1_rows']}/{result['run_2_rows']}"
    )
    print(f"[RESULT] mismatch_cells={mismatch_cells}")
    print(
        "[RESULT] diagnostic_differences_excluding_runtime="
        f"{len(diag_df)}"
    )
    print(f"[OUTPUT] {out_dir / 'comparison_report.md'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
