#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Strictly compare two complete Tree-GRN runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["subtype", "regulator", "target", "edge_key"]


def load_network(run_dir: Path) -> pd.DataFrame:
    parquet = run_dir / "full_directed_network.parquet"
    csv = run_dir / "full_directed_network.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv, low_memory=False)
    raise FileNotFoundError(f"No complete network in {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_1", type=Path, required=True)
    parser.add_argument("--run_2", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()

    first = load_network(args.run_1.resolve())
    second = load_network(args.run_2.resolve())
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if list(first.columns) != list(second.columns):
        raise ValueError("The two runs have different columns.")

    first = first.sort_values(KEYS, kind="mergesort").reset_index(drop=True)
    second = second.sort_values(KEYS, kind="mergesort").reset_index(drop=True)

    rows = []
    same_shape = first.shape == second.shape
    if not same_shape:
        passed = False
    else:
        passed = True
        for column in first.columns:
            a, b = first[column], second[column]
            if pd.api.types.is_numeric_dtype(a):
                av, bv = a.to_numpy(float), b.to_numpy(float)
                mismatch = ~np.isclose(
                    av, bv,
                    atol=args.atol,
                    rtol=args.rtol,
                    equal_nan=True,
                )
                max_error = float(
                    np.nanmax(np.abs(av - bv))
                ) if len(av) else 0.0
            else:
                mismatch = (
                    a.astype(str).to_numpy()
                    != b.astype(str).to_numpy()
                )
                max_error = None
            count = int(mismatch.sum())
            passed = passed and count == 0
            rows.append({
                "column": column,
                "mismatch_count": count,
                "max_absolute_error": max_error,
            })

    detail = pd.DataFrame(rows)
    detail.to_csv(
        out_dir / "column_comparison.csv",
        index=False,
    )
    mismatch_cells = int(
        detail["mismatch_count"].sum()
    ) if len(detail) else 0

    result = {
        "run_1_rows": int(len(first)),
        "run_2_rows": int(len(second)),
        "same_shape": bool(same_shape),
        "mismatch_cells": mismatch_cells,
        "atol": float(args.atol),
        "rtol": float(args.rtol),
        "passed": bool(passed),
    }
    (out_dir / "comparison_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Tree-GRN Reproducibility Check",
        "",
        f"- Run 1 rows: `{result['run_1_rows']}`",
        f"- Run 2 rows: `{result['run_2_rows']}`",
        f"- Same shape: `{result['same_shape']}`",
        f"- Mismatch cells: `{mismatch_cells}`",
        f"- Passed: `{result['passed']}`",
        "",
        detail.to_markdown(index=False),
        "",
    ]
    (out_dir / "comparison_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("=" * 80)
    print(f"[RESULT] passed={result['passed']}")
    print(
        f"[RESULT] rows={result['run_1_rows']}/"
        f"{result['run_2_rows']}"
    )
    print(f"[RESULT] mismatch_cells={mismatch_cells}")
    print(f"[OUTPUT] {out_dir / 'comparison_report.md'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
