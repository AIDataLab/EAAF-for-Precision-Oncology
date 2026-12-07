#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LEGACY_NAME = "grnformer_native_audit.py"
SHIM_VERSION = "grnformer-native-generic-shim-1.1"


def _load_legacy(path: Path):
    spec = importlib.util.spec_from_file_location(
        "grnformer_native_legacy_v1_0",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import legacy GRNFormer runner: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def generic_read_expression(path: Path) -> pd.DataFrame:
    """Read a sample-by-gene matrix without BRCA-specific shape assumptions."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Expression matrix is empty: {path}")

    if "sample_id" in df.columns:
        sample_ids = df["sample_id"].astype(str)
        x = df.drop(columns=["sample_id"])
    else:
        first = df.columns[0]
        first_numeric = pd.to_numeric(df[first], errors="coerce")
        if first_numeric.isna().any():
            sample_ids = df[first].astype(str)
            x = df.drop(columns=[first])
        else:
            sample_ids = pd.Series(
                [str(i) for i in range(len(df))],
                index=df.index,
            )
            x = df

    x = x.apply(pd.to_numeric, errors="raise")
    x.index = sample_ids.to_numpy(dtype=str)
    x.columns = [str(c).strip().upper() for c in x.columns]

    if x.shape[1] < 2:
        raise ValueError(
            f"GRNFormer requires at least two expression genes; got {x.shape[1]}"
        )
    if x.columns.duplicated().any():
        dup = x.columns[x.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate gene names in expression: {dup[:20]}")
    if x.index.duplicated().any():
        dup = x.index[x.index.duplicated()].tolist()
        raise ValueError(f"Duplicate sample IDs in expression: {dup[:20]}")

    arr = x.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Expression matrix contains NaN or non-finite values.")

    return x


def generic_read_labels(path: Path) -> pd.Series:
    """Read subtype labels without the historical BRCA n=638 assertion."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Label table is empty: {path}")

    if "subtype" in df.columns:
        s = pd.to_numeric(df["subtype"], errors="raise").astype(int)
    else:
        s = pd.to_numeric(df.iloc[:, -1], errors="raise").astype(int)

    if len(s) == 0:
        raise ValueError("No subtype labels were loaded.")
    return s.reset_index(drop=True)


def _wrap_summary(legacy_write_summary):
    def write_summary(
        path: Path,
        subtype_summaries: list[dict],
        audited: pd.DataFrame,
        params: dict,
    ) -> None:
        legacy_write_summary(path, subtype_summaries, audited, params)

        p = Path(path)
        text = p.read_text(encoding="utf-8")
        frozen = (
            "Subtype 4 is flagged as a small subtype because n<30; results are retained but "
            "should be interpreted with this sample-size warning."
        )

        threshold = int(params.get("small_subtype_threshold", 30))
        small = [
            int(row["subtype"])
            for row in subtype_summaries
            if int(row.get("n_samples", 0)) < threshold
        ]
        if small:
            replacement = (
                f"Small-subtype warning (n<{threshold}) applies to subtype(s): "
                + ", ".join(map(str, small))
                + "; results are retained with this sample-size warning."
            )
        else:
            replacement = (
                f"No analyzed subtype is below the small-subtype threshold n<{threshold}."
            )

        if frozen in text:
            text = text.replace(frozen, replacement)
        else:
            text += (
                "\n\n## Multi-cancer compatibility note\n\n"
                + replacement
                + "\n"
            )

        text += (
            "\n\n- Generic input shim: `"
            + SHIM_VERSION
            + "`; legacy BRCA shape assertions were not used.\n"
        )
        p.write_text(text, encoding="utf-8")

    return write_summary


def patch_legacy_module(mod: Any) -> None:
    mod.read_expression = generic_read_expression
    mod.read_labels = generic_read_labels

    if hasattr(mod, "write_summary"):
        mod.write_summary = _wrap_summary(mod.write_summary)


def main() -> None:
    legacy = Path(__file__).resolve().with_name(LEGACY_NAME)
    if not legacy.is_file():
        raise FileNotFoundError(
            f"Frozen legacy GRNFormer runner not found beside shim: {legacy}"
        )

    mod = _load_legacy(legacy)
    patch_legacy_module(mod)

    print(
        f"[GRNFORMER GENERIC SHIM] version={SHIM_VERSION} "
        f"legacy={legacy}",
        flush=True,
    )
    print(
        "[GRNFORMER GENERIC SHIM] BRCA-only 102-gene/638-sample input "
        "assertions disabled; scientific Native-Audit logic unchanged.",
        flush=True,
    )

    mod.main()


if __name__ == "__main__":
    main()
