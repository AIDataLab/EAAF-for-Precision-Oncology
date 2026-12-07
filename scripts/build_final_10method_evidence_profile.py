#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROTOCOL_ID = "BRCA_FINAL_10METHOD_EVIDENCE_PROFILE_V1_8"

METHODS = [
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
    "dagma",
    "grnformer",
    "regdiffusion",
    "giraffe",
]

CONDITIONAL_METHODS = {"grnformer", "giraffe"}

# DAGMA Step77 predates the standardized benchmark artifact contract.
# These values are frozen project-record outputs from the completed Step77 run;
# they are NOT recomputed here.
FROZEN_DAGMA_STEP77 = {
    "known_any_specific_mean": 0.3267,
    "known_any_specific_sd": 0.0365,
    "reference_unmatched_mean": 0.6733,
    "reference_unmatched_sd": 0.0365,
    "native_high_mean": 0.0267,
    "native_high_sd": 0.0596,
    "primary_n1_mean": 0.0067,
    "primary_n1_sd": 0.0149,
    "degree_null_mean": 0.1818,
    "degree_enrichment_ratio": 1.7964,
    "degree_empirical_p": 0.000999,
    "primary_n1_occurrences": 1,
    "benchmark_dir":
        "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
        "BRCA_results_expanded_v1/03_dagma_evidence_aware_benchmark_v1_0",
    "native_dir":
        "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
        "BRCA_results_expanded_v1/02_dagma_formal_native_v1_0",
    "provenance":
        "FROZEN_STEP77_PROJECT_RECORD_LEGACY_ARTIFACT_COMPATIBILITY",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def discover_single(root: Path, pattern: str) -> Path:
    hits = sorted(root.glob(pattern))
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected exactly one match for {pattern!r}, got {len(hits)}: {hits}"
        )
    return hits[0]



def _pct_or_fraction(value: str) -> float:
    s = str(value).strip()
    if s.endswith("%"):
        return float(s[:-1].strip()) / 100.0
    return float(s)


def _extract_mean_sd(text: str, patterns: list[str], label: str) -> tuple[float, float]:
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.I | re.M)
        if m:
            return _pct_or_fraction(m.group(1)), _pct_or_fraction(m.group(2))
    raise ValueError(f"Cannot parse {label} from benchmark summary")


def _extract_scalar(text: str, patterns: list[str], label: str) -> float:
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.I | re.M)
        if m:
            return _pct_or_fraction(m.group(1))
    raise ValueError(f"Cannot parse {label} from benchmark summary")


def discover_method_benchmark_summary(runs_root: Path, method: str) -> Path:
    """
    Locate a frozen method-specific Evidence-Aware benchmark summary by content,
    not by the later expanded-track CSV naming convention.
    """
    method_l = method.lower()
    preferred_roots = [
        runs_root / "BRCA_results_expanded_v1",
        runs_root,
    ]

    candidates = []
    seen = set()
    for root in preferred_roots:
        if not root.exists():
            continue
        for p in root.glob("**/summary.md"):
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            path_l = rp.lower()
            if method_l not in path_l:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except Exception:
                continue
            low = text.lower()
            if (
                method_l in low
                and "evidence-aware benchmark" in low
                and (
                    "known knowledge recovery" in low
                    or "known support" in low
                )
            ):
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"{method}: cannot locate frozen Evidence-Aware benchmark summary.md"
        )

    # Prefer the canonical numbered method benchmark directory.
    canonical = [
        p for p in candidates
        if "evidence_aware_benchmark" in str(p.parent).lower()
    ]
    if len(canonical) == 1:
        return canonical[0]
    if len(candidates) == 1:
        return candidates[0]

    # Multiple summaries are acceptable only if their SHA is identical.
    by_sha = {}
    for p in candidates:
        by_sha.setdefault(sha256_file(p), []).append(p)
    if len(by_sha) == 1:
        return candidates[0]

    raise RuntimeError(
        f"{method}: ambiguous benchmark summaries: {candidates}"
    )


def parse_method_benchmark_summary(summary_path: Path, method: str) -> tuple[dict, dict, dict]:
    """
    Parse legacy method-specific Evidence-Aware summary Markdown.

    Supports both the compact DAGMA Step77 style:
      Known support = 0.3267 ± 0.0365
      unmatched = ...
      Native-HIGH = ...
      Primary N1 = ...
      Degree-matched: observed/null/enrichment/p

    and the later expanded style:
      Any-specific evidence-supported fraction@30: 32.67% ± ...
      Reference-unmatched fraction@30: ...
      ...
    """
    text = summary_path.read_text(encoding="utf-8")

    known_mean, known_sd = _extract_mean_sd(
        text,
        [
            r"Any-specific evidence-supported fraction@30:\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
            r"Known support\s*=\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
        ],
        f"{method} Known support",
    )
    unmatched_mean, unmatched_sd = _extract_mean_sd(
        text,
        [
            r"Reference-unmatched fraction@30:\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
            r"\bunmatched\s*=\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
        ],
        f"{method} Reference-unmatched",
    )
    high_mean, high_sd = _extract_mean_sd(
        text,
        [
            r"Native-HIGH @30:\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
            r"Native-HIGH\s*=\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
        ],
        f"{method} Native-HIGH",
    )
    n1_mean, n1_sd = _extract_mean_sd(
        text,
        [
            r"Primary N1 @30:\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
            r"Primary N1\s*=\s*([0-9.]+%?)\s*±\s*([0-9.]+%?)",
        ],
        f"{method} Primary N1",
    )

    observed = _extract_scalar(
        text,
        [
            r"Any-specific observed:\s*([0-9.]+%?)",
            r"\bobserved\s*=\s*([0-9.]+%?)",
        ],
        f"{method} degree observed",
    )
    null_mean = _extract_scalar(
        text,
        [
            r"Any-specific null mean:\s*([0-9.]+%?)",
            r"\bnull(?:\s+mean)?\s*(?:≈|=|:)\s*([0-9.]+%?)",
        ],
        f"{method} degree null mean",
    )
    enrichment = _extract_scalar(
        text,
        [
            r"Any-specific enrichment ratio:\s*([0-9.]+)",
            r"\benrichment(?:\s+ratio)?\s*(?:≈|=|:)\s*([0-9.]+)",
        ],
        f"{method} degree enrichment",
    )
    empirical_p = _extract_scalar(
        text,
        [
            r"Any-specific empirical one-sided p:\s*([0-9.]+)",
            r"model-level empirical p\s*(?:≈|=|:)\s*([0-9.]+)",
            r"empirical p\s*(?:≈|=|:)\s*([0-9.]+)",
        ],
        f"{method} degree empirical p",
    )

    known = {
        "known_any_specific_mean": known_mean,
        "known_any_specific_sd": known_sd,
        "reference_unmatched_mean": unmatched_mean,
        "reference_unmatched_sd": unmatched_sd,
    }
    robust = {
        "native_high_mean": high_mean,
        "native_high_sd": high_sd,
        "primary_n1_mean": n1_mean,
        "primary_n1_sd": n1_sd,
        "K1": np.nan,
        "K2": np.nan,
        "N1": np.nan,
        "N2": np.nan,
    }
    degree = {
        "degree_null_mean": null_mean,
        "degree_enrichment_ratio": enrichment,
        "degree_empirical_p": empirical_p,
        "degree_observed_fraction": observed,
    }
    return known, robust, degree


def find_benchmark_model_csv(runs_root: Path, method: str, filename: str) -> Path:
    # Prefer expanded-results runs for later methods.
    hits = sorted(
        p for p in runs_root.glob(f"**/{filename}")
        if method in str(p).lower()
    )
    if not hits:
        raise FileNotFoundError(f"{method}: cannot find {filename}")
    # If multiple exact method artifacts exist, use the newest lexical path only
    # when their content is identical; otherwise abort.
    hashes = {}
    for p in hits:
        hashes.setdefault(sha256_file(p), []).append(p)
    if len(hashes) == 1:
        return hits[0]
    raise RuntimeError(
        f"{method}: conflicting {filename} artifacts found: {hits}"
    )



def find_unique_by_name(root: Path, filename: str) -> Path:
    hits = sorted(root.glob(f"**/{filename}"))
    if len(hits) == 0:
        raise FileNotFoundError(f"Cannot locate {filename} under {root}")
    if len(hits) == 1:
        return hits[0]
    # Prefer the frozen pilot tree if duplicates exist.
    pilot = [p for p in hits if "BRCA_evidence_aware_pilot_v0_2" in str(p)]
    if len(pilot) == 1:
        return pilot[0]
    raise RuntimeError(f"Ambiguous {filename}: {hits}")


def parse_markdown_table(md_path: Path, heading_contains: str) -> pd.DataFrame:
    """
    Parse the first Markdown table following a heading containing heading_contains.
    This is a compatibility fallback for the historical Base6 pilot, whose
    frozen outputs were written primarily as summary Markdown rather than with
    the later expanded-track model_level CSV naming convention.
    """
    lines = md_path.read_text(encoding="utf-8").splitlines()
    start = None
    target = heading_contains.lower()
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#") and target in line.lower():
            start = i + 1
            break
    if start is None:
        raise ValueError(
            f"{md_path}: heading containing {heading_contains!r} not found"
        )

    table_lines = []
    in_table = False
    for line in lines[start:]:
        s = line.strip()
        if s.startswith("#") and in_table:
            break
        if s.startswith("|"):
            table_lines.append(s)
            in_table = True
        elif in_table and s:
            break

    if len(table_lines) < 3:
        raise ValueError(
            f"{md_path}: no Markdown table after {heading_contains!r}"
        )

    headers = [x.strip() for x in table_lines[0].strip("|").split("|")]
    rows = []
    for line in table_lines[2:]:  # skip separator
        vals = [x.strip() for x in line.strip("|").split("|")]
        if len(vals) != len(headers):
            continue
        rows.append(vals)
    return pd.DataFrame(rows, columns=headers)


def parse_mean_sd_percent(cell: str) -> tuple[float, float]:
    """
    Parse cells like '26.00 ± 4.35%' or '26.00 ± 4.35 %' into fractions.
    """
    s = str(cell).replace("%", "").strip()
    if "±" not in s:
        raise ValueError(f"Expected mean ± SD cell, got {cell!r}")
    mean_s, sd_s = [x.strip() for x in s.split("±", 1)]
    return float(mean_s) / 100.0, float(sd_s) / 100.0


def load_base6_known_from_markdown(runs_root: Path) -> pd.DataFrame:
    path = find_unique_by_name(
        runs_root / "BRCA_evidence_aware_pilot_v0_2",
        "known_knowledge_recovery_summary_v0_1.md",
    )
    table = parse_markdown_table(path, "Model-level Primary Results")

    rows = []
    for r in table.itertuples(index=False):
        vals = list(r)
        method = str(vals[0]).strip().lower()
        # Table schema is frozen:
        # model | Physical mean | SD | Specific pathway mean | SD |
        # Any-specific mean | SD | Multi-source mean | SD |
        # Reference-unmatched mean | SD
        rows.append({
            "method": method,
            "any_specific_mean": float(str(vals[5]).replace("%", "")) / 100.0,
            "any_specific_sd": float(str(vals[6]).replace("%", "")) / 100.0,
            "reference_unmatched_mean":
                float(str(vals[9]).replace("%", "")) / 100.0,
            "reference_unmatched_sd":
                float(str(vals[10]).replace("%", "")) / 100.0,
        })
    out = pd.DataFrame(rows)
    required = set(METHODS[:6])
    if set(out["method"]) != required:
        raise AssertionError(
            f"Base6 Known markdown methods drift: {sorted(out['method'])}"
        )
    out.attrs["source_path"] = str(path)
    out.attrs["source_sha256"] = sha256_file(path)
    out.attrs["source_mode"] = "FROZEN_MARKDOWN_SUMMARY"
    return out


def load_base6_robust_from_markdown(runs_root: Path) -> pd.DataFrame:
    path = find_unique_by_name(
        runs_root / "BRCA_evidence_aware_pilot_v0_2",
        "robust_novel_discovery_summary_v0_1.md",
    )
    table = parse_markdown_table(path, "Model-level Known-vs-Novel Profile")

    rows = []
    for _, r in table.iterrows():
        method = str(r.iloc[0]).strip().lower()
        known_mean, known_sd = parse_mean_sd_percent(r.iloc[1])
        unmatched_mean, unmatched_sd = parse_mean_sd_percent(r.iloc[2])
        high_mean, high_sd = parse_mean_sd_percent(r.iloc[3])
        n1_mean, n1_sd = parse_mean_sd_percent(r.iloc[4])
        robust_mean, robust_sd = parse_mean_sd_percent(r.iloc[5])
        rows.append({
            "method": method,
            "known_supported_mean": known_mean,
            "known_supported_sd": known_sd,
            "reference_unmatched_mean": unmatched_mean,
            "reference_unmatched_sd": unmatched_sd,
            "native_high_mean": high_mean,
            "native_high_sd": high_sd,
            "primary_N1_mean": n1_mean,
            "primary_N1_sd": n1_sd,
            "robust_among_unmatched_mean": robust_mean,
            "robust_among_unmatched_sd": robust_sd,
        })
    out = pd.DataFrame(rows)
    if set(out["method"]) != set(METHODS[:6]):
        raise AssertionError(
            f"Base6 Robust markdown methods drift: {sorted(out['method'])}"
        )
    out.attrs["source_path"] = str(path)
    out.attrs["source_sha256"] = sha256_file(path)
    out.attrs["source_mode"] = "FROZEN_MARKDOWN_SUMMARY"
    return out


def load_base6_degree74b_from_markdown(runs_root: Path) -> pd.DataFrame:
    """
    Load the corrected Step74B model-level inference at K=30.
    This is preferred over the older Step67 subtype-p aggregation p-values.
    """
    path = find_unique_by_name(
        runs_root / "BRCA_evidence_aware_pilot_v0_2",
        "model_level_degree_matched_aggregate_summary_v0_1.md",
    )
    table = parse_markdown_table(
        path, "Primary K-sensitivity model-level inference"
    )
    table.columns = [str(c).strip() for c in table.columns]

    rows = []
    for _, r in table.iterrows():
        method = str(r.iloc[0]).strip().lower()
        k = int(float(str(r.iloc[1]).strip()))
        if method not in METHODS[:6] or k != 30:
            continue
        rows.append({
            "method": method,
            "degree_null_mean": float(str(r.iloc[3]).strip()),
            "degree_enrichment_ratio": float(str(r.iloc[4]).strip()),
            "degree_empirical_p": float(str(r.iloc[5]).strip()),
            "degree_control_version":
                "STEP74B_MODEL_LEVEL_AGGREGATE_INFERENCE",
        })

    out = pd.DataFrame(rows)
    if set(out["method"]) != set(METHODS[:6]):
        raise AssertionError(
            f"Base6 Step74B methods drift: {sorted(out['method'])}"
        )
    out.attrs["source_path"] = str(path)
    out.attrs["source_sha256"] = sha256_file(path)
    out.attrs["source_mode"] = "FROZEN_MARKDOWN_SUMMARY"
    return out


def load_base6_model_metrics(runs_root: Path) -> pd.DataFrame:
    # First try historical CSV/Parquet artifacts by semantic columns, not name.
    pilot = runs_root / "BRCA_evidence_aware_pilot_v0_2"
    candidates = sorted(list(pilot.glob("**/*.csv")) + list(pilot.glob("**/*.parquet")))
    required_methods = set(METHODS[:6])

    for p in candidates:
        try:
            df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_parquet(p)
        except Exception:
            continue
        if "method" not in df.columns:
            continue
        methods = set(df["method"].astype(str).str.lower())
        if not required_methods.issubset(methods):
            continue

        cols = set(df.columns)
        # Accept later-style names when present.
        if {"any_specific_mean", "reference_unmatched_mean"}.issubset(cols):
            out = df.copy()
            out["method"] = out["method"].astype(str).str.lower()
            out = out[out["method"].isin(required_methods)].copy()
            if out["method"].nunique() == 6 and len(out) == 6:
                out.attrs["source_path"] = str(p)
                out.attrs["source_sha256"] = sha256_file(p)
                out.attrs["source_mode"] = "SEMANTIC_TABLE_DISCOVERY"
                return out

        # Accept Step66 model-summary style columns.
        any_candidates = [
            "any_specific_supported_fraction_at30_mean",
            "any_specific_fraction_mean",
        ]
        unmatched_candidates = [
            "reference_unmatched_fraction_at30_mean",
            "reference_unmatched_fraction_mean",
        ]
        any_col = next((c for c in any_candidates if c in cols), None)
        un_col = next((c for c in unmatched_candidates if c in cols), None)
        if any_col and un_col:
            out = df[df["method"].astype(str).str.lower().isin(required_methods)].copy()
            out["method"] = out["method"].astype(str).str.lower()
            out = out.rename(columns={
                any_col: "any_specific_mean",
                un_col: "reference_unmatched_mean",
            })
            if out["method"].nunique() == 6 and len(out) == 6:
                out.attrs["source_path"] = str(p)
                out.attrs["source_sha256"] = sha256_file(p)
                out.attrs["source_mode"] = "SEMANTIC_TABLE_DISCOVERY"
                return out

    # Historical frozen Base6 is primarily summarized in Markdown.
    return load_base6_known_from_markdown(runs_root)


def load_base6_robust_metrics(runs_root: Path) -> pd.DataFrame:
    pilot = runs_root / "BRCA_evidence_aware_pilot_v0_2"
    required_methods = set(METHODS[:6])
    candidates = sorted(list(pilot.glob("**/*.csv")) + list(pilot.glob("**/*.parquet")))

    for p in candidates:
        try:
            df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_parquet(p)
        except Exception:
            continue
        if "method" not in df.columns:
            continue
        methods = set(df["method"].astype(str).str.lower())
        if not required_methods.issubset(methods):
            continue
        cols = set(df.columns)

        n1_col = next(
            (c for c in ["primary_N1_mean", "primary_n1_mean"] if c in cols),
            None,
        )
        high_col = "native_high_mean" if "native_high_mean" in cols else None
        if n1_col and high_col:
            out = df[df["method"].astype(str).str.lower().isin(required_methods)].copy()
            out["method"] = out["method"].astype(str).str.lower()
            if out["method"].nunique() == 6 and len(out) == 6:
                out.attrs["source_path"] = str(p)
                out.attrs["source_sha256"] = sha256_file(p)
                out.attrs["source_mode"] = "SEMANTIC_TABLE_DISCOVERY"
                return out

    return load_base6_robust_from_markdown(runs_root)


def ensure_method_column(
    df: pd.DataFrame,
    method: str,
    source_label: str,
) -> pd.DataFrame:
    """
    Normalize model identity for method-specific model-level artifacts.

    Later benchmark scripts were not perfectly uniform: some one-row
    method-specific CSVs include `method`, some use `model`, and some omit the
    identity column entirely because it is implicit in the run directory.
    """
    x = df.copy()

    if "method" in x.columns:
        x["method"] = x["method"].astype(str).str.lower()
        return x

    if "model" in x.columns:
        x = x.rename(columns={"model": "method"})
        x["method"] = x["method"].astype(str).str.lower()
        return x

    if "network_method" in x.columns:
        x = x.rename(columns={"network_method": "method"})
        x["method"] = x["method"].astype(str).str.lower()
        return x

    if len(x) == 1:
        x["method"] = method
        return x

    raise ValueError(
        f"{source_label}: missing method/model/network_method column and "
        f"contains {len(x)} rows, so method identity cannot be inferred safely. "
        f"Columns={list(x.columns)}"
    )


def normalize_known(
    df: pd.DataFrame,
    method: str,
    source_label: str = "Known model-level artifact",
) -> dict:
    """
    Normalize frozen Known-Knowledge model-level artifacts.

    Supported historical schemas:
      A) one-row wide table with method identity;
      B) one-row wide table without method identity;
      C) long metric table:
           metric | mean | sd | n_subtypes
         where method identity is implicit in the method-specific run directory.
    """
    raw = df.copy()

    # Long-format model-level summary, used by RegDiffusion.
    if {"metric", "mean", "sd"}.issubset(raw.columns):
        metric_raw = raw["metric"].astype(str)
        metric_norm = (
            metric_raw.str.lower()
            .str.strip()
            .str.replace("-", "_", regex=False)
            .str.replace(" ", "_", regex=False)
        )
        print(
            f"[KNOWN LONG] {method} metrics={metric_raw.tolist()}",
            flush=True,
        )

        def unique_metric(aliases, semantic_name):
            mask = metric_norm.isin(set(aliases))
            if int(mask.sum()) == 0:
                # Conservative semantic fallback.
                if semantic_name == "any_specific":
                    mask = (
                        metric_norm.str.contains("any", regex=False)
                        & metric_norm.str.contains("specific", regex=False)
                        & ~metric_norm.str.contains("multi", regex=False)
                    )
                elif semantic_name == "reference_unmatched":
                    mask = (
                        metric_norm.str.contains("reference", regex=False)
                        & metric_norm.str.contains("unmatched", regex=False)
                    )
            rows = raw.loc[mask]
            if len(rows) != 1:
                raise ValueError(
                    f"{source_label}: expected exactly one {semantic_name} "
                    f"row in long-format Known table, got {len(rows)}. "
                    f"Metrics={metric_raw.tolist()}"
                )
            return rows.iloc[0]

        any_row = unique_metric(
            [
                "any_specific",
                "any_specific_fraction",
                "any_specific_supported_fraction",
                "known_any_specific",
                "known_supported",
                "known_supported_fraction",
            ],
            "any_specific",
        )
        unmatched_row = unique_metric(
            [
                "reference_unmatched",
                "reference_unmatched_fraction",
                "unmatched",
                "unmatched_fraction",
            ],
            "reference_unmatched",
        )

        return {
            "known_any_specific_mean": float(any_row["mean"]),
            "known_any_specific_sd": float(any_row["sd"]),
            "reference_unmatched_mean": float(unmatched_row["mean"]),
            "reference_unmatched_sd": float(unmatched_row["sd"]),
        }

    # Wide model-level table.
    x = ensure_method_column(raw, method, source_label)
    row = x[x["method"].astype(str).str.lower() == method]
    if len(row) != 1:
        raise RuntimeError(
            f"{method}: expected one Known model row in {source_label}, "
            f"got {len(row)}; columns={list(x.columns)}"
        )
    r = row.iloc[0]

    def get(*names):
        for n in names:
            if n in row.columns:
                return float(r[n])
        return np.nan

    result = {
        "known_any_specific_mean": get(
            "any_specific_mean",
            "known_any_specific_mean",
            "any_specific_supported_fraction_at30_mean",
            "any_specific_fraction_mean",
        ),
        "known_any_specific_sd": get(
            "any_specific_sd",
            "known_any_specific_sd",
            "any_specific_supported_fraction_at30_sd",
            "any_specific_fraction_sd",
        ),
        "reference_unmatched_mean": get(
            "reference_unmatched_mean",
            "reference_unmatched_fraction_at30_mean",
            "reference_unmatched_fraction_mean",
        ),
        "reference_unmatched_sd": get(
            "reference_unmatched_sd",
            "reference_unmatched_fraction_at30_sd",
            "reference_unmatched_fraction_sd",
        ),
    }

    if np.isnan(result["known_any_specific_mean"]):
        raise ValueError(
            f"{source_label}: cannot resolve any-specific model-level mean. "
            f"Columns={list(x.columns)}"
        )
    if np.isnan(result["reference_unmatched_mean"]):
        raise ValueError(
            f"{source_label}: cannot resolve reference-unmatched model-level mean. "
            f"Columns={list(x.columns)}"
        )
    return result


def normalize_robust(
    df: pd.DataFrame,
    method: str,
    source_label: str = "Robust model-level artifact",
) -> dict:
    raw = df.copy()

    # Defensive compatibility for any future long-format robust summary.
    if {"metric", "mean", "sd"}.issubset(raw.columns):
        metric_raw = raw["metric"].astype(str)
        metric_norm = (
            metric_raw.str.lower()
            .str.strip()
            .str.replace("-", "_", regex=False)
            .str.replace(" ", "_", regex=False)
        )
        print(
            f"[ROBUST LONG] {method} metrics={metric_raw.tolist()}",
            flush=True,
        )

        def unique_metric(aliases, semantic_name):
            mask = metric_norm.isin(set(aliases))
            rows = raw.loc[mask]
            if len(rows) != 1:
                raise ValueError(
                    f"{source_label}: expected exactly one {semantic_name} "
                    f"row in long-format Robust table, got {len(rows)}. "
                    f"Metrics={metric_raw.tolist()}"
                )
            return rows.iloc[0]

        hi = unique_metric(
            ["native_high", "native_high_fraction"],
            "native_high",
        )
        n1 = unique_metric(
            [
                "primary_n1",
                "primary_n1_fraction",
                "primary_robust_novel",
                "primary_robust_novel_fraction",
            ],
            "primary_n1",
        )

        return {
            "native_high_mean": float(hi["mean"]),
            "native_high_sd": float(hi["sd"]),
            "primary_n1_mean": float(n1["mean"]),
            "primary_n1_sd": float(n1["sd"]),
            "K1": np.nan,
            "K2": np.nan,
            "N1": np.nan,
            "N2": np.nan,
        }

    x = ensure_method_column(df, method, source_label)
    row = x[x["method"].astype(str).str.lower() == method]
    if len(row) != 1:
        raise RuntimeError(
            f"{method}: expected one Robust model row in {source_label}, "
            f"got {len(row)}; columns={list(x.columns)}"
        )
    r = row.iloc[0]

    def get(*names):
        for n in names:
            if n in row.columns:
                return float(r[n])
        return np.nan

    result = {
        "native_high_mean": get(
            "native_high_mean",
            "native_high_fraction_mean",
        ),
        "native_high_sd": get(
            "native_high_sd",
            "native_high_fraction_sd",
        ),
        "primary_n1_mean": get(
            "primary_N1_mean",
            "primary_n1_mean",
            "primary_N1_fraction_mean",
            "primary_n1_fraction_mean",
            "primary_robust_novel_fraction_mean",
        ),
        "primary_n1_sd": get(
            "primary_N1_sd",
            "primary_n1_sd",
            "primary_N1_fraction_sd",
            "primary_n1_fraction_sd",
            "primary_robust_novel_fraction_sd",
        ),
        "K1": get("K1", "K1_occurrences"),
        "K2": get("K2", "K2_occurrences"),
        "N1": get("N1", "N1_occurrences", "primary_robust_novel_occurrences"),
        "N2": get("N2", "N2_occurrences"),
    }

    if np.isnan(result["primary_n1_mean"]):
        raise ValueError(
            f"{source_label}: cannot resolve Primary-N1 model-level mean. "
            f"Columns={list(x.columns)}"
        )
    return result


def load_degree_control(runs_root: Path, method: str) -> dict:
    """
    Load frozen model-level degree-matched inference without recomputation.

    Supports:
    1) long format: metric=any_specific + null_mean/enrichment_ratio/p;
    2) single-row direct model-level format;
    3) single-row wide any-specific-prefixed format.
    """
    hits = sorted(
        p for p in runs_root.glob(
            "**/degree_matched_random_control_model_level_v1_0.csv"
        )
        if method in str(p).lower()
    )

    if hits:
        # Multiple copies are okay only when identical.
        by_sha = {}
        for p in hits:
            by_sha.setdefault(sha256_file(p), []).append(p)
        if len(by_sha) > 1:
            raise RuntimeError(
                f"{method}: conflicting degree-control model-level files: {hits}"
            )
        path = hits[0]
        df = pd.read_csv(path)
        print(
            f"[DEGREE CSV] {method} columns={list(df.columns)} rows={len(df)}",
            flush=True,
        )

        if "method" in df.columns:
            method_mask = df["method"].astype(str).str.lower().eq(method)
            if method_mask.any():
                df = df.loc[method_mask].copy()
                print(
                    f"[DEGREE CSV] {method} rows after method filter={len(df)}",
                    flush=True,
                )

        # Some methods (notably GRNFormer) store the frozen primary full-universe
        # degree control and a supplemental candidate-space sensitivity in the
        # same model-level CSV. FINAL Evidence Profile must use the frozen
        # PRIMARY control only.
        if "control" in df.columns:
            controls = df["control"].astype(str)
            control_values = controls.tolist()
            print(
                f"[DEGREE CONTROLS] {method}: {control_values}",
                flush=True,
            )

            primary_aliases = {
                "full_5151_primary",
                "primary",
                "primary_full_5151",
                "full_universe_primary",
            }
            control_norm = (
                controls.str.lower()
                .str.strip()
                .str.replace("-", "_", regex=False)
                .str.replace(" ", "_", regex=False)
            )
            primary_mask = control_norm.isin(primary_aliases)

            if int(primary_mask.sum()) > 0:
                # Long-format primary control has one row per metric.
                df = df.loc[primary_mask].copy()
                print(
                    f"[DEGREE PRIMARY CONTROL] {method}: "
                    f"full_5151_primary rows={len(df)}",
                    flush=True,
                )
            else:
                unique_controls = sorted(control_norm.unique().tolist())
                if len(unique_controls) == 1:
                    print(
                        f"[DEGREE PRIMARY CONTROL] {method}: "
                        f"single available control={unique_controls[0]}",
                        flush=True,
                    )
                else:
                    raise ValueError(
                        f"{method}: multiple degree controls are present but "
                        "the frozen primary `full_5151_primary` control cannot "
                        f"be identified. controls={unique_controls}"
                    )

        # Standard/legacy long-format contract. Historical files use several
        # labels for the same frozen "any-specific" benchmark metric.
        if "metric" in df.columns:
            metric_raw = df["metric"].astype(str)
            metric_norm = (
                metric_raw.str.lower()
                .str.strip()
                .str.replace("-", "_", regex=False)
                .str.replace(" ", "_", regex=False)
            )

            exact_aliases = {
                "any_specific",
                "primary_any_specific",
                "primary_any_specific_support",
                "any_specific_support",
                "known_any_specific",
                "known_any_specific_support",
                "evidence_supported_any_specific",
            }

            mask = metric_norm.isin(exact_aliases)

            # Conservative semantic fallback: must contain both "any" and
            # "specific", while excluding multi-source labels.
            if int(mask.sum()) == 0:
                mask = (
                    metric_norm.str.contains("any", regex=False)
                    & metric_norm.str.contains("specific", regex=False)
                    & ~metric_norm.str.contains("multi", regex=False)
                )

            print(
                f"[DEGREE METRICS] {method}: "
                f"{metric_raw.astype(str).tolist()}",
                flush=True,
            )

            row = df[mask]
            if len(row) == 1:
                r = row.iloc[0]
                p_col = next(
                    (
                        c for c in [
                            "empirical_p_one_sided",
                            "empirical_p",
                            "model_level_empirical_p",
                        ]
                        if c in row.columns
                    ),
                    None,
                )
                if p_col is None:
                    raise ValueError(
                        f"{path}: matched any-specific row lacks empirical p column"
                    )
                return {
                    "degree_null_mean": float(r["null_mean"]),
                    "degree_enrichment_ratio": float(r["enrichment_ratio"]),
                    "degree_empirical_p": float(r[p_col]),
                }

            if len(row) > 1:
                raise ValueError(
                    f"{method}: multiple candidate any-specific degree rows "
                    f"after alias normalization: "
                    f"{row[['metric']].to_dict(orient='records')}"
                )

        # Method-specific one-row output: identity is implicit in directory.
        if len(df) == 1:
            r = df.iloc[0]

            def first_existing(names):
                for n in names:
                    if n in df.columns:
                        return n
                return None

            null_col = first_existing([
                "null_mean",
                "any_specific_null_mean",
                "null_any_specific_mean",
                "degree_null_mean",
            ])
            enrich_col = first_existing([
                "enrichment_ratio",
                "any_specific_enrichment_ratio",
                "degree_enrichment_ratio",
            ])
            p_col = first_existing([
                "empirical_p_one_sided",
                "empirical_p",
                "model_level_empirical_p",
                "any_specific_empirical_p_one_sided",
                "any_specific_empirical_p",
                "degree_empirical_p",
            ])

            if null_col and enrich_col and p_col:
                return {
                    "degree_null_mean": float(r[null_col]),
                    "degree_enrichment_ratio": float(r[enrich_col]),
                    "degree_empirical_p": float(r[p_col]),
                }

        metric_values = (
            df["metric"].astype(str).tolist()
            if "metric" in df.columns
            else None
        )
        raise ValueError(
            f"{method}: cannot normalize frozen degree-control schema from "
            f"{path}. Columns={list(df.columns)}, rows={len(df)}, "
            f"metric_values={metric_values}"
        )

    # Base6 fallback retained for completeness; Base6 main path uses Step74B.
    candidates = sorted(
        runs_root.glob(
            "BRCA_evidence_aware_pilot_v0_2/**/*degree*matched*model*.csv"
        )
    )
    for p in candidates:
        df = pd.read_csv(p)
        cols = set(df.columns)
        if "method" in cols and "metric" in cols:
            row = df[
                df["method"].astype(str).str.lower().eq(method)
                & df["metric"].astype(str).str.lower().eq("any_specific")
            ]
            if len(row) == 1:
                r = row.iloc[0]
                p_col = next(
                    (
                        c for c in [
                            "empirical_p_one_sided",
                            "empirical_p",
                            "model_level_empirical_p",
                        ]
                        if c in row.columns
                    ),
                    None,
                )
                if p_col:
                    return {
                        "degree_null_mean": float(r["null_mean"]),
                        "degree_enrichment_ratio": float(r["enrichment_ratio"]),
                        "degree_empirical_p": float(r[p_col]),
                    }

    raise FileNotFoundError(
        f"{method}: cannot locate a frozen model-level degree-matched control"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs_root",
        type=Path,
        default=Path("/data/WJR/gesubnet_agent/1_audit_framework_v2/runs"),
    )
    ap.add_argument(
        "--final_n1_cf_by_method",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/31_final_n1_cf_integration_v1_2/"
            "final_n1_cf_by_method_v1_0.csv"
        ),
    )
    ap.add_argument(
        "--final_n1_cf_manifest",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/31_final_n1_cf_integration_v1_2/"
            "run_manifest.json"
        ),
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/32_final_10method_evidence_profile_v1_8"
        ),
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.final_n1_cf_by_method.exists():
        raise FileNotFoundError(args.final_n1_cf_by_method)
    if not args.final_n1_cf_manifest.exists():
        raise FileNotFoundError(args.final_n1_cf_manifest)

    n1cf = pd.read_csv(args.final_n1_cf_by_method)
    n1cf["method"] = n1cf["method"].astype(str).str.lower()
    if set(n1cf["method"]) != set(METHODS):
        raise AssertionError(
            f"N1-CF methods mismatch: {sorted(n1cf['method'].unique())}"
        )

    base6_known = load_base6_model_metrics(args.runs_root)
    base6_robust = load_base6_robust_metrics(args.runs_root)
    base6_degree74b = load_base6_degree74b_from_markdown(args.runs_root)

    print(
        "[BASE6 SOURCE OK] Known:",
        base6_known.attrs.get("source_path", "semantic table"),
        flush=True,
    )
    print(
        "[BASE6 SOURCE OK] Robust:",
        base6_robust.attrs.get("source_path", "semantic table"),
        flush=True,
    )
    print(
        "[BASE6 SOURCE OK] Degree Step74B:",
        base6_degree74b.attrs.get("source_path"),
        flush=True,
    )

    rows = []
    source_map = {}

    for method in METHODS:
        legacy_degree = None
        if method in METHODS[:6]:
            known = normalize_known(
                base6_known,
                method,
                source_label=str(
                    base6_known.attrs.get(
                        "source_path", "Base6 frozen Known table"
                    )
                ),
            )
            robust = normalize_robust(
                base6_robust,
                method,
                source_label=str(
                    base6_robust.attrs.get(
                        "source_path", "Base6 frozen Robust table"
                    )
                ),
            )
            source_map[method] = {
                "known_source": base6_known.attrs.get(
                    "source_path", "Base6 semantic table discovery"
                ),
                "known_sha256": base6_known.attrs.get("source_sha256"),
                "known_source_mode": base6_known.attrs.get("source_mode"),
                "robust_source": base6_robust.attrs.get(
                    "source_path", "Base6 semantic table discovery"
                ),
                "robust_sha256": base6_robust.attrs.get("source_sha256"),
                "robust_source_mode": base6_robust.attrs.get("source_mode"),
            }
        else:
            # DAGMA Step77 predates both the standardized model-level CSV
            # contract and the later summary.md contract. Its completed model-
            # level values are frozen in the project record and are used
            # directly here as a compatibility constant. No metric is recomputed.
            if method == "dagma":
                known = {
                    "known_any_specific_mean":
                        FROZEN_DAGMA_STEP77["known_any_specific_mean"],
                    "known_any_specific_sd":
                        FROZEN_DAGMA_STEP77["known_any_specific_sd"],
                    "reference_unmatched_mean":
                        FROZEN_DAGMA_STEP77["reference_unmatched_mean"],
                    "reference_unmatched_sd":
                        FROZEN_DAGMA_STEP77["reference_unmatched_sd"],
                }
                robust = {
                    "native_high_mean":
                        FROZEN_DAGMA_STEP77["native_high_mean"],
                    "native_high_sd":
                        FROZEN_DAGMA_STEP77["native_high_sd"],
                    "primary_n1_mean":
                        FROZEN_DAGMA_STEP77["primary_n1_mean"],
                    "primary_n1_sd":
                        FROZEN_DAGMA_STEP77["primary_n1_sd"],
                    "K1": np.nan,
                    "K2": np.nan,
                    "N1": 1.0,
                    "N2": np.nan,
                }
                legacy_degree = {
                    "degree_null_mean":
                        FROZEN_DAGMA_STEP77["degree_null_mean"],
                    "degree_enrichment_ratio":
                        FROZEN_DAGMA_STEP77["degree_enrichment_ratio"],
                    "degree_empirical_p":
                        FROZEN_DAGMA_STEP77["degree_empirical_p"],
                }
                dagma_dir = Path(FROZEN_DAGMA_STEP77["benchmark_dir"])
                if not dagma_dir.exists():
                    raise FileNotFoundError(
                        "Frozen DAGMA Step77 benchmark directory is missing: "
                        f"{dagma_dir}"
                    )
                source_map[method] = {
                    "known_source": str(dagma_dir),
                    "known_sha256": None,
                    "known_source_mode":
                        "FROZEN_STEP77_PROJECT_RECORD",
                    "robust_source": str(dagma_dir),
                    "robust_sha256": None,
                    "robust_source_mode":
                        "FROZEN_STEP77_PROJECT_RECORD",
                    "legacy_artifact_contract": True,
                    "frozen_values": dict(FROZEN_DAGMA_STEP77),
                }
                print(
                    "[LEGACY DAGMA SOURCE OK] "
                    f"Step77 frozen project record; benchmark_dir={dagma_dir}",
                    flush=True,
                )
            else:
                # GRNFormer, RegDiffusion and GIRAFFE use the standardized
                # model-level artifact contract.
                try:
                    known_path = find_benchmark_model_csv(
                        args.runs_root,
                        method,
                        "known_knowledge_recovery_model_level_v1_0.csv",
                    )
                    robust_path = find_benchmark_model_csv(
                        args.runs_root,
                        method,
                        "robust_novel_discovery_model_level_v1_0.csv",
                    )
                    known_df = pd.read_csv(known_path)
                    robust_df = pd.read_csv(robust_path)
                    print(
                        f"[MODEL CSV] {method} Known columns="
                        f"{list(known_df.columns)} rows={len(known_df)}",
                        flush=True,
                    )
                    print(
                        f"[MODEL CSV] {method} Robust columns="
                        f"{list(robust_df.columns)} rows={len(robust_df)}",
                        flush=True,
                    )
                    known = normalize_known(
                        known_df, method, source_label=str(known_path)
                    )
                    robust = normalize_robust(
                        robust_df, method, source_label=str(robust_path)
                    )
                    source_map[method] = {
                        "known_source": str(known_path),
                        "known_sha256": sha256_file(known_path),
                        "known_source_mode": "MODEL_LEVEL_CSV",
                        "robust_source": str(robust_path),
                        "robust_sha256": sha256_file(robust_path),
                        "robust_source_mode": "MODEL_LEVEL_CSV",
                    }
                    legacy_degree = None
                except FileNotFoundError:
                    # Compatibility fallback retained for any future legacy
                    # method-specific run that has a frozen benchmark summary.
                    summary_path = discover_method_benchmark_summary(
                        args.runs_root, method
                    )
                    known, robust, legacy_degree = parse_method_benchmark_summary(
                        summary_path, method
                    )
                    source_map[method] = {
                        "known_source": str(summary_path),
                        "known_sha256": sha256_file(summary_path),
                        "known_source_mode":
                            "FROZEN_METHOD_BENCHMARK_MARKDOWN",
                        "robust_source": str(summary_path),
                        "robust_sha256": sha256_file(summary_path),
                        "robust_source_mode":
                            "FROZEN_METHOD_BENCHMARK_MARKDOWN",
                    }
                    print(
                        f"[LEGACY METHOD SOURCE OK] {method}: {summary_path}",
                        flush=True,
                    )

        if method in METHODS[:6]:
            dr = base6_degree74b[
                base6_degree74b["method"] == method
            ].iloc[0]
            degree = {
                "degree_null_mean": float(dr["degree_null_mean"]),
                "degree_enrichment_ratio":
                    float(dr["degree_enrichment_ratio"]),
                "degree_empirical_p": float(dr["degree_empirical_p"]),
            }
            source_map[method]["degree_source"] = (
                base6_degree74b.attrs.get("source_path")
            )
            source_map[method]["degree_sha256"] = (
                base6_degree74b.attrs.get("source_sha256")
            )
            source_map[method]["degree_control_version"] = (
                "STEP74B_MODEL_LEVEL_AGGREGATE_INFERENCE_K30"
            )
        else:
            if "legacy_degree" in locals() and legacy_degree is not None:
                degree = {
                    "degree_null_mean": legacy_degree["degree_null_mean"],
                    "degree_enrichment_ratio":
                        legacy_degree["degree_enrichment_ratio"],
                    "degree_empirical_p":
                        legacy_degree["degree_empirical_p"],
                }
                source_map[method]["degree_source"] = (
                    source_map[method]["known_source"]
                )
                source_map[method]["degree_sha256"] = (
                    source_map[method]["known_sha256"]
                )
                source_map[method]["degree_control_version"] = (
                    "FROZEN_METHOD_BENCHMARK_MARKDOWN"
                )
            else:
                degree = load_degree_control(args.runs_root, method)

        # Prevent the compatibility fallback from leaking into the next method.
        legacy_degree = None

        cf = n1cf[n1cf["method"] == method].iloc[0]
        if method == "dagma":
            if int(cf["primary_n1_occurrences"]) != int(
                FROZEN_DAGMA_STEP77["primary_n1_occurrences"]
            ):
                raise AssertionError(
                    "DAGMA Step77 frozen Primary-N1 count disagrees with "
                    "Step108 final integration."
                )
        rows.append({
            "method": method,
            **known,
            **degree,
            **robust,
            "primary_n1_occurrences": int(cf["primary_n1_occurrences"]),
            "final_n1_cf_count": int(cf["final_n1_cf_count"]),
            "final_n1_cf_fraction": float(cf["final_n1_cf_fraction"]),
            "mean_eligible_independent_family_support_count": float(
                cf["mean_eligible_independent_family_support_count"]
            ),
            "conditional_external_information": method in CONDITIONAL_METHODS,
        })

    profile = pd.DataFrame(rows)

    # Final schema-completeness gate. The evidence-profile table must not
    # silently contain missing core dimensions due to historical naming drift.
    required_numeric = [
        "known_any_specific_mean",
        "reference_unmatched_mean",
        "degree_null_mean",
        "degree_enrichment_ratio",
        "degree_empirical_p",
        "native_high_mean",
        "primary_n1_mean",
        "final_n1_cf_fraction",
    ]
    missing_core = {}
    for _, rr in profile.iterrows():
        bad = [
            c for c in required_numeric
            if c not in profile.columns or pd.isna(rr[c])
        ]
        if bad:
            missing_core[str(rr["method"])] = bad
    if missing_core:
        raise RuntimeError(
            "Final evidence-profile core metrics are incomplete: "
            f"{missing_core}"
        )

    # Consistency: Primary N1 pooled count must match final integration.
    if int(profile["primary_n1_occurrences"].sum()) != 532:
        raise AssertionError(
            f"Primary N1 total drift: {profile['primary_n1_occurrences'].sum()}"
        )
    if int(profile["final_n1_cf_count"].sum()) != 400:
        raise AssertionError(
            f"Final N1-CF total drift: {profile['final_n1_cf_count'].sum()}"
        )

    out_csv = args.out_dir / "final_10method_evidence_profile_v1_0.csv"
    profile.to_csv(out_csv, index=False)

    # A presentation table without scores/ranks.
    present = profile[
        [
            "method",
            "known_any_specific_mean",
            "degree_enrichment_ratio",
            "degree_empirical_p",
            "native_high_mean",
            "primary_n1_mean",
            "primary_n1_occurrences",
            "final_n1_cf_count",
            "final_n1_cf_fraction",
            "conditional_external_information",
        ]
    ].copy()

    summary = [
        "# Final 10-Method Evidence Profile v1.0",
        "",
        "This table is an evidence profile, not a scalar score or overall ranking.",
        "",
        "## Frozen model-level profile",
        "",
        present.to_markdown(index=False),
        "",
        "## Reading guide",
        "",
        "- `known_any_specific_mean`: Evidence-supported fraction@30 under frozen BioGRID physical OR Reactome≤50 Reference v0.2.",
        "- `degree_enrichment_ratio`: observed any-specific support relative to exact degree-bin matched null.",
        "- `native_high_mean`: fraction of Top30 occurrences with method-native HIGH reliability.",
        "- `primary_n1_mean`: Reference-v0.2-unmatched AND Native-HIGH fraction@30.",
        "- `final_n1_cf_fraction`: fraction of that method's frozen Primary N1 occurrences receiving at least one strict eligible independent cross-family positive-native support source.",
        "",
        "## Interpretation boundary",
        "",
        "Do not interpret Reference-unmatched as false, Native-HIGH as biological truth, or FINAL N1-CF as biological validation.",
        "",
        "GRNFormer and GIRAFFE remain conditional external-information methods. Their own families do not contribute strict independent-family votes.",
    ]
    summary_path = args.out_dir / "summary.md"
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_revision": {
            "revision": "V1_8",
            "reason": (
                "Long-format model-level Known-summary compatibility. V1.8 "
                "retains all prior frozen-schema mappings and additionally "
                "supports method-specific model-level tables encoded as "
                "`metric, mean, sd, n_subtypes`, as used by RegDiffusion. "
                "The any-specific and reference-unmatched rows are selected "
                "uniquely by frozen metric semantics. No metric is recomputed."
            ),
            "scientific_protocol_changed": False,
        },
        "methods": METHODS,
        "legacy_dagma_step77_frozen_profile": FROZEN_DAGMA_STEP77,
        "overall_ranking_computed": False,
        "scalar_overall_score_computed": False,
        "final_primary_n1_total": int(profile["primary_n1_occurrences"].sum()),
        "final_n1_cf_total": int(profile["final_n1_cf_count"].sum()),
        "sources": source_map,
        "final_n1_cf_input": {
            "path": str(args.final_n1_cf_by_method),
            "sha256": sha256_file(args.final_n1_cf_by_method),
        },
        "final_n1_cf_manifest": {
            "path": str(args.final_n1_cf_manifest),
            "sha256": sha256_file(args.final_n1_cf_manifest),
        },
        "output": {
            "profile_csv": str(out_csv),
            "profile_sha256": sha256_file(out_csv),
            "summary": str(summary_path),
        },
        "next_step": (
            "Use this frozen evidence profile for paper figures/tables and "
            "method-family interpretation. Keep FEI and independent synthetic "
            "truth as separate framework-validity experiments."
        ),
    }
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[DONE] Final 10-method evidence profile")
    print(profile.to_string(index=False))
    print("Output:", args.out_dir)


if __name__ == "__main__":
    main()
