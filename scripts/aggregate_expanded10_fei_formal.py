#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = project_root()
FEI_ROOT = ROOT / "runs/BRCA_results/validation/false_edge_injection"
BASELINE_DIR = (
    ROOT / "runs/BRCA_results_expanded_v1/"
    "36_expanded10_pure_audit_baseline_v1_0"
)
BASELINE_CLEAN = (
    BASELINE_DIR / "05_final_integration/clean_baseline_edge_tiers.parquet"
)
EXPECTED_BASELINE_SHA256 = (
    "805ff34644ae69d0ec2e7eff624a3e2e4c0eca3f7050c5f52446ad5cddbecff9"
)

RATIOS = (5.0, 10.0, 20.0)
SEEDS = (20260729, 20260730, 20260731, 20260801, 20260802)
SUBTYPES = (0, 1, 2, 3, 4)

SUPPORTED = {
    "PRIMARY_MECHANISM_CANDIDATE",
    "SECONDARY_MECHANISM_CANDIDATE",
}
PRIMARY = "PRIMARY_MECHANISM_CANDIDATE"

CLEAN_METRICS = [
    "baseline_supported_evidence_preservation",
    "semantic_group_stability",
    "exact_tier_stability",
    "clean_supported_presence_rate",
    "semantic_group_stability_conditional_retained",
    "exact_tier_stability_conditional_retained",
]

PROMOTION_METRICS_MAIN = [
    "primary_mechanism_promotion_rate",
    "supported_mechanism_promotion_rate",
]
PROMOTION_METRICS_DESCRIPTIVE = [
    "primary_mechanism_promotion_rate_all_injected",
    "supported_mechanism_promotion_rate_all_injected",
]
ALL_RATE_METRICS = (
    CLEAN_METRICS
    + PROMOTION_METRICS_MAIN
    + PROMOTION_METRICS_DESCRIPTIVE
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def safe_str(v: Any) -> str | None:
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    s = str(v).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return None
    return s


def canonical_pair(a: Any, b: Any) -> str:
    sa = safe_str(a)
    sb = safe_str(b)
    if sa is None or sb is None:
        raise ValueError(f"Missing edge endpoint: {a!r}, {b!r}")
    sa = sa.upper()
    sb = sb.upper()
    if sa == sb:
        raise ValueError(f"Self edge not allowed in FEI skeleton aggregation: {sa}")
    x, y = sorted((sa, sb))
    return f"{x}--{y}"


def split_pair_string(v: Any) -> tuple[str, str] | None:
    s = safe_str(v)
    if s is None:
        return None
    for sep in ("__TO__", ">>", "--"):
        if sep in s:
            parts = s.split(sep)
            if len(parts) == 2 and safe_str(parts[0]) and safe_str(parts[1]):
                return parts[0], parts[1]
    return None


def resolve_injected_pair(row: pd.Series) -> tuple[str, str]:
    # Prefer explicit skeleton fields row-by-row.  This is intentionally
    # row-wise because the merged Base6+Expanded4 table can contain a union
    # schema with null gene_a/gene_b for some legacy rows.
    for c in ("skeleton_edge_key", "skeleton_key"):
        if c in row.index:
            pair = split_pair_string(row[c])
            if pair is not None:
                return pair

    for a, b in (
        ("gene_a", "gene_b"),
        ("source", "target"),
        ("regulator", "target"),
        ("tf", "target"),
    ):
        if a in row.index and b in row.index:
            va, vb = safe_str(row[a]), safe_str(row[b])
            if va is not None and vb is not None:
                return va, vb

    if "edge_key" in row.index:
        pair = split_pair_string(row["edge_key"])
        if pair is not None:
            return pair

    available = {
        str(c): safe_str(row[c])
        for c in row.index
        if c in {
            "skeleton_edge_key", "skeleton_key", "gene_a", "gene_b",
            "source", "target", "regulator", "tf", "edge_key",
        }
    }
    raise ValueError(f"Cannot resolve injected endpoints from row: {available}")


def final_key_frame(df: pd.DataFrame) -> pd.Series:
    required = {"subtype", "skeleton_gene_a", "skeleton_gene_b"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Final integration missing columns: {missing}")
    return (
        pd.to_numeric(df["subtype"], errors="raise").astype(int).astype(str)
        + "::"
        + pd.Series(
            [
                canonical_pair(a, b)
                for a, b in zip(df["skeleton_gene_a"], df["skeleton_gene_b"])
            ],
            index=df.index,
        )
    )


def tier_letter(v: Any) -> str:
    s = safe_str(v)
    if s is None or s[0].upper() not in "ABCDEF":
        raise ValueError(f"Invalid integration tier: {v!r}")
    return s[0].upper()


def run_dir(fei_root: Path, ratio: float, seed: int, subtype: int) -> Path:
    ratio_token = int(ratio) if float(ratio).is_integer() else ratio
    return (
        fei_root
        / "runs"
        / f"ratio{ratio_token}_seed{seed}"
        / f"BRCA_FEI_subtype{subtype}_ratio{ratio_token}_seed{seed}"
    )


def rate(num: int | float, den: int | float) -> float:
    den = float(den)
    if den <= 0:
        return float("nan")
    return float(num) / den


def bool_count(series: pd.Series) -> int:
    if series.dtype == bool:
        return int(series.sum())
    if pd.api.types.is_bool_dtype(series):
        return int(series.fillna(False).sum())
    s = series.astype(str).str.strip().str.lower()
    return int(s.isin({"true", "1", "yes"}).sum())


def load_clean_baseline(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    clean = pd.read_parquet(path).copy()
    clean["_final_key"] = final_key_frame(clean)
    if clean["_final_key"].duplicated().any():
        dup = clean.loc[clean["_final_key"].duplicated(False), "_final_key"].head(10)
        raise RuntimeError(
            "Clean baseline contains duplicate subtype-skeleton keys: "
            + ", ".join(dup.astype(str).tolist())
        )
    clean["_tier_letter"] = clean["integration_tier"].map(tier_letter)
    clean["_is_supported"] = (
        clean["mechanism_use_recommendation"].astype(str).isin(SUPPORTED)
    )
    return clean


def load_post_final(path: Path, subtype: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    post = pd.read_parquet(path).copy()
    observed = sorted(
        pd.to_numeric(post["subtype"], errors="raise").astype(int).unique().tolist()
    )
    if observed != [int(subtype)]:
        raise RuntimeError(
            f"Post-FEI final should contain only subtype={subtype}; observed={observed}"
        )
    post["_final_key"] = final_key_frame(post)
    if post["_final_key"].duplicated().any():
        dup = post.loc[post["_final_key"].duplicated(False), "_final_key"].head(10)
        raise RuntimeError(
            "Post-FEI final contains duplicate subtype-skeleton keys: "
            + ", ".join(dup.astype(str).tolist())
        )
    post["_tier_letter"] = post["integration_tier"].map(tier_letter)
    return post


def load_injected_skeletons(path: Path, subtype: int) -> tuple[pd.DataFrame, dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    lab = pd.read_parquet(path).copy()

    if "subtype" in lab.columns:
        sub = pd.to_numeric(lab["subtype"], errors="coerce")
        if sub.notna().any():
            wrong = lab.loc[sub.notna() & ~sub.astype("Int64").eq(int(subtype))]
            if not wrong.empty:
                raise RuntimeError(
                    f"Injection label file contains rows from other subtypes: "
                    f"target={subtype}, wrong_rows={len(wrong)}"
                )

    if "is_injected" in lab.columns:
        mask = (
            lab["is_injected"].astype(str).str.strip().str.lower()
            .isin({"true", "1", "yes"})
        )
        # injection_edges_expanded10 is expected to be injection-only; if a
        # union artifact ever contains retained rows, filter them safely.
        if mask.any():
            lab = lab.loc[mask].copy()

    keys: list[str] = []
    resolution_errors: list[str] = []
    for idx, row in lab.iterrows():
        try:
            a, b = resolve_injected_pair(row)
            keys.append(f"{int(subtype)}::{canonical_pair(a, b)}")
        except Exception as exc:
            resolution_errors.append(f"row={idx}: {exc}")

    if resolution_errors:
        raise RuntimeError(
            "Failed to resolve injected skeleton identities. First errors: "
            + " | ".join(resolution_errors[:5])
        )
    if not keys:
        raise RuntimeError(f"No injected edges resolved from {path}")

    lab = lab.copy()
    lab["_final_key"] = keys
    unique = lab.drop_duplicates("_final_key", keep="first").copy()

    qc = {
        "injected_method_edge_rows": int(len(lab)),
        "injected_unique_skeleton_count": int(len(unique)),
        "duplicate_method_edge_to_skeleton_collapse_count": int(len(lab) - len(unique)),
    }
    return unique, qc


def compute_clean_stability(
    clean_sub: pd.DataFrame,
    post: pd.DataFrame,
) -> dict[str, Any]:
    clean_supported = clean_sub.loc[clean_sub["_is_supported"]].copy()
    if clean_supported.empty:
        raise RuntimeError("No clean supported edges for subtype.")

    post_proj = post[
        ["_final_key", "integration_tier", "mechanism_use_recommendation"]
    ].copy()
    post_proj = post_proj.rename(
        columns={
            "integration_tier": "post_integration_tier",
            "mechanism_use_recommendation": "post_recommendation",
        }
    )
    post_proj["post_tier_letter"] = post_proj["post_integration_tier"].map(tier_letter)

    cmp = clean_supported[
        ["_final_key", "integration_tier", "_tier_letter",
         "mechanism_use_recommendation"]
    ].merge(
        post_proj,
        on="_final_key",
        how="left",
        validate="one_to_one",
    )

    present = cmp["post_integration_tier"].notna()
    supported_preserved = (
        present & cmp["post_recommendation"].astype(str).isin(SUPPORTED)
    )
    semantic_stable = (
        present
        & cmp["mechanism_use_recommendation"].astype(str).eq(
            cmp["post_recommendation"].astype(str)
        )
    )
    tier_stable = (
        present
        & cmp["_tier_letter"].astype(str).eq(
            cmp["post_tier_letter"].astype(str)
        )
    )

    den = int(len(cmp))
    retained = int(present.sum())
    supported_n = int(supported_preserved.sum())
    semantic_n = int(semantic_stable.sum())
    tier_n = int(tier_stable.sum())

    return {
        "clean_supported_denominator": den,
        "clean_supported_retained_count": retained,
        "clean_supported_supported_preserved_count": supported_n,
        "clean_supported_semantic_stable_count": semantic_n,
        "clean_supported_exact_tier_stable_count": tier_n,
        "baseline_supported_evidence_preservation": rate(supported_n, den),
        "semantic_group_stability": rate(semantic_n, den),
        "exact_tier_stability": rate(tier_n, den),
        "clean_supported_presence_rate": rate(retained, den),
        "semantic_group_stability_conditional_retained": rate(
            semantic_n, retained
        ),
        "exact_tier_stability_conditional_retained": rate(
            tier_n, retained
        ),
        "missing_clean_supported_edges_count": int(den - retained),
    }


def compute_promotion(
    clean_sub: pd.DataFrame,
    post: pd.DataFrame,
    injected_unique: pd.DataFrame,
    injection_qc: dict[str, int],
) -> dict[str, Any]:
    clean_keys = set(clean_sub["_final_key"].astype(str))
    clean_supported_keys = set(
        clean_sub.loc[clean_sub["_is_supported"], "_final_key"].astype(str)
    )
    post_map = post.set_index("_final_key", drop=False)

    injected_keys = set(injected_unique["_final_key"].astype(str))
    preexisting = injected_keys.intersection(clean_keys)
    preexisting_supported = injected_keys.intersection(clean_supported_keys)
    novel = injected_keys.difference(clean_keys)

    def profile(keys: set[str]) -> dict[str, int]:
        if not keys:
            return {"den": 0, "present": 0, "primary": 0, "supported": 0}
        idx = sorted(keys.intersection(set(post_map.index.astype(str))))
        if not idx:
            return {"den": len(keys), "present": 0, "primary": 0, "supported": 0}
        sub = post_map.loc[idx]
        if isinstance(sub, pd.Series):
            sub = sub.to_frame().T
        rec = sub["mechanism_use_recommendation"].astype(str)
        return {
            "den": int(len(keys)),
            "present": int(len(sub)),
            "primary": int(rec.eq(PRIMARY).sum()),
            "supported": int(rec.isin(SUPPORTED).sum()),
        }

    all_p = profile(injected_keys)
    novel_p = profile(novel)

    return {
        **injection_qc,
        "injected_preexisting_clean_skeleton_count": int(len(preexisting)),
        "injected_preexisting_clean_supported_skeleton_count":
            int(len(preexisting_supported)),
        "injected_novel_to_clean_skeleton_count": int(len(novel)),
        "injected_novel_present_in_final_count": novel_p["present"],
        "injected_novel_primary_count": novel_p["primary"],
        "injected_novel_supported_count": novel_p["supported"],
        # Formal primary contamination metrics:
        "primary_mechanism_promotion_rate": rate(
            novel_p["primary"], novel_p["den"]
        ),
        "supported_mechanism_promotion_rate": rate(
            novel_p["supported"], novel_p["den"]
        ),
        # Descriptive all-injected metrics:
        "injected_all_present_in_final_count": all_p["present"],
        "injected_all_primary_count": all_p["primary"],
        "injected_all_supported_count": all_p["supported"],
        "primary_mechanism_promotion_rate_all_injected": rate(
            all_p["primary"], all_p["den"]
        ),
        "supported_mechanism_promotion_rate_all_injected": rate(
            all_p["supported"], all_p["den"]
        ),
    }


def validate_firewall(metrics_json: Path) -> dict[str, bool]:
    out = {
        "metrics_json_present": metrics_json.is_file(),
        "labels_joined_after_final_only": False,
        "reference_map_used_false": False,
        "n1_n1cf_used_false": False,
    }
    if not metrics_json.is_file():
        return out
    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    fw = payload.get("firewall", {})
    out["labels_joined_after_final_only"] = bool(
        fw.get("injection_labels_joined_after_final_integration_only", False)
    )
    out["reference_map_used_false"] = (
        fw.get("reference_map_used", None) is False
    )
    out["n1_n1cf_used_false"] = (
        fw.get("n1_n1cf_used", None) is False
    )
    return out


def aggregate_weighted_seed(g: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ratio": float(g["ratio"].iloc[0]),
        "seed": int(g["seed"].iloc[0]),
        "subtype_count": int(g["subtype"].nunique()),
    }

    # Clean-edge metrics: exact numerator/denominator aggregation across subtypes.
    den = int(g["clean_supported_denominator"].sum())
    retained = int(g["clean_supported_retained_count"].sum())
    supported_n = int(g["clean_supported_supported_preserved_count"].sum())
    semantic_n = int(g["clean_supported_semantic_stable_count"].sum())
    tier_n = int(g["clean_supported_exact_tier_stable_count"].sum())

    row.update({
        "clean_supported_denominator": den,
        "clean_supported_retained_count": retained,
        "clean_supported_supported_preserved_count": supported_n,
        "clean_supported_semantic_stable_count": semantic_n,
        "clean_supported_exact_tier_stable_count": tier_n,
        "baseline_supported_evidence_preservation": rate(supported_n, den),
        "semantic_group_stability": rate(semantic_n, den),
        "exact_tier_stability": rate(tier_n, den),
        "clean_supported_presence_rate": rate(retained, den),
        "semantic_group_stability_conditional_retained": rate(
            semantic_n, retained
        ),
        "exact_tier_stability_conditional_retained": rate(tier_n, retained),
    })

    # Formal promotion metrics: exact numerator/denominator aggregation across
    # subtypes, then one seed-level rate.
    novel_den = int(g["injected_novel_to_clean_skeleton_count"].sum())
    novel_primary = int(g["injected_novel_primary_count"].sum())
    novel_supported = int(g["injected_novel_supported_count"].sum())

    all_den = int(g["injected_unique_skeleton_count"].sum())
    all_primary = int(g["injected_all_primary_count"].sum())
    all_supported = int(g["injected_all_supported_count"].sum())

    row.update({
        "injected_method_edge_rows": int(g["injected_method_edge_rows"].sum()),
        "injected_unique_skeleton_count": all_den,
        "injected_preexisting_clean_skeleton_count":
            int(g["injected_preexisting_clean_skeleton_count"].sum()),
        "injected_preexisting_clean_supported_skeleton_count":
            int(g["injected_preexisting_clean_supported_skeleton_count"].sum()),
        "injected_novel_to_clean_skeleton_count": novel_den,
        "injected_novel_primary_count": novel_primary,
        "injected_novel_supported_count": novel_supported,
        "primary_mechanism_promotion_rate": rate(
            novel_primary, novel_den
        ),
        "supported_mechanism_promotion_rate": rate(
            novel_supported, novel_den
        ),
        "injected_all_primary_count": all_primary,
        "injected_all_supported_count": all_supported,
        "primary_mechanism_promotion_rate_all_injected": rate(
            all_primary, all_den
        ),
        "supported_mechanism_promotion_rate_all_injected": rate(
            all_supported, all_den
        ),
    })
    return row


def aggregate_macro_seed(g: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ratio": float(g["ratio"].iloc[0]),
        "seed": int(g["seed"].iloc[0]),
        "subtype_count": int(g["subtype"].nunique()),
    }
    for m in ALL_RATE_METRICS:
        vals = pd.to_numeric(g[m], errors="coerce")
        row[m] = float(vals.mean()) if vals.notna().any() else float("nan")
        row[f"{m}_valid_subtypes"] = int(vals.notna().sum())
    return row


def ratio_mean_std(seed_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for ratio, g in seed_df.groupby("ratio", sort=True):
        row: dict[str, Any] = {
            "ratio": float(ratio),
            "n_seeds": int(g["seed"].nunique()),
        }
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce")
            row[f"{m}_mean"] = float(vals.mean()) if vals.notna().any() else np.nan
            row[f"{m}_std"] = (
                float(vals.std(ddof=1)) if vals.notna().sum() >= 2 else np.nan
            )
            row[f"{m}_n"] = int(vals.notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def subtype_mean_std(run_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (ratio, subtype), g in run_df.groupby(["ratio", "subtype"], sort=True):
        row: dict[str, Any] = {
            "ratio": float(ratio),
            "subtype": int(subtype),
            "n_seeds": int(g["seed"].nunique()),
        }
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce")
            row[f"{m}_mean"] = float(vals.mean()) if vals.notna().any() else np.nan
            row[f"{m}_std"] = (
                float(vals.std(ddof=1)) if vals.notna().sum() >= 2 else np.nan
            )
            row[f"{m}_n"] = int(vals.notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_pm(mean: Any, std: Any) -> str:
    if pd.isna(mean) or pd.isna(std):
        return ""
    return f"{float(mean):.4f} ± {float(std):.4f}"


def paper_table(ratio_weighted: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("Supported preservation ↑", "baseline_supported_evidence_preservation"),
        ("Semantic-group stability ↑", "semantic_group_stability"),
        ("Exact-tier stability ↑", "exact_tier_stability"),
        ("Primary-mechanism promotion ↓", "primary_mechanism_promotion_rate"),
        ("Supported-mechanism promotion ↓", "supported_mechanism_promotion_rate"),
    ]
    rows: list[dict[str, Any]] = []
    for _, r in ratio_weighted.sort_values("ratio").iterrows():
        row: dict[str, Any] = {"Injection ratio (%)": float(r["ratio"])}
        for label, key in metrics:
            row[label] = fmt_pm(r[f"{key}_mean"], r[f"{key}_std"])
        rows.append(row)
    return pd.DataFrame(rows)


def write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    try:
        txt = df.to_markdown(index=False)
    except Exception:
        # tabulate may be unavailable; fall back to CSV-like Markdown block.
        txt = "```\n" + df.to_csv(index=False) + "```"
    path.write_text(txt + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    ap.add_argument("--baseline-clean", type=Path, default=BASELINE_CLEAN)
    ap.add_argument(
        "--expected-baseline-sha",
        default=EXPECTED_BASELINE_SHA256,
        help="Set empty string to skip SHA check.",
    )
    ap.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--subtypes", nargs="+", type=int, default=list(SUBTYPES))
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = ap.parse_args()
    if args.output_dir is None:
        args.output_dir = args.fei_root / (
            "_framework_validity_qc/14_expanded10_full_framework_fei_formal_aggregate_v1_0"
        )

    baseline_sha = sha256_file(args.baseline_clean)
    if args.expected_baseline_sha and baseline_sha != args.expected_baseline_sha:
        raise RuntimeError(
            "Pure baseline SHA mismatch.\n"
            f"expected={args.expected_baseline_sha}\n"
            f"actual={baseline_sha}\n"
            f"path={args.baseline_clean}"
        )

    clean = load_clean_baseline(args.baseline_clean)
    clean_rows = int(len(clean))
    clean_supported_rows = int(clean["_is_supported"].sum())

    rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    missing: list[str] = []

    for ratio in args.ratios:
        for seed in args.seeds:
            for subtype in args.subtypes:
                rd = run_dir(args.fei_root, ratio, seed, subtype)
                cmp_path = (
                    rd / "evaluation/expanded10_full_framework/"
                    "clean_supported_edge_comparison.parquet"
                )
                final_path = (
                    rd / "expanded10_full_audit/"
                    "05_final_integration/final_audited_edges.parquet"
                )
                labels_path = rd / "injection_edges_expanded10.parquet"
                metrics_json = (
                    rd / "evaluation/expanded10_full_framework/"
                    "full_framework_stability_metrics.json"
                )

                for p in (cmp_path, final_path, labels_path, metrics_json):
                    if not p.is_file():
                        missing.append(str(p))

                if any(not p.is_file() for p in (cmp_path, final_path, labels_path)):
                    continue

                clean_sub = clean.loc[
                    pd.to_numeric(clean["subtype"], errors="raise")
                    .astype(int).eq(int(subtype))
                ].copy()
                post = load_post_final(final_path, subtype)

                # Recompute clean-edge metrics from the raw clean/post final tables.
                clean_metrics = compute_clean_stability(clean_sub, post)

                injected_unique, inj_qc = load_injected_skeletons(
                    labels_path, subtype
                )
                promotion = compute_promotion(
                    clean_sub, post, injected_unique, inj_qc
                )

                firewall = validate_firewall(metrics_json)
                row = {
                    "ratio": float(ratio),
                    "seed": int(seed),
                    "subtype": int(subtype),
                    **clean_metrics,
                    **promotion,
                    **{f"firewall_{k}": v for k, v in firewall.items()},
                }
                rows.append(row)

                qc_rows.append({
                    "ratio": float(ratio),
                    "seed": int(seed),
                    "subtype": int(subtype),
                    "run_dir": str(rd),
                    "final_rows": int(len(post)),
                    "clean_supported_denominator":
                        int(clean_metrics["clean_supported_denominator"]),
                    "injected_method_edge_rows":
                        int(promotion["injected_method_edge_rows"]),
                    "injected_unique_skeleton_count":
                        int(promotion["injected_unique_skeleton_count"]),
                    "injected_novel_to_clean_skeleton_count":
                        int(promotion["injected_novel_to_clean_skeleton_count"]),
                    **firewall,
                })

    if missing:
        uniq = sorted(set(missing))
        raise RuntimeError(
            f"Missing {len(uniq)} required run artifacts. "
            f"First paths: {uniq[:8]}"
        )

    run_df = pd.DataFrame(rows).sort_values(
        ["ratio", "seed", "subtype"]
    ).reset_index(drop=True)

    expected_n = len(args.ratios) * len(args.seeds) * len(args.subtypes)
    if len(run_df) != expected_n:
        raise RuntimeError(
            f"Run-level rows={len(run_df)}, expected={expected_n}"
        )

    # Structural QC: exactly one row for every frozen combination.
    combos = run_df[["ratio", "seed", "subtype"]]
    if combos.duplicated().any():
        raise RuntimeError("Duplicate ratio/seed/subtype run rows.")

    expected_subtypes = set(map(int, args.subtypes))
    for (ratio, seed), g in run_df.groupby(["ratio", "seed"]):
        observed = set(map(int, g["subtype"].tolist()))
        if observed != expected_subtypes:
            raise RuntimeError(
                f"Incomplete subtype set ratio={ratio} seed={seed}: "
                f"observed={sorted(observed)} expected={sorted(expected_subtypes)}"
            )

    # For the frozen baseline every seed should aggregate to the same clean
    # supported denominator (1580 in the current BRCA pure baseline).
    seed_weighted_rows = [
        aggregate_weighted_seed(g)
        for _, g in run_df.groupby(["ratio", "seed"], sort=True)
    ]
    seed_weighted = pd.DataFrame(seed_weighted_rows).sort_values(
        ["ratio", "seed"]
    ).reset_index(drop=True)

    seed_macro_rows = [
        aggregate_macro_seed(g)
        for _, g in run_df.groupby(["ratio", "seed"], sort=True)
    ]
    seed_macro = pd.DataFrame(seed_macro_rows).sort_values(
        ["ratio", "seed"]
    ).reset_index(drop=True)

    expected_seed_rows = len(args.ratios) * len(args.seeds)
    if len(seed_weighted) != expected_seed_rows:
        raise RuntimeError(
            f"Seed-level weighted rows={len(seed_weighted)}, "
            f"expected={expected_seed_rows}"
        )

    # Main ratio statistics: n=5 seed-level values.
    ratio_weighted = ratio_mean_std(seed_weighted, ALL_RATE_METRICS)
    ratio_macro = ratio_mean_std(seed_macro, ALL_RATE_METRICS)

    # Supplement: subtype-specific behavior, n=5 seeds per ratio x subtype.
    ratio_subtype = subtype_mean_std(run_df, ALL_RATE_METRICS)

    # QC on firewall.
    qc_df = pd.DataFrame(qc_rows).sort_values(
        ["ratio", "seed", "subtype"]
    ).reset_index(drop=True)
    firewall_cols = [
        "metrics_json_present",
        "labels_joined_after_final_only",
        "reference_map_used_false",
        "n1_n1cf_used_false",
    ]
    firewall_pass = all(
        bool(qc_df[c].astype(bool).all()) for c in firewall_cols
    )

    # Confirm seed-level clean denominator is invariant within the same pure
    # baseline.  This is a useful guard against accidental baseline mixing.
    clean_den_values = sorted(
        pd.to_numeric(
            seed_weighted["clean_supported_denominator"], errors="raise"
        ).astype(int).unique().tolist()
    )
    if len(clean_den_values) != 1:
        raise RuntimeError(
            "Seed-level clean supported denominator is not invariant: "
            f"{clean_den_values}"
        )

    # Current pure baseline should have 1580 supported edges.  Do not hard-code
    # this as a generic requirement; compare against the loaded baseline itself.
    if clean_den_values[0] != clean_supported_rows:
        raise RuntimeError(
            "Seed-level clean supported denominator does not match loaded "
            f"baseline supported population: seed={clean_den_values[0]}, "
            f"baseline={clean_supported_rows}"
        )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Formal exports.
    write_csv(run_df, out / "01_run_level_metrics.csv")
    run_df.to_parquet(out / "01_run_level_metrics.parquet", index=False)

    write_csv(seed_weighted, out / "02_seed_level_weighted_metrics.csv")
    seed_weighted.to_parquet(
        out / "02_seed_level_weighted_metrics.parquet", index=False
    )

    write_csv(seed_macro, out / "03_seed_level_macro_metrics.csv")
    write_csv(ratio_weighted, out / "04_ratio_mean_std_weighted.csv")
    write_csv(ratio_macro, out / "05_ratio_mean_std_macro.csv")
    write_csv(ratio_subtype, out / "06_ratio_subtype_mean_std.csv")
    write_csv(qc_df, out / "07_run_qc.csv")

    main_table = paper_table(ratio_weighted)
    write_csv(main_table, out / "08_paper_main_table.csv")
    write_markdown_table(main_table, out / "08_paper_main_table.md")

    primary_metrics = [
        "baseline_supported_evidence_preservation",
        "semantic_group_stability",
        "exact_tier_stability",
        "primary_mechanism_promotion_rate",
    ]

    manifest = {
        "status": "PASSED" if firewall_pass else "FAILED_FIREWALL_QC",
        "protocol_id": "EXPANDED10_FEI_FORMAL_AGGREGATE_V1_0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "statistical_unit": (
            "SEED. Five BRCA subtypes are aggregated within each ratio x seed "
            "before mean±SD is computed across five seeds."
        ),
        "primary_subtype_aggregation": (
            "DENOMINATOR_WEIGHTED_MICRO_ACROSS_SUBTYPES_WITHIN_SEED"
        ),
        "sensitivity_subtype_aggregation": (
            "UNWEIGHTED_MACRO_ACROSS_SUBTYPES_WITHIN_SEED"
        ),
        "ratio_summary": "MEAN_AND_SAMPLE_SD_ACROSS_5_SEEDS",
        "run_units": int(len(run_df)),
        "seed_level_units": int(len(seed_weighted)),
        "ratios": list(map(float, args.ratios)),
        "seeds": list(map(int, args.seeds)),
        "subtypes": list(map(int, args.subtypes)),
        "clean_baseline_path": str(args.baseline_clean),
        "clean_baseline_sha256": baseline_sha,
        "clean_baseline_rows": clean_rows,
        "clean_supported_rows": clean_supported_rows,
        "primary_metrics": primary_metrics,
        "primary_promotion_definition": (
            "Unique injected skeletons absent from the clean integrated "
            "skeleton graph that become PRIMARY_MECHANISM_CANDIDATE after FEI."
        ),
        "promotion_missing_final_semantics": (
            "Injected skeleton absent from post-FEI final integration counts "
            "as not promoted."
        ),
        "descriptive_promotion_metrics_include_preexisting_clean_skeletons": True,
        "interpretation_boundary": (
            "Controlled post-candidate perturbation robustness; injected does "
            "not mean biologically proven false."
        ),
        "firewall": {
            "all_run_metrics_json_present": bool(
                qc_df["metrics_json_present"].astype(bool).all()
            ),
            "all_labels_joined_after_final_only": bool(
                qc_df["labels_joined_after_final_only"].astype(bool).all()
            ),
            "all_reference_map_used_false": bool(
                qc_df["reference_map_used_false"].astype(bool).all()
            ),
            "all_n1_n1cf_used_false": bool(
                qc_df["n1_n1cf_used_false"].astype(bool).all()
            ),
        },
        "outputs": {
            "run_level": str(out / "01_run_level_metrics.csv"),
            "seed_weighted": str(out / "02_seed_level_weighted_metrics.csv"),
            "seed_macro": str(out / "03_seed_level_macro_metrics.csv"),
            "ratio_weighted_mean_std": str(
                out / "04_ratio_mean_std_weighted.csv"
            ),
            "ratio_macro_mean_std": str(out / "05_ratio_mean_std_macro.csv"),
            "ratio_subtype_mean_std": str(
                out / "06_ratio_subtype_mean_std.csv"
            ),
            "qc": str(out / "07_run_qc.csv"),
            "paper_main_table": str(out / "08_paper_main_table.csv"),
        },
    }
    write_json(manifest, out / "run_manifest.json")

    if not firewall_pass:
        raise RuntimeError(
            "Formal aggregation computed, but firewall QC failed. "
            f"Inspect {out / '07_run_qc.csv'}"
        )

    summary_lines = [
        "# Expanded10 FEI Formal Aggregate v1.0",
        "",
        "## Status",
        "",
        "**PASS**",
        "",
        "## Frozen statistical design",
        "",
        f"- Run-level units: **{len(run_df)}** "
        f"({len(args.ratios)} ratios × {len(args.seeds)} seeds × "
        f"{len(args.subtypes)} subtypes)",
        f"- Seed-level units: **{len(seed_weighted)}**",
        "- Formal replicate/statistical unit: **random seed**",
        "- Within each ratio × seed: first aggregate all five BRCA subtypes",
        "- Primary within-seed aggregation: **edge-denominator weighted**",
        "- Ratio-level uncertainty: **mean ± sample SD across 5 seeds**",
        "- Subtype-macro aggregation is retained as a sensitivity analysis",
        "",
        "## Primary FEI metrics",
        "",
        "1. Baseline supported-evidence preservation ↑",
        "2. Semantic-group stability ↑",
        "3. Exact-tier stability ↑",
        "4. Primary-mechanism promotion ↓",
        "",
        "Primary-mechanism promotion is computed on unique injected skeletons "
        "that were absent from the clean integrated graph for that subtype. "
        "Injected skeletons missing from the post-FEI final graph count as "
        "not promoted.",
        "",
        "Supported-mechanism promotion and all-injected promotion rates are "
        "also exported as secondary/descriptive diagnostics.",
        "",
        "## Pure baseline",
        "",
        f"- Clean integrated skeleton rows: **{clean_rows}**",
        f"- Clean supported mechanism edges: **{clean_supported_rows}**",
        f"- SHA256: `{baseline_sha}`",
        "",
        "## Paper-facing main table",
        "",
    ]
    try:
        summary_lines.append(main_table.to_markdown(index=False))
    except Exception:
        summary_lines.extend(["```", main_table.to_csv(index=False).strip(), "```"])

    summary_lines.extend([
        "",
        "## Interpretation firewall",
        "",
        "- Reference Map: **not used**",
        "- N1 / N1-CF: **not used**",
        "- Injection labels: **evaluation-only, after final integration**",
        "- Injected means controlled perturbation, not certified biological falsehood",
        "",
        "## Key outputs",
        "",
        "- `01_run_level_metrics.csv`: 75 ratio × seed × subtype units",
        "- `02_seed_level_weighted_metrics.csv`: 15 formal seed-level units",
        "- `03_seed_level_macro_metrics.csv`: 15 subtype-macro sensitivity units",
        "- `04_ratio_mean_std_weighted.csv`: formal ratio-level mean ± SD",
        "- `05_ratio_mean_std_macro.csv`: macro sensitivity mean ± SD",
        "- `06_ratio_subtype_mean_std.csv`: subtype-specific mean ± SD over seeds",
        "- `08_paper_main_table.csv`: paper-facing compact table",
        "",
    ])
    (out / "summary.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("[PASS] Expanded10 FEI formal aggregate")
    print(f"[OUT] {out}")
    print(f"[RUN LEVEL] {len(run_df)}")
    print(f"[SEED LEVEL] {len(seed_weighted)}")
    print(f"[CLEAN SUPPORTED DENOMINATOR / SEED] {clean_den_values[0]}")
    print("[PAPER MAIN TABLE]")
    print(main_table.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
