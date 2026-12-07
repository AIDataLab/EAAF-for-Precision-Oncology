#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Optional

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_FEI_FROZEN_POLICY_V2_REASSESSMENT_V1_0"

ROOT_DEFAULT = project_root()

STEP260_DEFAULT = (
    ROOT_DEFAULT
    / "runs"
    / "multicancer_fei"
    / "260_fei_final_integration_v1_0"
)

PRIOR_STEP270_DEFAULT = (
    ROOT_DEFAULT
    / "runs"
    / "multicancer_fei"
    / "270_fei_evaluation_v1_2"
)

OUTPUT_DEFAULT = (
    ROOT_DEFAULT
    / "runs"
    / "multicancer_fei"
    / "270b_fei_policy_v2_reassessment_v1_0"
)

FROZEN_POLICY_DEFAULT = (
    ROOT_DEFAULT
    / "runs"
    / "BRCA_results"
    / "validation"
    / "synthetic_ground_truth"
    / "runs"
    / "SGT_DREAM4_FULL_seed20260811"
    / "00_protocol"
    / "policy_v2_frozen"
    / "54_run_sgt_evidence_policy_v2.py"
)

FROZEN_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)

DATASETS = ["GBM", "LGG", "OV"]
RATIOS = [5, 10, 20]
SEEDS = [20260729, 20260730, 20260731, 20260801, 20260802]
EXPECTED_SUBTYPE_COUNT = {"GBM": 5, "LGG": 3, "OV": 4}
EXPECTED_RUNS = 180

EXPECTED_METHODS = [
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

V2_PRIMARY = {
    "A_MULTILAYER_STRONG",
    "B_MULTILAYER_SUPPORTED",
}
V2_SECONDARY = {
    "C_EXTERNAL_SUPPORTED_SECONDARY",
}
V2_SUPPORTED = V2_PRIMARY | V2_SECONDARY
V2_NONSUPPORTED = {
    "D_COMPUTATIONAL_DISCOVERY_ONLY",
    "E_BROAD_EXTERNAL_REVIEW",
    "F_INSUFFICIENT_EVIDENCE",
    # Historical defensive alias. Frozen classifier normally emits the
    # _EVIDENCE spelling.
    "F_INSUFFICIENT",
}
V2_ALL_TIERS = V2_SUPPORTED | V2_NONSUPPORTED

POLICY_REQUIRED_FIELDS = {
    "supporting_methods",
    "positive_native_method_count",
    "local_topology_status",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "any_external_support",
    "direction_status",
}

HEADLINE_METRICS = [
    "primary_mechanism_promotion_rate",
    "baseline_supported_evidence_preservation_rate",
    "semantic_group_stability_rate",
    "exact_tier_stability_rate",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def safe_rate(n: int | float, d: int | float) -> float:
    if d is None or float(d) <= 0:
        return float("nan")
    return float(n) / float(d)


def sample_sd(values: pd.Series) -> float:
    x = pd.to_numeric(values, errors="coerce").dropna()
    if len(x) < 2:
        return float("nan")
    return float(x.std(ddof=1))


def fmt_pct(mean: float, sd: float) -> str:
    if pd.isna(mean):
        return "N/A"
    if pd.isna(sd):
        return f"{100.0 * float(mean):.2f}%"
    return f"{100.0 * float(mean):.2f}% ± {100.0 * float(sd):.2f}%"


def wilson95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = float(k) / float(n)
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / den
    )
    return max(0.0, center - half), min(1.0, center + half)


def skeleton_key(a: Any, b: Any) -> str:
    x = str(a).strip().upper()
    y = str(b).strip().upper()
    if not x or not y or x in {"NAN", "NONE"} or y in {"NAN", "NONE"}:
        raise ValueError(f"Invalid skeleton endpoints: {a!r}, {b!r}")
    if x == y:
        raise ValueError(f"Self skeleton is invalid: {x}")
    x, y = sorted([x, y])
    return x + "__PAIR__" + y


def parse_skeleton_key(value: Any) -> str:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        raise ValueError(f"Invalid skeleton key: {value!r}")
    # Preserve BRCA separator semantics while normalizing endpoint case/order.
    upper = text.upper()
    if "__PAIR__" not in upper:
        raise ValueError(f"Cannot parse skeleton key: {value!r}")
    a, b = upper.split("__PAIR__", 1)
    return skeleton_key(a, b)


def add_skeleton_key(
    df: pd.DataFrame,
    *,
    output_col: str = "_skeleton_key_v2",
) -> pd.DataFrame:
    out = df.copy()

    pair_candidates = [
        ("skeleton_gene_a", "skeleton_gene_b"),
        ("gene_a", "gene_b"),
        ("injected_gene_a", "injected_gene_b"),
        ("source", "target"),
        ("regulator", "target"),
    ]
    for a_col, b_col in pair_candidates:
        if {a_col, b_col} <= set(out.columns):
            out[output_col] = [
                skeleton_key(a, b)
                for a, b in zip(out[a_col], out[b_col])
            ]
            return out

    for key_col in (
        "skeleton_edge_key",
        "replaced_skeleton_edge_key",
        "removed_skeleton_edge_key",
    ):
        if key_col in out.columns:
            out[output_col] = [
                parse_skeleton_key(v) for v in out[key_col]
            ]
            return out

    raise KeyError(
        "Cannot identify skeleton endpoints. Columns="
        + ",".join(map(str, out.columns))
    )


def load_frozen_policy(
    path: Path,
    expected_sha: str,
):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            "Frozen BRCA Policy-v2 script not found:\n"
            f"{path}\n"
            "Do NOT substitute a different policy file. Restore/use the frozen "
            "BRCA policy asset or explicitly pass --frozen-policy-script."
        )

    actual = sha256_file(path)
    if actual != expected_sha:
        raise RuntimeError(
            "Frozen Policy-v2 SHA mismatch.\n"
            f"Expected: {expected_sha}\n"
            f"Actual:   {actual}\n"
            f"Path:     {path}\n"
            "Refusing to continue because FEI headline comparability with BRCA "
            "depends on the exact frozen policy."
        )

    spec = importlib.util.spec_from_file_location(
        "frozen_braca_policy_v2",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen policy: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "classify"):
        raise RuntimeError("Frozen Policy-v2 has no classify(row) function.")

    return module, actual


def classify_policy_v2(
    table: pd.DataFrame,
    policy_module,
    *,
    identity_scope: str,
) -> pd.DataFrame:
    """
    Apply frozen Policy-v2 without reading any FEI labels.

    identity_scope:
      'dataset_baseline' -> duplicate identity checked on subtype+skeleton
      'single_run'       -> duplicate identity checked on skeleton
    """
    missing = sorted(POLICY_REQUIRED_FIELDS.difference(table.columns))
    if missing:
        raise KeyError(
            "Missing frozen Policy-v2 input fields: "
            + ", ".join(missing)
        )

    # Prevent accidental reuse of stale policy-v2 outputs.
    stale = [
        c for c in table.columns
        if c.endswith("_v2")
        and c in {
            "integration_tier_v2",
            "integration_status_v2",
            "mechanism_use_recommendation_v2",
            "computational_corroboration_v2",
        }
    ]
    if stale:
        raise RuntimeError(
            "Input biological evidence already contains Policy-v2 output "
            f"columns {stale}; refusing ambiguous reclassification."
        )

    base = add_skeleton_key(table)
    classified = pd.DataFrame(
        [policy_module.classify(row) for _, row in base.iterrows()]
    )
    out = pd.concat(
        [
            base.reset_index(drop=True),
            classified.reset_index(drop=True),
        ],
        axis=1,
    )

    required_outputs = {
        "integration_tier_v2",
        "integration_status_v2",
        "mechanism_use_recommendation_v2",
        "computational_corroboration_v2",
        "supporting_method_count_v2",
        "qualified_external_component_v2",
        "qualified_multi_source_component_v2",
    }
    missing_outputs = sorted(required_outputs.difference(out.columns))
    if missing_outputs:
        raise RuntimeError(
            "Frozen Policy-v2 classify(row) did not produce expected fields: "
            + ", ".join(missing_outputs)
        )

    observed_tiers = set(
        out["integration_tier_v2"].dropna().astype(str).unique()
    )
    invalid = sorted(observed_tiers - V2_ALL_TIERS)
    if invalid:
        raise RuntimeError(
            f"Unexpected Policy-v2 tier(s): {invalid}"
        )

    if "subtype" not in out.columns:
        raise KeyError("Biological evidence lacks subtype column.")
    out["subtype"] = pd.to_numeric(
        out["subtype"], errors="raise"
    ).astype(int)

    if identity_scope == "dataset_baseline":
        dup = out.duplicated(
            ["subtype", "_skeleton_key_v2"],
            keep=False,
        )
    elif identity_scope == "single_run":
        dup = out["_skeleton_key_v2"].duplicated(keep=False)
    else:
        raise ValueError(f"Unknown identity_scope={identity_scope}")

    if dup.any():
        cols = ["subtype", "_skeleton_key_v2"]
        preview = out.loc[dup, cols].head(30).to_dict("records")
        raise RuntimeError(
            f"Duplicate Policy-v2 skeleton identity ({identity_scope}); "
            f"examples={preview}"
        )

    return out


def semantic_group_v2(tier: Any) -> str:
    s = str(tier)
    if s in V2_PRIMARY:
        return "PRIMARY_A_B"
    if s in V2_SECONDARY:
        return "SECONDARY_C"
    if s in V2_NONSUPPORTED:
        return "NONSUPPORTED_D_E_F"
    if s == "NOT_PRESENT_AFTER_CONTAMINATION":
        return s
    return "OTHER"


def resolve_clean_biological_evidence(
    root: Path,
    dataset: str,
) -> tuple[Path, dict[str, Any]]:
    clean_root = root / "runs" / f"{dataset}_results_expanded_v1"
    direct = clean_root / "04_biological_validation" / "biological_evidence.parquet"

    candidates: list[Path] = []
    if direct.is_file():
        candidates.append(direct.resolve())

    if clean_root.is_dir():
        for p in clean_root.rglob("biological_evidence.parquet"):
            low = str(p).replace("\\", "/").lower()
            if any(
                token in low
                for token in (
                    "/validation/false_edge_injection/",
                    "/multicancer_fei/",
                    "/benchmark",
                    "/synthetic",
                    "/n1/",
                    "/n1_",
                    "/n1-",
                )
            ):
                continue
            rp = p.resolve()
            if rp not in candidates:
                candidates.append(rp)

    if not candidates:
        raise RuntimeError(
            f"{dataset}: cannot resolve CLEAN biological_evidence.parquet"
        )

    if direct.is_file():
        chosen = direct.resolve()
    elif len(candidates) == 1:
        chosen = candidates[0]
    else:
        raise RuntimeError(
            f"{dataset}: ambiguous CLEAN biological evidence candidates="
            f"{list(map(str, candidates))}"
        )

    manifest_candidates = [
        chosen.parent / "run_manifest.json",
        clean_root / "04_biological_validation" / "run_manifest.json",
    ]
    manifest_meta = None
    for mp in manifest_candidates:
        if not mp.is_file():
            continue
        try:
            m = read_json(mp)
        except Exception:
            continue
        manifest_meta = {
            "path": str(mp.resolve()),
            "sha256": sha256_file(mp),
            "status": m.get("status"),
        }
        break

    return chosen, {
        "path": str(chosen),
        "sha256": sha256_file(chosen),
        "manifest": manifest_meta,
    }


def load_step260_run_contract(
    step260_dir: Path,
    datasets: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest_path = step260_dir / "run_manifest.json"
    status_path = (
        step260_dir
        / "fei_final_integration_execution_status.csv"
    )
    for p in (manifest_path, status_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    manifest = read_json(manifest_path)
    if manifest.get("status") != "PASS":
        raise RuntimeError(
            f"Step260 global manifest is not PASS: {manifest.get('status')}"
        )

    status = pd.read_csv(status_path)
    required = {"dataset", "subtype", "ratio", "seed", "run_dir", "status"}
    missing = sorted(required.difference(status.columns))
    if missing:
        raise RuntimeError(
            f"Step260 execution status missing columns: {missing}"
        )

    status = status[
        status["dataset"].astype(str).isin(datasets)
    ].copy()

    pass_like = {"PASSED", "SKIPPED_COMPLETE"}
    bad = status[
        ~status["status"].astype(str).isin(pass_like)
    ]
    if not bad.empty:
        raise RuntimeError(
            "Step260 contains incomplete selected runs: "
            + bad.head(20).to_json(orient="records")
        )

    status["dataset"] = status["dataset"].astype(str)
    status["subtype"] = pd.to_numeric(
        status["subtype"], errors="raise"
    ).astype(int)
    status["ratio"] = pd.to_numeric(
        status["ratio"], errors="raise"
    ).astype(float)
    status["seed"] = pd.to_numeric(
        status["seed"], errors="raise"
    ).astype(int)

    dup = status.duplicated(
        ["dataset", "subtype", "ratio", "seed"],
        keep=False,
    )
    if dup.any():
        raise RuntimeError(
            "Duplicate run keys in Step260 execution status."
        )

    status = status.sort_values(
        ["dataset", "subtype", "ratio", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)

    expected = sum(
        EXPECTED_SUBTYPE_COUNT[ds] * len(RATIOS) * len(SEEDS)
        for ds in datasets
    )
    if len(status) != expected:
        raise RuntimeError(
            f"Expected {expected} Step260 runs for {datasets}; "
            f"got {len(status)}"
        )

    for ds in datasets:
        subtypes = sorted(
            status.loc[
                status["dataset"].eq(ds),
                "subtype",
            ].unique().tolist()
        )
        if len(subtypes) != EXPECTED_SUBTYPE_COUNT[ds]:
            raise RuntimeError(
                f"{ds}: expected {EXPECTED_SUBTYPE_COUNT[ds]} subtypes, "
                f"got {subtypes}"
            )

        ratios = sorted(
            status.loc[
                status["dataset"].eq(ds),
                "ratio",
            ].unique().tolist()
        )
        if ratios != [float(x) for x in RATIOS]:
            raise RuntimeError(
                f"{ds}: ratio roster mismatch {ratios}"
            )

        seeds = sorted(
            status.loc[
                status["dataset"].eq(ds),
                "seed",
            ].unique().tolist()
        )
        if seeds != SEEDS:
            raise RuntimeError(
                f"{ds}: seed roster mismatch {seeds}"
            )

    meta = {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "status_path": str(status_path.resolve()),
        "status_sha256": sha256_file(status_path),
        "runs": int(len(status)),
    }
    return status, meta


def verify_upstream_run(
    run_dir: Path,
    *,
    dataset: str,
    subtype: int,
    ratio: int,
    seed: int,
) -> dict[str, Any]:
    """
    Verify the frozen upstream run. Step260 is used only as provenance/QC.
    Its Stage19 tiers are NOT used for Policy-v2 headline metrics.
    """
    step260_manifest_path = run_dir / "05_final_integration" / "run_manifest.json"
    bio_path = (
        run_dir
        / "04_biological_validation"
        / "biological_evidence.parquet"
    )
    bio_manifest_path = (
        run_dir
        / "04_biological_validation"
        / "run_manifest.json"
    )

    for p in (step260_manifest_path, bio_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    m260 = read_json(step260_manifest_path)
    if m260.get("status") != "FINAL_MULTI_LAYER_INTEGRATION_PASS":
        raise RuntimeError(
            f"{run_dir}: Step260 run status is not PASS: "
            f"{m260.get('status')}"
        )

    if str(m260.get("dataset")).upper() != dataset.upper():
        raise RuntimeError(f"{run_dir}: Step260 dataset mismatch")
    if int(m260.get("subtype")) != subtype:
        raise RuntimeError(f"{run_dir}: Step260 subtype mismatch")
    if int(round(float(m260.get("ratio")))) != ratio:
        raise RuntimeError(f"{run_dir}: Step260 ratio mismatch")
    if int(m260.get("seed")) != seed:
        raise RuntimeError(f"{run_dir}: Step260 seed mismatch")

    fw = m260.get("evidence_firewall") or {}
    for key in (
        "reference_evidence_map_read",
        "benchmark_labels_read",
        "n1_n1cf_read",
        "fei_labels_read",
        "synthetic_truth_read",
    ):
        if key in fw and fw.get(key) is not False:
            raise RuntimeError(
                f"{run_dir}: upstream Step260 firewall violation: "
                f"{key}={fw.get(key)}"
            )

    bio_manifest_meta = None
    if bio_manifest_path.is_file():
        try:
            mb = read_json(bio_manifest_path)
            bio_manifest_meta = {
                "path": str(bio_manifest_path.resolve()),
                "sha256": sha256_file(bio_manifest_path),
                "status": mb.get("status"),
            }
            if (
                mb.get("status") is not None
                and mb.get("status")
                != "EXTERNAL_BIOLOGICAL_VALIDATION_PASS"
            ):
                raise RuntimeError(
                    f"{run_dir}: Step250 biological validation status is "
                    f"{mb.get('status')!r}, not "
                    "EXTERNAL_BIOLOGICAL_VALIDATION_PASS"
                )
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid biological validation manifest: {bio_manifest_path}"
            ) from exc

    return {
        "biological_evidence_path": str(bio_path.resolve()),
        "biological_evidence_sha256": sha256_file(bio_path),
        "step260_manifest_path": str(step260_manifest_path.resolve()),
        "step260_manifest_sha256": sha256_file(step260_manifest_path),
        "step250_manifest": bio_manifest_meta,
    }


def detect_method_from_filename(path: Path) -> str:
    stem = path.stem.lower()
    matches = [m for m in EXPECTED_METHODS if m in stem]
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(
        f"Cannot uniquely infer method from labeled candidate filename: {path}"
    )


def truthy_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return (
        s.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "t", "yes", "y"})
    )


def validate_label_metadata(
    labels: pd.DataFrame,
    *,
    dataset: str,
    subtype: int,
    ratio: int,
    seed: int,
) -> pd.DataFrame:
    out = labels.copy()

    if "dataset" in out.columns:
        observed = sorted(
            out["dataset"].dropna().astype(str).str.upper().unique().tolist()
        )
        if observed and observed != [dataset.upper()]:
            raise RuntimeError(
                f"Injection-label dataset mismatch: {observed} vs {dataset}"
            )

    if "subtype" in out.columns:
        vals = pd.to_numeric(out["subtype"], errors="raise").astype(int)
        observed = sorted(vals.unique().tolist())
        if observed and observed != [subtype]:
            # If a file unexpectedly contains multiple subtypes, filter only
            # if the requested subtype exists; otherwise fail.
            if subtype in observed:
                out = out.loc[vals.eq(subtype)].copy()
            else:
                raise RuntimeError(
                    f"Injection-label subtype mismatch: {observed} vs {subtype}"
                )

    for col in ("ratio", "ratio_percent", "injection_ratio"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce").dropna().astype(float)
            if len(vals) and not np.allclose(
                vals.to_numpy(), float(ratio), rtol=0.0, atol=1e-12
            ):
                raise RuntimeError(
                    f"Injection-label ratio mismatch in {col}: "
                    f"{sorted(set(vals.tolist()))} vs {ratio}"
                )

    for col in ("seed", "random_seed"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce").dropna().astype(int)
            # Some candidate files may preserve method-native random_seed; only
            # enforce when there is a single constant value equal to FEI seed OR
            # when the field is explicitly named 'seed'.
            if col == "seed" and len(vals):
                if sorted(vals.unique().tolist()) != [seed]:
                    raise RuntimeError(
                        f"Injection-label seed mismatch: "
                        f"{sorted(vals.unique().tolist())} vs {seed}"
                    )

    if out.empty:
        raise RuntimeError("Injection label table is empty after metadata QC.")

    return out


def resolve_injection_labels(
    run_dir: Path,
    *,
    dataset: str,
    subtype: int,
    ratio: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Resolve RAW injected relation records.

    No deduplication is performed because the frozen BRCA primary-promotion
    denominator is ALL injected relation records, not unique skeletons.
    """
    direct_candidates = [
        run_dir / "injection_edges.parquet",
        run_dir / "evaluation_labels" / "injection_edges.parquet",
        run_dir / "plan" / "injection_edges.parquet",
    ]

    for p in direct_candidates:
        if not p.is_file():
            continue
        labels = pd.read_parquet(p).copy()
        labels = validate_label_metadata(
            labels,
            dataset=dataset,
            subtype=subtype,
            ratio=ratio,
            seed=seed,
        )
        labels = add_skeleton_key(labels)
        if "method" not in labels.columns:
            raise RuntimeError(f"{p}: injection labels lack method column")
        labels["method"] = labels["method"].astype(str).str.lower()

        return labels, {
            "mode": "INJECTION_EDGES_PARQUET",
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
            "rows": int(len(labels)),
        }

    # Multi-cancer FEI fallback: reconstruct evaluation-only labels from the
    # labeled candidate contracts. This mirrors the already validated Step270
    # label resolver, but DOES NOT deduplicate relation records.
    labeled_dir = run_dir / "candidate_tables_labeled"
    files = sorted(labeled_dir.glob("*.parquet")) if labeled_dir.is_dir() else []

    chunks: list[pd.DataFrame] = []
    used: list[dict[str, Any]] = []

    for p in files:
        table = pd.read_parquet(p).copy()
        if "is_injected" not in table.columns:
            continue

        mask = truthy_series(table["is_injected"])
        table = table.loc[mask].copy()
        if table.empty:
            continue

        table = validate_label_metadata(
            table,
            dataset=dataset,
            subtype=subtype,
            ratio=ratio,
            seed=seed,
        )

        if "method" not in table.columns:
            table["method"] = detect_method_from_filename(p)

        table["method"] = table["method"].astype(str).str.lower()
        table = add_skeleton_key(table)

        chunks.append(table)
        used.append({
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
            "rows": int(len(table)),
        })

    if not chunks:
        raise RuntimeError(
            f"{run_dir}: cannot resolve injected relation records from "
            "injection_edges.parquet or candidate_tables_labeled/"
        )

    labels = pd.concat(chunks, ignore_index=True, sort=False)
    if labels.empty:
        raise RuntimeError(f"{run_dir}: resolved zero injected relation records")

    return labels, {
        "mode": "LABELED_CANDIDATE_FALLBACK",
        "files": used,
        "rows": int(len(labels)),
    }


def resolve_touched_baseline_skeletons(
    run_dir: Path,
    labels: pd.DataFrame,
) -> tuple[set[str], dict[str, Any]]:
    """
    Identify CLEAN baseline skeletons directly replaced by the FEI design.

    These skeletons are excluded from retention/stability denominators, exactly
    as in the frozen BRCA Policy-v2 clean-retention evaluation.
    """
    candidates = [
        run_dir / "replacement_map.parquet",
        run_dir / "evaluation_labels" / "replacement_map.parquet",
        run_dir / "plan" / "replacement_map.parquet",
    ]

    for p in candidates:
        if not p.is_file():
            continue

        rep = pd.read_parquet(p).copy()
        touched: set[str] = set()

        if {"removed_gene_a", "removed_gene_b"} <= set(rep.columns):
            touched.update(
                skeleton_key(a, b)
                for a, b in zip(
                    rep["removed_gene_a"],
                    rep["removed_gene_b"],
                )
            )

        for col in (
            "removed_skeleton_edge_key",
            "replaced_skeleton_edge_key",
        ):
            if col not in rep.columns:
                continue
            for value in rep[col].dropna().tolist():
                text = str(value).strip()
                if not text or text.lower() in {"nan", "none"}:
                    continue
                touched.add(parse_skeleton_key(text))

        if not touched:
            raise RuntimeError(
                f"{p}: replacement map found but no touched baseline "
                "skeleton could be resolved."
            )

        return touched, {
            "mode": "REPLACEMENT_MAP",
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
            "rows": int(len(rep)),
            "unique_touched_skeletons": int(len(touched)),
        }

    # Provenance-preserving fallback used by the validated multi-cancer FEI
    # planner: the injected rows can carry the exact baseline skeleton identity
    # they replaced.
    if "replaced_skeleton_edge_key" in labels.columns:
        touched = set()
        for value in labels["replaced_skeleton_edge_key"].dropna().tolist():
            text = str(value).strip()
            if not text or text.lower() in {"nan", "none"}:
                continue
            touched.add(parse_skeleton_key(text))
        if touched:
            return touched, {
                "mode": "INJECTION_LABEL_REPLACED_SKELETON_FALLBACK",
                "unique_touched_skeletons": int(len(touched)),
            }

    raise RuntimeError(
        f"{run_dir}: cannot resolve directly replaced baseline skeletons; "
        "retention denominator cannot be defined safely."
    )


def join_injected_records_to_policy(
    labels: pd.DataFrame,
    contaminated_v2: pd.DataFrame,
) -> pd.DataFrame:
    policy_cols = [
        "_skeleton_key_v2",
        "integration_tier_v2",
        "integration_status_v2",
        "mechanism_use_recommendation_v2",
        "computational_corroboration_v2",
        "supporting_method_count_v2",
        "qualified_external_component_v2",
        "qualified_multi_source_component_v2",
    ]

    right = contaminated_v2[policy_cols].copy()

    inj = labels.merge(
        right,
        on="_skeleton_key_v2",
        how="left",
        validate="many_to_one",
        suffixes=("_injection", "_evidence"),
    )

    missing = inj["integration_tier_v2"].isna()
    if missing.any():
        examples = (
            inj.loc[
                missing,
                ["method", "_skeleton_key_v2"],
            ]
            .head(30)
            .to_dict("records")
        )
        raise RuntimeError(
            "Injected relation records failed to join to Policy-v2 classified "
            f"contaminated biological evidence; missing={int(missing.sum())}; "
            f"examples={examples}"
        )

    tier = inj["integration_tier_v2"].astype(str)
    inj["v2_primary_promotion"] = tier.isin(V2_PRIMARY)
    inj["v2_secondary_promotion"] = tier.isin(V2_SECONDARY)
    inj["v2_supported_promotion"] = tier.isin(V2_SUPPORTED)

    return inj


def evaluate_clean_retention(
    *,
    baseline_v2: pd.DataFrame,
    contaminated_v2: pd.DataFrame,
    touched: set[str],
    subtype: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    base_sub = baseline_v2[
        baseline_v2["subtype"].eq(subtype)
    ].copy()
    if base_sub.empty:
        raise RuntimeError(f"Clean baseline subtype {subtype} is empty")

    clean = base_sub[
        ~base_sub["_skeleton_key_v2"].isin(touched)
    ].copy()

    right = contaminated_v2[
        [
            "_skeleton_key_v2",
            "integration_tier_v2",
            "computational_corroboration_v2",
            "supporting_method_count_v2",
            "qualified_external_component_v2",
            "qualified_multi_source_component_v2",
        ]
    ].rename(
        columns={
            "integration_tier_v2": "contaminated_tier_v2",
            "computational_corroboration_v2":
                "contaminated_computational_corroboration_v2",
            "supporting_method_count_v2":
                "contaminated_supporting_method_count_v2",
            "qualified_external_component_v2":
                "contaminated_qualified_external_component_v2",
            "qualified_multi_source_component_v2":
                "contaminated_qualified_multi_source_component_v2",
        }
    )

    compare = clean.merge(
        right,
        on="_skeleton_key_v2",
        how="left",
        validate="one_to_one",
    )

    compare["baseline_tier_v2"] = (
        compare["integration_tier_v2"].astype(str)
    )
    compare["contaminated_tier_v2"] = (
        compare["contaminated_tier_v2"]
        .fillna("NOT_PRESENT_AFTER_CONTAMINATION")
        .astype(str)
    )

    compare["baseline_semantic_group_v2"] = (
        compare["baseline_tier_v2"].map(semantic_group_v2)
    )
    compare["contaminated_semantic_group_v2"] = (
        compare["contaminated_tier_v2"].map(semantic_group_v2)
    )

    compare["present_after_contamination"] = (
        compare["contaminated_tier_v2"]
        != "NOT_PRESENT_AFTER_CONTAMINATION"
    )

    compare["baseline_primary"] = (
        compare["baseline_tier_v2"].isin(V2_PRIMARY)
    )
    compare["baseline_supported"] = (
        compare["baseline_tier_v2"].isin(V2_SUPPORTED)
    )
    compare["post_primary"] = (
        compare["contaminated_tier_v2"].isin(V2_PRIMARY)
    )
    compare["post_supported"] = (
        compare["contaminated_tier_v2"].isin(V2_SUPPORTED)
    )

    compare["primary_retained"] = (
        compare["baseline_primary"]
        & compare["post_primary"]
    )
    compare["supported_retained"] = (
        compare["baseline_supported"]
        & compare["post_supported"]
    )
    compare["semantic_group_stable"] = (
        compare["baseline_supported"]
        & compare["baseline_semantic_group_v2"].eq(
            compare["contaminated_semantic_group_v2"]
        )
    )
    compare["exact_tier_stable"] = (
        compare["baseline_supported"]
        & compare["baseline_tier_v2"].eq(
            compare["contaminated_tier_v2"]
        )
    )

    compare["primary_to_secondary"] = (
        compare["baseline_primary"]
        & compare["contaminated_tier_v2"].isin(V2_SECONDARY)
    )
    compare["primary_to_nonsupported_or_missing"] = (
        compare["baseline_primary"]
        & ~compare["contaminated_tier_v2"].isin(
            V2_PRIMARY | V2_SECONDARY
        )
    )
    compare["secondary_to_primary"] = (
        compare["baseline_tier_v2"].isin(V2_SECONDARY)
        & compare["post_primary"]
    )

    bp = int(compare["baseline_primary"].sum())
    bpr = int(compare["primary_retained"].sum())
    bs = int(compare["baseline_supported"].sum())
    bsr = int(compare["supported_retained"].sum())
    semantic = int(compare["semantic_group_stable"].sum())
    exact = int(compare["exact_tier_stable"].sum())

    row = {
        "directly_replaced_skeletons_excluded": int(len(touched)),
        "clean_baseline_skeletons_after_exclusion": int(len(compare)),
        "baseline_primary_clean_count": bp,
        "primary_retained_count": bpr,
        "primary_retention_rate": safe_rate(bpr, bp),
        "baseline_supported_clean_count": bs,
        "supported_retained_count": bsr,
        "supported_retention_rate": safe_rate(bsr, bs),
        "supported_semantic_group_stable_count": semantic,
        "supported_semantic_group_stability_rate": safe_rate(semantic, bs),
        "supported_exact_tier_stable_count": exact,
        "supported_exact_tier_stability_rate": safe_rate(exact, bs),
        "supported_presence_count": int(
            (
                compare["baseline_supported"]
                & compare["present_after_contamination"]
            ).sum()
        ),
        "supported_presence_rate": safe_rate(
            int(
                (
                    compare["baseline_supported"]
                    & compare["present_after_contamination"]
                ).sum()
            ),
            bs,
        ),
        "primary_to_secondary_count": int(
            compare["primary_to_secondary"].sum()
        ),
        "primary_to_nonsupported_or_missing_count": int(
            compare["primary_to_nonsupported_or_missing"].sum()
        ),
        "secondary_to_primary_count": int(
            compare["secondary_to_primary"].sum()
        ),
    }

    return compare, row


def prior_step270_count_lookup(
    prior_dir: Path,
) -> tuple[Optional[dict[tuple[str, int, int, int], int]], Optional[dict[str, Any]]]:
    path = prior_dir / "01_run_level_metrics.csv"
    if not path.is_file():
        return None, None

    df = pd.read_csv(path)
    required = {
        "dataset",
        "subtype",
        "ratio_percent",
        "seed",
        "injected_record_count",
    }
    if not required <= set(df.columns):
        return None, {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "used": False,
            "reason": "REQUIRED_COLUMNS_MISSING",
        }

    lookup: dict[tuple[str, int, int, int], int] = {}
    for _, r in df.iterrows():
        key = (
            str(r["dataset"]),
            int(r["subtype"]),
            int(round(float(r["ratio_percent"]))),
            int(r["seed"]),
        )
        if key in lookup:
            raise RuntimeError(
                f"Duplicate prior Step270 denominator key: {key}"
            )
        lookup[key] = int(r["injected_record_count"])

    return lookup, {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "used": True,
        "purpose": (
            "QC_ONLY_COMPARE_RAW_INJECTED_RECORD_DENOMINATOR; "
            "NO_PRIOR_STEP270_METRIC_IS_REUSED"
        ),
    }


def seed_level_metrics(run_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (dataset, ratio, seed), g in run_df.groupby(
        ["dataset", "ratio_percent", "seed"],
        sort=True,
    ):
        injected = int(g["injected_records"].sum())
        primary_promoted = int(g["v2_primary_promotion_count"].sum())
        secondary_promoted = int(g["v2_secondary_promotion_count"].sum())
        supported_promoted = int(g["v2_supported_promotion_count"].sum())

        bp = int(g["baseline_primary_clean_count"].sum())
        bpr = int(g["primary_retained_count"].sum())

        bs = int(g["baseline_supported_clean_count"].sum())
        bsr = int(g["supported_retained_count"].sum())
        semantic = int(g["supported_semantic_group_stable_count"].sum())
        exact = int(g["supported_exact_tier_stable_count"].sum())

        row = {
            "dataset": dataset,
            "ratio_percent": int(ratio),
            "seed": int(seed),
            "subtype_count": int(g["subtype"].nunique()),

            "injected_records": injected,
            "v2_primary_promotion_count": primary_promoted,
            "v2_secondary_promotion_count": secondary_promoted,
            "v2_supported_promotion_count": supported_promoted,

            "primary_mechanism_promotion_rate":
                safe_rate(primary_promoted, injected),
            "secondary_mechanism_promotion_rate":
                safe_rate(secondary_promoted, injected),
            "supported_mechanism_promotion_rate":
                safe_rate(supported_promoted, injected),

            "baseline_primary_clean_count": bp,
            "primary_retained_count": bpr,
            "baseline_supported_evidence_preservation_rate":
                safe_rate(bpr, bp),

            "baseline_supported_clean_count": bs,
            "supported_retained_count": bsr,
            "supported_retention_rate": safe_rate(bsr, bs),

            "supported_semantic_group_stable_count": semantic,
            "semantic_group_stability_rate": safe_rate(semantic, bs),

            "supported_exact_tier_stable_count": exact,
            "exact_tier_stability_rate": safe_rate(exact, bs),

            "strict_novel_injected_records": int(
                g["strict_novel_injected_records"].sum()
            ),
            "strict_novel_v2_primary_count": int(
                g["strict_novel_v2_primary_count"].sum()
            ),
        }
        row["strict_novel_primary_promotion_rate"] = safe_rate(
            row["strict_novel_v2_primary_count"],
            row["strict_novel_injected_records"],
        )

        expected_subtypes = EXPECTED_SUBTYPE_COUNT[str(dataset)]
        if row["subtype_count"] != expected_subtypes:
            raise RuntimeError(
                f"{dataset}/r{ratio}/seed{seed}: expected "
                f"{expected_subtypes} subtypes, got {row['subtype_count']}"
            )

        rows.append(row)

    return pd.DataFrame(rows)


def ratio_mean_sd(seed_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "primary_mechanism_promotion_rate",
        "baseline_supported_evidence_preservation_rate",
        "semantic_group_stability_rate",
        "exact_tier_stability_rate",
        "secondary_mechanism_promotion_rate",
        "supported_mechanism_promotion_rate",
        "supported_retention_rate",
        "strict_novel_primary_promotion_rate",
    ]

    rows = []
    for (dataset, ratio), g in seed_df.groupby(
        ["dataset", "ratio_percent"],
        sort=True,
    ):
        if g["seed"].nunique() != 5:
            raise RuntimeError(
                f"{dataset}/r{ratio}: expected five seeds"
            )

        for metric in metric_cols:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna()
            rows.append({
                "dataset": dataset,
                "ratio_percent": int(ratio),
                "metric": metric,
                "mean": float(vals.mean()) if len(vals) else float("nan"),
                "sample_sd": sample_sd(vals),
                "n_seeds": int(len(vals)),
                "min": float(vals.min()) if len(vals) else float("nan"),
                "max": float(vals.max()) if len(vals) else float("nan"),
            })

    return pd.DataFrame(rows)


def subtype_mean_sd(run_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "v2_primary_promotion_rate",
        "primary_retention_rate",
        "supported_semantic_group_stability_rate",
        "supported_exact_tier_stability_rate",
    ]
    rows = []
    for (dataset, subtype, ratio), g in run_df.groupby(
        ["dataset", "subtype", "ratio_percent"],
        sort=True,
    ):
        for metric in metrics:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna()
            rows.append({
                "dataset": dataset,
                "subtype": int(subtype),
                "ratio_percent": int(ratio),
                "metric": metric,
                "mean": float(vals.mean()) if len(vals) else float("nan"),
                "sample_sd": sample_sd(vals),
                "n_seeds": int(len(vals)),
            })
    return pd.DataFrame(rows)


def grouped_injected_seed(
    injected: pd.DataFrame,
    group_field: str,
) -> pd.DataFrame:
    if group_field not in injected.columns:
        return pd.DataFrame()

    rows = []
    for keys, g in injected.groupby(
        ["dataset", group_field, "ratio_percent", "seed"],
        dropna=False,
        sort=True,
    ):
        dataset, group_value, ratio, seed = keys
        n = int(len(g))
        p = int(g["v2_primary_promotion"].sum())
        s = int(g["v2_secondary_promotion"].sum())
        a = int(g["v2_supported_promotion"].sum())
        rows.append({
            "dataset": dataset,
            group_field: group_value,
            "ratio_percent": int(ratio),
            "seed": int(seed),
            "injected_records": n,
            "primary_count": p,
            "secondary_count": s,
            "supported_count": a,
            "primary_rate": safe_rate(p, n),
            "secondary_rate": safe_rate(s, n),
            "supported_rate": safe_rate(a, n),
        })
    return pd.DataFrame(rows)


def grouped_injected_mean_sd(
    seed_table: pd.DataFrame,
    group_field: str,
) -> pd.DataFrame:
    if seed_table.empty:
        return pd.DataFrame()

    rows = []
    for (dataset, group_value, ratio), g in seed_table.groupby(
        ["dataset", group_field, "ratio_percent"],
        dropna=False,
        sort=True,
    ):
        for metric in ("primary_rate", "secondary_rate", "supported_rate"):
            vals = pd.to_numeric(g[metric], errors="coerce").dropna()
            rows.append({
                "dataset": dataset,
                group_field: group_value,
                "ratio_percent": int(ratio),
                "metric": metric,
                "mean": float(vals.mean()) if len(vals) else float("nan"),
                "sample_sd": sample_sd(vals),
                "n_seeds": int(len(vals)),
                "total_injected_records": int(g["injected_records"].sum()),
            })
    return pd.DataFrame(rows)


def build_paper_table(
    run_df: pd.DataFrame,
    ratio_stats: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = ratio_stats.set_index(
        ["dataset", "ratio_percent", "metric"]
    )

    numeric_rows = []
    formatted_rows = []

    for dataset in DATASETS:
        for ratio in RATIOS:
            g = run_df[
                run_df["dataset"].eq(dataset)
                & run_df["ratio_percent"].eq(ratio)
            ]
            if g.empty:
                raise RuntimeError(f"Missing run rows for {dataset}/r{ratio}")

            injected_total = int(g["injected_records"].sum())

            values = {}
            for metric in HEADLINE_METRICS:
                r = idx.loc[(dataset, ratio, metric)]
                values[metric] = (
                    float(r["mean"]),
                    float(r["sample_sd"]),
                )

            numeric_rows.append({
                "Dataset": dataset,
                "Contamination Ratio (%)": ratio,
                "Injected Relations": injected_total,
                "Primary-mechanism promotion mean":
                    values["primary_mechanism_promotion_rate"][0],
                "Primary-mechanism promotion SD":
                    values["primary_mechanism_promotion_rate"][1],
                "Baseline supported-evidence preservation mean":
                    values[
                        "baseline_supported_evidence_preservation_rate"
                    ][0],
                "Baseline supported-evidence preservation SD":
                    values[
                        "baseline_supported_evidence_preservation_rate"
                    ][1],
                "Semantic-group stability mean":
                    values["semantic_group_stability_rate"][0],
                "Semantic-group stability SD":
                    values["semantic_group_stability_rate"][1],
                "Exact-tier stability mean":
                    values["exact_tier_stability_rate"][0],
                "Exact-tier stability SD":
                    values["exact_tier_stability_rate"][1],
            })

            formatted_rows.append({
                "Dataset": dataset,
                "Contamination Ratio": f"{ratio}%",
                "Injected Relations": injected_total,
                "Primary-mechanism promotion ↓": fmt_pct(
                    *values["primary_mechanism_promotion_rate"]
                ),
                "Baseline supported-evidence preservation ↑": fmt_pct(
                    *values[
                        "baseline_supported_evidence_preservation_rate"
                    ]
                ),
                "Semantic-group stability ↑": fmt_pct(
                    *values["semantic_group_stability_rate"]
                ),
                "Exact-tier stability ↑": fmt_pct(
                    *values["exact_tier_stability_rate"]
                ),
            })

    return pd.DataFrame(numeric_rows), pd.DataFrame(formatted_rows)


def archive_existing(outdir: Path) -> Optional[Path]:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = (
        outdir.parent
        / "_270b_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(archive))
    return archive


def resumable(
    outdir: Path,
    *,
    policy_sha: str,
    step260_status_sha: str,
    clean_bio_hashes: dict[str, str],
) -> bool:
    mp = outdir / "run_manifest.json"
    if not mp.is_file():
        return False
    try:
        m = read_json(mp)
    except Exception:
        return False

    return (
        m.get("protocol") == PROTOCOL
        and m.get("status") == "PASS"
        and m.get("frozen_policy_v2_sha256") == policy_sha
        and m.get("step260_execution_status_sha256") == step260_status_sha
        and m.get("clean_biological_evidence_sha256") == clean_bio_hashes
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Step270B Multi-Cancer FEI reassessment under exact frozen BRCA "
            "Policy-v2 headline contract"
        )
    )
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--step260-dir", type=Path, default=STEP260_DEFAULT)
    ap.add_argument(
        "--prior-step270-dir",
        type=Path,
        default=PRIOR_STEP270_DEFAULT,
        help=(
            "Optional QC-only source for previously validated raw injected "
            "record counts. Its metrics are never reused."
        ),
    )
    ap.add_argument(
        "--frozen-policy-script",
        type=Path,
        default=FROZEN_POLICY_DEFAULT,
    )
    ap.add_argument(
        "--expected-policy-sha256",
        default=FROZEN_POLICY_SHA256,
    )
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=DATASETS,
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--archive-incompatible", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step260 = args.step260_dir.expanduser().resolve()
    prior_step270 = args.prior_step270_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()
    datasets = list(args.datasets)

    # 0) Load EXACT frozen BRCA policy.
    policy, policy_sha = load_frozen_policy(
        args.frozen_policy_script,
        args.expected_policy_sha256,
    )

    # 1) Resolve and classify CLEAN biological evidence BEFORE FEI labels.
    clean_policy: dict[str, pd.DataFrame] = {}
    clean_meta: dict[str, Any] = {}
    clean_hashes: dict[str, str] = {}

    print("=" * 110)
    print("[STEP270B] Frozen BRCA Policy-v2 reassessment")
    print(f"[POLICY] {Path(args.frozen_policy_script).expanduser().resolve()}")
    print(f"[POLICY SHA256] {policy_sha}")
    print("[HEADLINE DENOMINATOR] all injected RELATION RECORDS")
    print("[LABELS DURING POLICY CLASSIFICATION] False")
    print("=" * 110)

    for dataset in datasets:
        clean_path, meta = resolve_clean_biological_evidence(root, dataset)
        clean_raw = pd.read_parquet(clean_path)
        clean_v2 = classify_policy_v2(
            clean_raw,
            policy,
            identity_scope="dataset_baseline",
        )

        if "dataset" in clean_v2.columns:
            observed = sorted(
                clean_v2["dataset"]
                .dropna()
                .astype(str)
                .str.upper()
                .unique()
                .tolist()
            )
            if observed and observed != [dataset.upper()]:
                raise RuntimeError(
                    f"{dataset}: clean biological evidence dataset mismatch "
                    f"{observed}"
                )

        clean_policy[dataset] = clean_v2
        clean_meta[dataset] = {
            **meta,
            "rows": int(len(clean_v2)),
            "policy_v2_tier_counts": (
                clean_v2["integration_tier_v2"]
                .value_counts()
                .to_dict()
            ),
            "policy_v2_primary_edges": int(
                clean_v2["integration_tier_v2"].isin(V2_PRIMARY).sum()
            ),
            "policy_v2_supported_edges": int(
                clean_v2["integration_tier_v2"].isin(V2_SUPPORTED).sum()
            ),
        }
        clean_hashes[dataset] = meta["sha256"]

        print(
            f"[CLEAN {dataset}] rows={len(clean_v2)} "
            f"primary={clean_meta[dataset]['policy_v2_primary_edges']} "
            f"supported={clean_meta[dataset]['policy_v2_supported_edges']}"
        )

    # 2) Freeze the 180-run upstream contract.
    run_contract, step260_meta = load_step260_run_contract(
        step260,
        datasets,
    )

    if args.resume and resumable(
        outdir,
        policy_sha=policy_sha,
        step260_status_sha=step260_meta["status_sha256"],
        clean_bio_hashes=clean_hashes,
    ):
        print("=" * 110)
        print("[STEP270B] SKIPPED_COMPLETE")
        print(f"[OUTPUT] {outdir}")
        print("=" * 110)
        return

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Existing non-resumable output: {outdir}. "
                "Use --archive-incompatible."
            )
        archived = archive_existing(outdir)
        print(f"[ARCHIVE] {outdir} -> {archived}")

    outdir.mkdir(parents=True, exist_ok=True)

    # Prior Step270 is QC-only for denominator identity.
    prior_counts, prior_meta = prior_step270_count_lookup(prior_step270)

    run_rows: list[dict[str, Any]] = []
    injected_frames: list[pd.DataFrame] = []
    clean_compare_frames: list[pd.DataFrame] = []
    validation_rows: list[dict[str, Any]] = []
    input_index_rows: list[dict[str, Any]] = []

    failures = 0

    # 3) Per-run evaluation.
    # CRITICAL FIREWALL ORDER:
    #   classify contaminated biology FIRST
    #   read injection/replacement labels SECOND
    for i, row in run_contract.iterrows():
        dataset = str(row["dataset"])
        subtype = int(row["subtype"])
        ratio = int(round(float(row["ratio"])))
        seed = int(row["seed"])
        run_dir = Path(str(row["run_dir"])).expanduser().resolve()

        label = f"{dataset}/s{subtype}/r{ratio}/seed{seed}"

        try:
            upstream_meta = verify_upstream_run(
                run_dir,
                dataset=dataset,
                subtype=subtype,
                ratio=ratio,
                seed=seed,
            )

            contaminated_path = Path(
                upstream_meta["biological_evidence_path"]
            )

            # POLICY CLASSIFICATION OCCURS BEFORE ANY LABEL READ.
            contaminated_raw = pd.read_parquet(contaminated_path)
            contaminated_v2 = classify_policy_v2(
                contaminated_raw,
                policy,
                identity_scope="single_run",
            )

            subtypes_in_contaminated = sorted(
                contaminated_v2["subtype"].unique().tolist()
            )
            if subtypes_in_contaminated != [subtype]:
                raise RuntimeError(
                    f"{run_dir}: contaminated biological evidence subtype "
                    f"mismatch {subtypes_in_contaminated} vs [{subtype}]"
                )

            if "dataset" in contaminated_v2.columns:
                observed_ds = sorted(
                    contaminated_v2["dataset"]
                    .dropna()
                    .astype(str)
                    .str.upper()
                    .unique()
                    .tolist()
                )
                if observed_ds and observed_ds != [dataset.upper()]:
                    raise RuntimeError(
                        f"{run_dir}: contaminated biological evidence dataset "
                        f"mismatch {observed_ds}"
                    )

            # ONLY NOW are FEI labels opened.
            labels, label_meta = resolve_injection_labels(
                run_dir,
                dataset=dataset,
                subtype=subtype,
                ratio=ratio,
                seed=seed,
            )

            touched, touched_meta = resolve_touched_baseline_skeletons(
                run_dir,
                labels,
            )

            injected = join_injected_records_to_policy(
                labels,
                contaminated_v2,
            )

            # Frozen BRCA headline denominator identity:
            # ALL injected relation records.
            injected_records = int(len(injected))
            primary_count = int(
                injected["v2_primary_promotion"].sum()
            )
            secondary_count = int(
                injected["v2_secondary_promotion"].sum()
            )
            supported_count = int(
                injected["v2_supported_promotion"].sum()
            )

            # QC against old Step270 label denominator ONLY.
            if prior_counts is not None:
                key = (dataset, subtype, ratio, seed)
                expected_count = prior_counts.get(key)
                if expected_count is None:
                    raise RuntimeError(
                        f"{label}: denominator QC key missing in prior Step270"
                    )
                if int(expected_count) != injected_records:
                    raise RuntimeError(
                        f"{label}: raw injected-record denominator drift. "
                        f"prior Step270={expected_count}, "
                        f"current Policy-v2 resolver={injected_records}"
                    )

            # Supplementary strict-novel relation-record metric.
            clean_keys = set(
                clean_policy[dataset]
                .loc[
                    clean_policy[dataset]["subtype"].eq(subtype),
                    "_skeleton_key_v2",
                ]
                .astype(str)
                .tolist()
            )
            injected["strict_novel_to_clean"] = (
                ~injected["_skeleton_key_v2"].isin(clean_keys)
            )
            strict_novel_records = int(
                injected["strict_novel_to_clean"].sum()
            )
            strict_novel_primary = int(
                (
                    injected["strict_novel_to_clean"]
                    & injected["v2_primary_promotion"]
                ).sum()
            )

            compare, retention = evaluate_clean_retention(
                baseline_v2=clean_policy[dataset],
                contaminated_v2=contaminated_v2,
                touched=touched,
                subtype=subtype,
            )

            lo, hi = wilson95(primary_count, injected_records)

            run_result = {
                "dataset": dataset,
                "subtype": subtype,
                "ratio_percent": ratio,
                "seed": seed,
                "run_dir": str(run_dir),

                "injected_records": injected_records,
                "v2_primary_promotion_count": primary_count,
                "v2_primary_promotion_rate":
                    safe_rate(primary_count, injected_records),
                "v2_primary_wilson95_lower": lo,
                "v2_primary_wilson95_upper": hi,

                "v2_secondary_promotion_count": secondary_count,
                "v2_secondary_promotion_rate":
                    safe_rate(secondary_count, injected_records),

                "v2_supported_promotion_count": supported_count,
                "v2_supported_promotion_rate":
                    safe_rate(supported_count, injected_records),

                "strict_novel_injected_records": strict_novel_records,
                "strict_novel_v2_primary_count": strict_novel_primary,
                "strict_novel_v2_primary_rate":
                    safe_rate(strict_novel_primary, strict_novel_records),

                **retention,
            }
            run_rows.append(run_result)

            injected = injected.copy()
            injected["dataset"] = dataset
            injected["subtype_eval"] = subtype
            injected["ratio_percent"] = ratio
            injected["seed"] = seed
            injected["run_dir_eval"] = str(run_dir)
            injected_frames.append(injected)

            compare = compare.copy()
            compare["dataset_eval"] = dataset
            compare["subtype_eval"] = subtype
            compare["ratio_percent"] = ratio
            compare["seed"] = seed
            compare["run_dir_eval"] = str(run_dir)
            clean_compare_frames.append(compare)

            per_run_out = run_dir / "evaluation" / "policy_v2_multicancer_v1_0"
            per_run_out.mkdir(parents=True, exist_ok=True)

            injected.to_parquet(
                per_run_out / "injected_relation_records_policy_v2.parquet",
                index=False,
            )
            compare.to_parquet(
                per_run_out / "clean_retention_policy_v2.parquet",
                index=False,
            )

            run_validation = {
                "protocol": PROTOCOL,
                "status": "PASSED",
                "created_at_utc": utc_now(),
                "dataset": dataset,
                "subtype": subtype,
                "ratio_percent": ratio,
                "seed": seed,
                "frozen_policy_v2_sha256": policy_sha,
                "upstream": upstream_meta,
                "label_source": label_meta,
                "replacement_source": touched_meta,
                "headline_contract": {
                    "primary_promotion_denominator":
                        "ALL_INJECTED_RELATION_RECORDS",
                    "baseline_preservation":
                        "UNTOUCHED_POLICY_V2_AB_TO_AB",
                    "semantic_stability_denominator":
                        "UNTOUCHED_POLICY_V2_ABC",
                    "exact_tier_stability_denominator":
                        "UNTOUCHED_POLICY_V2_ABC",
                },
                "labels_opened_after_policy_classification": True,
                "metrics": run_result,
            }
            write_json(
                run_validation,
                per_run_out / "evaluation_validation.json",
            )

            validation_rows.append({
                "dataset": dataset,
                "subtype": subtype,
                "ratio_percent": ratio,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "PASSED",
                "injected_records": injected_records,
                "reason": "",
            })

            input_index_rows.append({
                "dataset": dataset,
                "subtype": subtype,
                "ratio_percent": ratio,
                "seed": seed,
                "run_dir": str(run_dir),
                "biological_evidence_sha256":
                    upstream_meta["biological_evidence_sha256"],
                "label_source_mode": label_meta["mode"],
                "label_rows": label_meta["rows"],
                "replacement_source_mode": touched_meta["mode"],
                "touched_skeletons":
                    touched_meta["unique_touched_skeletons"],
            })

            print(
                f"[{i+1}/{len(run_contract)}] {label} -> PASS "
                f"Primary={primary_count}/{injected_records} "
                f"({safe_rate(primary_count, injected_records):.4f}) "
                f"PrimaryRetention="
                f"{retention['primary_retained_count']}/"
                f"{retention['baseline_primary_clean_count']} "
                f"({retention['primary_retention_rate']:.4f}) "
                f"Semantic="
                f"{retention['supported_semantic_group_stability_rate']:.4f} "
                f"Exact="
                f"{retention['supported_exact_tier_stability_rate']:.4f}",
                flush=True,
            )

        except Exception as exc:
            failures += 1
            error = f"{type(exc).__name__}: {exc}"
            print(
                f"[ERROR] {label} -> {error}",
                file=sys.stderr,
                flush=True,
            )
            validation_rows.append({
                "dataset": dataset,
                "subtype": subtype,
                "ratio_percent": ratio,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "FAILED",
                "injected_records": 0,
                "reason": error,
            })
            if args.fail_fast:
                break

    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(
        outdir / "00_run_validation.csv",
        index=False,
    )

    pd.DataFrame(input_index_rows).to_csv(
        outdir / "00_input_index.csv",
        index=False,
    )

    if failures:
        failed_manifest = {
            "protocol": PROTOCOL,
            "created_at_utc": utc_now(),
            "status": "FAILED",
            "failures": int(failures),
            "runs_attempted": int(len(validation_df)),
            "frozen_policy_v2_sha256": policy_sha,
            "step260_execution_status_sha256":
                step260_meta["status_sha256"],
            "clean_biological_evidence_sha256": clean_hashes,
        }
        write_json(
            failed_manifest,
            outdir / "run_manifest.json",
        )
        raise RuntimeError(
            f"Step270B failed with {failures} run(s). Inspect "
            f"{outdir / '00_run_validation.csv'}"
        )

    run_df = pd.DataFrame(run_rows)
    injected_all = pd.concat(
        injected_frames,
        ignore_index=True,
        sort=False,
    )
    clean_compare_all = pd.concat(
        clean_compare_frames,
        ignore_index=True,
        sort=False,
    )

    if len(run_df) != sum(
        EXPECTED_SUBTYPE_COUNT[d] * len(RATIOS) * len(SEEDS)
        for d in datasets
    ):
        raise RuntimeError(
            f"Unexpected completed run count: {len(run_df)}"
        )

    # Formal statistics.
    seed_df = seed_level_metrics(run_df)
    ratio_stats = ratio_mean_sd(seed_df)
    subtype_stats = subtype_mean_sd(run_df)

    expected_seed_units = len(datasets) * len(RATIOS) * len(SEEDS)
    if len(seed_df) != expected_seed_units:
        raise RuntimeError(
            f"Expected {expected_seed_units} seed-level units, "
            f"got {len(seed_df)}"
        )

    # Method/injection-type descriptive endpoints.
    method_seed = grouped_injected_seed(injected_all, "method")
    method_stats = grouped_injected_mean_sd(method_seed, "method")

    injection_type_seed = (
        grouped_injected_seed(injected_all, "injection_type")
        if "injection_type" in injected_all.columns
        else pd.DataFrame()
    )
    injection_type_stats = (
        grouped_injected_mean_sd(
            injection_type_seed,
            "injection_type",
        )
        if not injection_type_seed.empty
        else pd.DataFrame()
    )

    # Transition tables among untouched baseline supported A/B/C.
    supported_compare = clean_compare_all[
        clean_compare_all["baseline_supported"].astype(bool)
    ].copy()

    tier_transitions = (
        supported_compare.groupby(
            [
                "dataset_eval",
                "ratio_percent",
                "baseline_tier_v2",
                "contaminated_tier_v2",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
    )

    semantic_transitions = (
        supported_compare.groupby(
            [
                "dataset_eval",
                "ratio_percent",
                "baseline_semantic_group_v2",
                "contaminated_semantic_group_v2",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
    )

    # Clean Policy-v2 baseline distribution.
    baseline_distribution_rows = []
    for dataset in datasets:
        t = clean_policy[dataset]
        counts = (
            t.groupby(["subtype", "integration_tier_v2"])
            .size()
            .reset_index(name="count")
        )
        counts.insert(0, "dataset", dataset)
        baseline_distribution_rows.append(counts)
    baseline_distribution = pd.concat(
        baseline_distribution_rows,
        ignore_index=True,
    )

    paper_numeric, paper_formatted = build_paper_table(
        run_df,
        ratio_stats,
    )

    # Exports
    run_df.to_csv(
        outdir / "01_run_level_policy_v2_metrics.csv",
        index=False,
    )
    seed_df.to_csv(
        outdir / "02_seed_level_weighted_policy_v2_metrics.csv",
        index=False,
    )
    ratio_stats.to_csv(
        outdir / "03_dataset_ratio_mean_std_policy_v2.csv",
        index=False,
    )
    subtype_stats.to_csv(
        outdir / "04_subtype_mean_std_policy_v2.csv",
        index=False,
    )

    method_seed.to_csv(
        outdir / "05_method_ratio_seed_policy_v2.csv",
        index=False,
    )
    method_stats.to_csv(
        outdir / "06_method_ratio_mean_std_policy_v2.csv",
        index=False,
    )

    if not injection_type_seed.empty:
        injection_type_seed.to_csv(
            outdir / "07_injection_type_seed_policy_v2.csv",
            index=False,
        )
        injection_type_stats.to_csv(
            outdir / "08_injection_type_mean_std_policy_v2.csv",
            index=False,
        )

    paper_numeric.to_csv(
        outdir / "09_paper_main_table_numeric.csv",
        index=False,
    )
    paper_formatted.to_csv(
        outdir / "10_paper_main_table_formatted.csv",
        index=False,
    )

    baseline_distribution.to_csv(
        outdir / "11_clean_policy_v2_tier_distribution.csv",
        index=False,
    )
    tier_transitions.to_csv(
        outdir / "12_clean_supported_tier_transitions_policy_v2.csv",
        index=False,
    )
    semantic_transitions.to_csv(
        outdir / "13_clean_supported_semantic_transitions_policy_v2.csv",
        index=False,
    )

    injected_all.to_parquet(
        outdir / "edge_level_injected_relation_records_policy_v2.parquet",
        index=False,
    )
    clean_compare_all.to_parquet(
        outdir / "edge_level_clean_retention_policy_v2.parquet",
        index=False,
    )

    # Summary and manifest.
    summary_lines = [
        "# Step270B Multi-Cancer FEI Frozen Policy-v2 Reassessment v1.0",
        "",
        "- Status: **PASS**",
        f"- Frozen Policy-v2 SHA256: `{policy_sha}`",
        f"- Runs evaluated: **{len(run_df)}**",
        f"- Formal seed-level units: **{len(seed_df)}**",
        "- Network / Native / Registry / Context / Biology rerun: **No**",
        "- Stage19 tiers used for headline metrics: **No**",
        "- Policy-v2 applied to CLEAN biological evidence: **Yes**",
        "- Policy-v2 applied to FEI biological evidence: **Yes**",
        "- FEI labels visible during Policy-v2 classification: **No**",
        "- Directly replaced baseline skeletons excluded: **Yes**",
        "",
        "## Frozen BRCA-compatible headline contract",
        "",
        (
            "- Primary-mechanism promotion = Policy-v2 A/B injected relation "
            "records / all injected relation records."
        ),
        (
            "- Baseline supported-evidence preservation = untouched clean "
            "Policy-v2 A/B edges remaining A/B."
        ),
        (
            "- Semantic-group stability = among untouched clean A/B/C edges, "
            "A/B remains A/B or C remains C."
        ),
        (
            "- Exact-tier stability = among untouched clean A/B/C edges, "
            "exact Policy-v2 tier A/B/C remains unchanged."
        ),
        "",
        "## Paper-facing table",
        "",
        paper_formatted.to_markdown(index=False),
        "",
        "## Statistical design",
        "",
        (
            "Within each dataset × ratio × seed, numerators and denominators "
            "are summed across subtypes first. Ratio-level uncertainty is "
            "mean ± sample SD across the five frozen random seeds."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "Injected relations are controlled candidate contaminants, not "
            "certified biological non-interactions. These results evaluate "
            "contamination robustness, not biological truth recovery."
        ),
        "",
        "## Replacement of prior incorrect headline",
        "",
        (
            "`270_fei_evaluation_v1_2` remains a Stage19-oriented diagnostic "
            "artifact. It must NOT be used as the BRCA-comparable FEI headline. "
            "The canonical multi-cancer headline is this Policy-v2 reassessment."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "PASS",
        "datasets": datasets,
        "ratios": RATIOS,
        "seeds": SEEDS,
        "runs_evaluated": int(len(run_df)),
        "formal_statistical_unit": "RANDOM_SEED",
        "within_seed_subtype_aggregation":
            "SUM_NUMERATORS_AND_DENOMINATORS_THEN_COMPUTE_RATE",
        "ratio_uncertainty":
            "MEAN_PLUS_SAMPLE_SD_ACROSS_FIVE_FROZEN_SEEDS",

        "frozen_policy_v2_script":
            str(Path(args.frozen_policy_script).expanduser().resolve()),
        "frozen_policy_v2_sha256": policy_sha,
        "expected_policy_v2_sha256": args.expected_policy_sha256,

        "step260_provenance": step260_meta,
        "step260_execution_status_sha256": step260_meta["status_sha256"],
        "step260_stage19_tiers_used_for_headline": False,

        "clean_biological_evidence": clean_meta,
        "clean_biological_evidence_sha256": clean_hashes,

        "prior_step270_denominator_qc": prior_meta,
        "prior_step270_metrics_reused": False,

        "headline_contract": {
            "primary_mechanism_promotion": {
                "numerator": "POLICY_V2_A_OR_B_INJECTED_RELATION_RECORDS",
                "denominator": "ALL_INJECTED_RELATION_RECORDS",
                "strict_novel_denominator": False,
            },
            "baseline_supported_evidence_preservation": {
                "historical_BRCA_semantics": "POLICY_V2_PRIMARY_RETENTION",
                "numerator": "UNTOUCHED_BASELINE_AB_REMAIN_AB",
                "denominator": "UNTOUCHED_BASELINE_AB",
            },
            "semantic_group_stability": {
                "numerator":
                    "UNTOUCHED_BASELINE_ABC_PRESERVE_PRIMARY_AB_OR_SECONDARY_C",
                "denominator": "UNTOUCHED_BASELINE_ABC",
            },
            "exact_tier_stability": {
                "numerator":
                    "UNTOUCHED_BASELINE_ABC_PRESERVE_EXACT_POLICY_V2_TIER",
                "denominator": "UNTOUCHED_BASELINE_ABC",
            },
            "directly_replaced_baseline_skeletons_excluded": True,
            "missing_post_fei_baseline_edge_counts_as_failure": True,
        },

        "label_firewall": {
            "clean_policy_classified_before_any_fei_label_read": True,
            "contaminated_policy_classified_before_run_label_read": True,
            "injection_labels_used_only_for_postclassification_evaluation": True,
            "replacement_map_used_only_for_clean_denominator_exclusion": True,
        },

        "resource_firewall": {
            "reference_evidence_map_read": False,
            "benchmark_labels_read": False,
            "n1_n1cf_read": False,
            "synthetic_truth_read": False,
        },

        "interpretation_boundary": (
            "FEI measures robustness to controlled post-candidate "
            "contamination; injected relations are not certified biological "
            "false interactions."
        ),

        "canonical_outputs": {
            "paper_table_formatted": "10_paper_main_table_formatted.csv",
            "paper_table_numeric": "09_paper_main_table_numeric.csv",
            "seed_level": "02_seed_level_weighted_policy_v2_metrics.csv",
            "ratio_mean_std": "03_dataset_ratio_mean_std_policy_v2.csv",
            "summary": "summary.md",
        },

        "supersedes_for_BRCA_comparable_FEI_headline": (
            "runs/multicancer_fei/270_fei_evaluation_v1_2"
        ),
        "next_step": (
            "Build Step280B cross-dataset summary from this Policy-v2 output; "
            "do not reuse the previous Step280 headline."
        ),
    }
    write_json(
        manifest,
        outdir / "run_manifest.json",
    )

    print("=" * 110)
    print("[STEP270B] PASS")
    print(f"[RUNS] {len(run_df)}")
    print(f"[SEED UNITS] {len(seed_df)}")
    print("[PAPER TABLE]")
    print(paper_formatted.to_string(index=False))
    print(f"[OUTPUT] {outdir}")
    print("=" * 110)


if __name__ == "__main__":
    main()
