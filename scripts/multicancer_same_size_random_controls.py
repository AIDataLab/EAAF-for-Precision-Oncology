#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROTOCOL = "MULTICANCER_SAME_SIZE_RANDOM_CONTROLS_V1_1"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP300_DIR0 = ROOT0 / "runs/multicancer_mechanism/300_audit_core_module_discovery_v1_1"
STEP310_DIR0 = ROOT0 / "runs/multicancer_mechanism/310_subtype_expression_specificity_v1_0"
OUT0 = ROOT0 / "runs/multicancer_mechanism/320_same_size_random_controls_v1_1"

STEP117_REL = Path("scripts/build_brca_subtype_mechanism_pilot.py")
STEP117_SHA256 = "23416ac5c79202394949996b3c0814e7f741532493eda71c2772b083fd77262b"

DATASETS = ["GBM", "LGG", "OV"]
EXPECTED_SUBTYPES = {
    "GBM": [0, 1, 2, 3, 4],
    "LGG": [0, 1, 2],
    "OV": [0, 1, 2, 3],
}
EXPECTED_GENE_COUNTS = {"GBM": 71, "LGG": 66, "OV": 50}
EXPECTED_MODULE_COUNT = 58
RANDOM_CONTROLS = 1000
BASE_SEED = 2024
P_THRESHOLD = 0.05

POINT_METRIC_COLUMNS = [
    "module_score_target_mean",
    "module_score_rest_mean",
    "cohen_d",
    "abs_cohen_d",
    "auc_target_high",
    "auc_separability",
    "mannwhitney_u",
    "mannwhitney_p",
]
BRCA_REGRESSION_COLUMNS = POINT_METRIC_COLUMNS + [
    "empirical_p_abs_cohen_d",
    "empirical_p_auc_separability",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_step117(root: Path):
    path = (root / STEP117_REL).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256(path)
    if observed != STEP117_SHA256:
        raise RuntimeError(
            "Frozen Step117 SHA mismatch.\n"
            f"Expected={STEP117_SHA256}\nObserved={observed}\nPath={path}"
        )
    spec = importlib.util.spec_from_file_location(
        "frozen_brca_step117_random_controls", str(path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen Step117: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ["load_expression_and_labels", "validate_modules_expression"]:
        if not hasattr(mod, fn):
            raise RuntimeError(f"Frozen Step117 missing required function: {fn}")
    return mod, path, observed


def load_manifest(path: Path, expected_protocol: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("status") != "PASS":
        raise RuntimeError(f"{path}: upstream status is not PASS: {m.get('status')}")
    if m.get("protocol") != expected_protocol:
        raise RuntimeError(
            f"{path}: protocol mismatch. expected={expected_protocol}, observed={m.get('protocol')}"
        )
    return m


def formal_paths(root: Path, ds: str) -> dict[str, Path]:
    base = root / "network_inputs" / ds / "expression_supported_v1"
    return {
        "expression": base / f"{ds}_expression_sample_by_gene.csv",
        "labels": base / f"{ds}_sample_labels.csv",
        "gene_universe": base / f"{ds}_gene_universe.txt",
    }


def read_formal_genes(path: Path, expected_n: int) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    genes = [
        x.strip().upper()
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    if len(genes) != expected_n:
        raise RuntimeError(
            f"{path}: formal gene count drift: expected={expected_n}, observed={len(genes)}"
        )
    if len(genes) != len(set(genes)):
        raise RuntimeError(f"{path}: duplicate genes in formal universe")
    return genes


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = outdir.parent / "_320_previous_outputs" / f"{outdir.name}_{stamp}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def compare_numeric_frames(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    key: str,
    columns: list[str],
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[bool, list[dict[str, Any]]]:
    a = current.copy()
    b = reference.copy()
    if key not in a.columns or key not in b.columns:
        raise RuntimeError(f"Comparison key {key!r} missing")
    a[key] = a[key].astype(str)
    b[key] = b[key].astype(str)
    if set(a[key]) != set(b[key]):
        raise RuntimeError(f"Comparison key sets differ for {key}")
    a = a.set_index(key).sort_index()
    b = b.set_index(key).sort_index()
    diagnostics = []
    overall = True
    for col in columns:
        if col not in a.columns or col not in b.columns:
            raise RuntimeError(f"Required regression column missing: {col}")
        x = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
        passed = bool(
            np.allclose(x, y, rtol=rtol, atol=atol, equal_nan=True)
        )
        diff = np.abs(x - y)
        finite = np.isfinite(diff)
        max_abs_diff = float(diff[finite].max()) if finite.any() else 0.0
        diagnostics.append(
            {"column": col, "passed": passed, "max_abs_diff": max_abs_diff}
        )
        overall = overall and passed
    return overall, diagnostics


def run_brca_random_control_regression(step117, root: Path) -> dict[str, Any]:
    historical_root = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "37_subtype_mechanism_explanation_v1_1"
        / "subtype_0_pilot"
    )
    modules_path = historical_root / "subtype_0_audit_core_modules.csv"
    historical_validation_path = (
        historical_root / "subtype_0_audit_core_module_expression_validation.csv"
    )
    expr_path = (
        root
        / "network_inputs"
        / "BRCA"
        / "tree_grn"
        / "BRCA_expression_102_sample_by_gene.csv"
    )
    labels_path = (
        root
        / "network_inputs"
        / "BRCA"
        / "tree_grn"
        / "BRCA_sample_labels.csv"
    )

    for p in [modules_path, historical_validation_path, expr_path, labels_path]:
        if not p.is_file():
            raise FileNotFoundError(f"BRCA Step320 regression input missing: {p}")

    modules = pd.read_csv(modules_path).sort_values(
        "module_priority_rank", kind="mergesort"
    ).reset_index(drop=True)
    historical = pd.read_csv(historical_validation_path)

    # IMPORTANT: reproduce the historical Step117 random-control background
    # exactly.  The original run did NOT use the union of module genes as the
    # random universe.  It first built the complete subtype audit/N1 evidence
    # sources, then aligned expression to all graph genes:
    #   graph_genes =
    #       all full-audit subtype endpoints
    #       UNION all frozen N1/N1-CF subtype endpoints
    # and validate_modules_expression() sampled random genes from the aligned
    # expression columns.  This affects empirical p-values even though the
    # observed module d/AUC point estimates are unchanged.
    full_audit_path = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "34_expanded10_full_audit_baseline_v1_0"
        / "05_final_integration"
        / "final_audited_edges.parquet"
    )
    n1_cf_path = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "31_final_n1_cf_integration_v1_2"
        / "final_primary_n1_context_edges_v1_0.parquet"
    )
    for p in [full_audit_path, n1_cf_path]:
        if not p.is_file():
            raise FileNotFoundError(
                f"BRCA historical random-control background input missing: {p}"
            )

    final = pd.read_parquet(full_audit_path)
    n1 = pd.read_parquet(n1_cf_path)
    audit_edges, n1_agg, source_qc = step117.build_subtype_evidence_sources(
        final=final,
        n1=n1,
        subtype=0,
    )

    graph_genes = (
        set(audit_edges["skeleton_gene_a"].astype(str))
        | set(audit_edges["skeleton_gene_b"].astype(str))
        | set(n1_agg.get("skeleton_gene_a", pd.Series(dtype=str)).astype(str))
        | set(n1_agg.get("skeleton_gene_b", pd.Series(dtype=str)).astype(str))
    )

    expr, labels, diag = step117.load_expression_and_labels(
        expr_path, labels_path, graph_genes
    )

    regenerated, controls = step117.validate_modules_expression(
        modules=modules,
        expr=expr,
        labels=labels,
        subtype=0,
        random_controls=RANDOM_CONTROLS,
        seed=BASE_SEED,
    )

    passed, diagnostics = compare_numeric_frames(
        current=regenerated,
        reference=historical,
        key="module_id",
        columns=BRCA_REGRESSION_COLUMNS,
    )

    expected_control_rows = int(
        pd.to_numeric(
            regenerated.loc[
                regenerated["status"].astype(str).eq("TESTED"),
                "random_control_n",
            ],
            errors="raise",
        ).sum()
    )
    controls_count_pass = len(controls) == expected_control_rows
    passed = bool(
        passed and controls_count_pass and expected_control_rows == 9000
    )

    result = {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "subtype": 0,
        "random_controls_per_module": RANDOM_CONTROLS,
        "random_seed": BASE_SEED,
        "modules_path": str(modules_path),
        "historical_validation_path": str(historical_validation_path),
        "expression_path": str(expr_path),
        "labels_path": str(labels_path),
        "modules_sha256": sha256(modules_path),
        "historical_validation_sha256": sha256(historical_validation_path),
        "expression_diagnostics": diag,
        "historical_background_reconstruction": {
            "full_audit_path": str(full_audit_path),
            "full_audit_sha256": sha256(full_audit_path),
            "n1_cf_path": str(n1_cf_path),
            "n1_cf_sha256": sha256(n1_cf_path),
            "graph_gene_count_before_expression_alignment": int(len(graph_genes)),
            "aligned_random_background_gene_count": int(expr.shape[1]),
            "source_qc": source_qc,
            "background_rule": "EXACT_STEP117_FULL_AUDIT_PLUS_FROZEN_N1_GRAPH_GENES_THEN_EXPRESSION_ALIGNMENT",
        },
        "numeric_columns_compared": diagnostics,
        "expected_control_rows": expected_control_rows,
        "observed_control_rows": int(len(controls)),
        "controls_count_pass": controls_count_pass,
    }
    if not passed:
        raise RuntimeError("BRCA Step117 random-control regression failed")
    return result


def support_class(p_d: float, p_auc: float) -> str:
    d_ok = np.isfinite(p_d) and p_d <= P_THRESHOLD
    a_ok = np.isfinite(p_auc) and p_auc <= P_THRESHOLD
    if d_ok and a_ok:
        return "BOTH_RANDOM_CONTROLS_SUPPORTED"
    if d_ok or a_ok:
        return "ONE_RANDOM_CONTROL_SUPPORTED"
    return "RANDOM_CONTROLS_NOT_SUPPORTED"


def make_subtype_summary(
    ds: str,
    subtype: int,
    result: pd.DataFrame,
    control_rows: int,
    step117_sha: str,
) -> str:
    show = [
        "module_instance_id",
        "module_id",
        "gene_count",
        "cohen_d",
        "auc_separability",
        "mannwhitney_p",
        "empirical_p_abs_cohen_d",
        "empirical_p_auc_separability",
        "random_control_support_class",
        "small_module_lt5_genes",
    ]
    show = [c for c in show if c in result.columns]
    lines = [
        f"# {ds} subtype {subtype} same-size random controls",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        f"- Random controls per tested module: **{RANDOM_CONTROLS}**",
        f"- Random seed: **{BASE_SEED + subtype}**",
        f"- Stored random-control rows: **{control_rows}**",
        "- Step300 module boundaries modified: **False**",
        "- Reactome read: **False**",
        "- N1/N1-CF read: **False**",
        "",
        "## Module results",
        "",
        result[show].to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "`BOTH_RANDOM_CONTROLS_SUPPORTED` means that both observed "
            "|Cohen's d| and AUC separability exceed the same-size random "
            "gene-set background at empirical p <= 0.05. It is subtype-"
            "specific expression support, not pathway evidence or causal proof."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT0)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--step300-dir", type=Path, default=STEP300_DIR0)
    ap.add_argument("--step310-dir", type=Path, default=STEP310_DIR0)
    ap.add_argument("--output-dir", type=Path, default=OUT0)
    ap.add_argument("--archive-incompatible", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step300_dir = args.step300_dir.expanduser().resolve()
    step310_dir = args.step310_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory is non-empty: {outdir}. Use --archive-incompatible."
            )
        print("[ARCHIVE]", archive_existing(outdir))

    outdir.mkdir(parents=True, exist_ok=True)

    step300 = load_manifest(
        step300_dir / "run_manifest.json",
        "MULTICANCER_AUDIT_CORE_MODULE_DISCOVERY_V1_1",
    )
    step310 = load_manifest(
        step310_dir / "run_manifest.json",
        "MULTICANCER_SUBTYPE_EXPRESSION_SPECIFICITY_V1_0",
    )

    if int(step300.get("module_count_total", -1)) != EXPECTED_MODULE_COUNT:
        raise RuntimeError("Step300 module count drift")
    if int(step310.get("counts", {}).get("modules", -1)) != EXPECTED_MODULE_COUNT:
        raise RuntimeError("Step310 module count drift")

    fw310 = step310.get("scientific_firewall", {})
    if fw310.get("step300_module_boundaries_modified") is not False:
        raise RuntimeError("Step310 reports modified module boundaries")

    step117, step117_path, step117_sha = load_step117(root)

    brca_reg = run_brca_random_control_regression(
        step117=step117, root=root
    )
    write_json(
        brca_reg, outdir / "03_brca_random_control_regression.json"
    )

    modules_path = step300_dir / "01_module_summary_all.csv"
    step310_results_path = (
        step310_dir / "01_module_expression_specificity_all.csv"
    )
    if not modules_path.is_file():
        raise FileNotFoundError(modules_path)
    if not step310_results_path.is_file():
        raise FileNotFoundError(step310_results_path)

    modules_all = pd.read_csv(modules_path)
    step310_results = pd.read_csv(step310_results_path)

    if len(modules_all) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step300 modules={len(modules_all)}, expected={EXPECTED_MODULE_COUNT}"
        )
    if len(step310_results) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step310 results={len(step310_results)}, expected={EXPECTED_MODULE_COUNT}"
        )
    if modules_all["module_instance_id"].duplicated().any():
        raise RuntimeError("Duplicate Step300 module_instance_id")
    if step310_results["module_instance_id"].duplicated().any():
        raise RuntimeError("Duplicate Step310 module_instance_id")

    validation_rows = []
    result_frames = []
    control_frames = []
    subtype_summary_rows = []
    input_hashes = {}

    for ds in args.datasets:
        paths = formal_paths(root, ds)
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)

        genes = read_formal_genes(
            paths["gene_universe"], EXPECTED_GENE_COUNTS[ds]
        )
        formal_genes = set(genes)

        input_hashes[ds] = {
            k: {"path": str(v.resolve()), "sha256": sha256(v)}
            for k, v in paths.items()
        }

        expr, labels, expr_diag = step117.load_expression_and_labels(
            paths["expression"], paths["labels"], formal_genes
        )
        if set(expr.columns) != formal_genes:
            raise RuntimeError(
                f"{ds}: formal expression universe was not preserved"
            )
        labels = pd.to_numeric(labels, errors="raise").astype(int)

        ds_modules = modules_all[
            modules_all["dataset"].astype(str).eq(ds)
        ].copy()

        for subtype in EXPECTED_SUBTYPES[ds]:
            modules = ds_modules[
                pd.to_numeric(
                    ds_modules["subtype"], errors="raise"
                ).astype(int).eq(subtype)
            ].copy().sort_values(
                "module_priority_rank", kind="mergesort"
            ).reset_index(drop=True)

            if modules.empty:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: no frozen modules"
                )

            random_result, controls = step117.validate_modules_expression(
                modules=modules,
                expr=expr,
                labels=labels,
                subtype=subtype,
                random_controls=RANDOM_CONTROLS,
                seed=BASE_SEED + subtype,
            )

            step310_sub = step310_results[
                step310_results["dataset"].astype(str).eq(ds)
                & pd.to_numeric(
                    step310_results["subtype"], errors="raise"
                ).astype(int).eq(subtype)
            ].copy()

            point_pass, point_diagnostics = compare_numeric_frames(
                current=random_result,
                reference=step310_sub,
                key="module_id",
                columns=POINT_METRIC_COLUMNS,
            )
            if not point_pass:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: Step320 point estimates "
                    "do not reproduce Step310"
                )

            context_cols = [
                "module_instance_id",
                "module_id",
                "module_priority_rank",
                "gene_count",
                "edge_count",
                "primary_edge_count",
                "secondary_edge_count",
                "genes",
            ]
            context_cols = [c for c in context_cols if c in modules.columns]

            result = modules[context_cols].merge(
                random_result.drop(
                    columns=["module_priority_rank"], errors="ignore"
                ),
                on="module_id",
                how="left",
                validate="one_to_one",
            )
            result.insert(0, "dataset", ds)
            result.insert(1, "subtype", subtype)

            carry_cols = [
                "module_instance_id",
                "expression_gene_coverage",
                "effect_direction",
                "target_subtype_n",
                "rest_n",
                "small_module_lt5_genes",
                "small_subtype_lt30",
                "near_small_subtype_30_to_35",
            ]
            carry_cols = [
                c for c in carry_cols if c in step310_sub.columns
            ]
            carry = step310_sub[carry_cols].drop_duplicates(
                "module_instance_id"
            )
            result = result.merge(
                carry,
                on="module_instance_id",
                how="left",
                validate="one_to_one",
            )

            result["random_control_abs_d_supported"] = (
                pd.to_numeric(
                    result["empirical_p_abs_cohen_d"], errors="coerce"
                ) <= P_THRESHOLD
            )
            result["random_control_auc_supported"] = (
                pd.to_numeric(
                    result["empirical_p_auc_separability"], errors="coerce"
                ) <= P_THRESHOLD
            )
            result["random_control_support_count"] = (
                result["random_control_abs_d_supported"].astype(int)
                + result["random_control_auc_supported"].astype(int)
            )
            result["random_control_support_class"] = [
                support_class(pd_, pa_)
                for pd_, pa_ in zip(
                    pd.to_numeric(
                        result["empirical_p_abs_cohen_d"], errors="coerce"
                    ),
                    pd.to_numeric(
                        result["empirical_p_auc_separability"], errors="coerce"
                    ),
                )
            ]

            if not controls.empty:
                map_id = dict(
                    zip(
                        modules["module_id"].astype(str),
                        modules["module_instance_id"].astype(str),
                    )
                )
                controls = controls.copy()
                controls.insert(0, "dataset", ds)
                controls.insert(1, "subtype", subtype)
                controls.insert(
                    2,
                    "module_instance_id",
                    controls["module_id"].astype(str).map(map_id),
                )
                controls["random_seed"] = BASE_SEED + subtype

            tested = result[
                result["status"].astype(str).eq("TESTED")
            ].copy()
            expected_control_rows = len(tested) * RANDOM_CONTROLS
            if len(controls) != expected_control_rows:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: random-control row count mismatch. "
                    f"expected={expected_control_rows}, observed={len(controls)}"
                )

            subdir = outdir / ds / f"subtype_{subtype}"
            subdir.mkdir(parents=True, exist_ok=True)

            result_path = (
                subdir
                / f"subtype_{subtype}_module_random_control_results.csv"
            )
            controls_path = (
                subdir
                / f"subtype_{subtype}_same_size_random_controls.parquet"
            )
            summary_path = subdir / "summary.md"
            manifest_path = subdir / "run_manifest.json"

            result.to_csv(result_path, index=False)
            controls.to_parquet(controls_path, index=False)
            summary_path.write_text(
                make_subtype_summary(
                    ds=ds,
                    subtype=subtype,
                    result=result,
                    control_rows=len(controls),
                    step117_sha=step117_sha,
                ),
                encoding="utf-8",
            )

            class_counts = (
                result["random_control_support_class"]
                .value_counts()
                .to_dict()
            )

            manifest = {
                "protocol": PROTOCOL,
                "created_at_utc": utc_now(),
                "status": "PASS",
                "dataset": ds,
                "subtype": subtype,
                "frozen_step117": {
                    "path": str(step117_path),
                    "sha256": step117_sha,
                    "function": "validate_modules_expression",
                },
                "frozen_module_count": int(len(modules)),
                "step300_module_boundaries_modified": False,
                "step310_point_estimate_regression": {
                    "passed": point_pass,
                    "diagnostics": point_diagnostics,
                },
                "random_control_policy": {
                    "n": RANDOM_CONTROLS,
                    "seed": BASE_SEED + subtype,
                    "sampling": "WITHOUT_REPLACEMENT",
                    "matching": "GENE_COUNT_ONLY",
                    "background": "DATASET_EXPRESSION_SUPPORTED_V1",
                    "background_adaptation_reason": (
                        "Formal multi-cancer expression-driven universe frozen at Step126F/Step290; "
                        "N1/N1-CF is not used to define the new-dataset random background."
                    ),
                    "empirical_p_threshold": P_THRESHOLD,
                },
                "input_hashes": input_hashes[ds],
                "expression_diagnostics": expr_diag,
                "counts": {
                    "modules": int(len(result)),
                    "tested_modules": int(len(tested)),
                    "random_control_rows": int(len(controls)),
                    "support_class_counts": {
                        str(k): int(v) for k, v in class_counts.items()
                    },
                },
                "scientific_firewall": {
                    "reactome_read": False,
                    "n1_n1cf_read": False,
                    "benchmark_reference_map_read": False,
                    "fei_read": False,
                    "synthetic_truth_read": False,
                    "mechanism_candidate_classified": False,
                },
                "outputs": {
                    "module_random_control_results": str(result_path),
                    "same_size_random_controls": str(controls_path),
                    "summary": str(summary_path),
                },
            }
            write_json(manifest, manifest_path)

            validation_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "status": "PASS",
                "module_count": int(len(result)),
                "tested_module_count": int(len(tested)),
                "random_control_rows": int(len(controls)),
                "step310_point_estimates_match": point_pass,
                "both_supported_count": int(
                    (
                        result["random_control_support_class"]
                        == "BOTH_RANDOM_CONTROLS_SUPPORTED"
                    ).sum()
                ),
                "one_supported_count": int(
                    (
                        result["random_control_support_class"]
                        == "ONE_RANDOM_CONTROL_SUPPORTED"
                    ).sum()
                ),
                "none_supported_count": int(
                    (
                        result["random_control_support_class"]
                        == "RANDOM_CONTROLS_NOT_SUPPORTED"
                    ).sum()
                ),
                "output_dir": str(subdir),
            })

            subtype_summary_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "module_count": int(len(result)),
                "both_random_controls_supported": int(
                    (
                        result["random_control_support_class"]
                        == "BOTH_RANDOM_CONTROLS_SUPPORTED"
                    ).sum()
                ),
                "one_random_control_supported": int(
                    (
                        result["random_control_support_class"]
                        == "ONE_RANDOM_CONTROL_SUPPORTED"
                    ).sum()
                ),
                "random_controls_not_supported": int(
                    (
                        result["random_control_support_class"]
                        == "RANDOM_CONTROLS_NOT_SUPPORTED"
                    ).sum()
                ),
                "min_empirical_p_abs_cohen_d": float(
                    pd.to_numeric(
                        result["empirical_p_abs_cohen_d"], errors="coerce"
                    ).min()
                ),
                "min_empirical_p_auc_separability": float(
                    pd.to_numeric(
                        result["empirical_p_auc_separability"], errors="coerce"
                    ).min()
                ),
            })

            result_frames.append(result)
            control_frames.append(controls)

            print(
                f"[PASS] {ds}/subtype={subtype} "
                f"modules={len(result)} "
                f"both={validation_rows[-1]['both_supported_count']} "
                f"one={validation_rows[-1]['one_supported_count']} "
                f"none={validation_rows[-1]['none_supported_count']} "
                f"controls={len(controls)}"
            )

    validation = pd.DataFrame(validation_rows)
    all_results = pd.concat(result_frames, ignore_index=True)
    all_controls = pd.concat(control_frames, ignore_index=True)
    subtype_summary = pd.DataFrame(subtype_summary_rows)

    if len(all_results) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step320 module-count drift: {len(all_results)} != {EXPECTED_MODULE_COUNT}"
        )
    if all_results["module_instance_id"].duplicated().any():
        raise RuntimeError("Step320 duplicate module_instance_id")

    expected_global_controls = int(
        all_results["status"].astype(str).eq("TESTED").sum() * RANDOM_CONTROLS
    )
    if len(all_controls) != expected_global_controls:
        raise RuntimeError(
            "Global random-control row-count mismatch: "
            f"expected={expected_global_controls}, observed={len(all_controls)}"
        )

    validation.to_csv(outdir / "00_run_validation.csv", index=False)
    all_results.to_csv(
        outdir / "01_module_random_control_results_all.csv", index=False
    )
    subtype_summary.to_csv(
        outdir / "02_subtype_random_control_summary.csv", index=False
    )
    all_controls.to_parquet(
        outdir / "04_random_controls_all.parquet", index=False
    )

    support_candidates = (
        all_results[
            all_results["random_control_support_count"] > 0
        ]
        .sort_values(
            [
                "random_control_support_count",
                "empirical_p_abs_cohen_d",
                "empirical_p_auc_separability",
                "abs_cohen_d",
                "auc_separability",
                "dataset",
                "subtype",
                "module_priority_rank",
            ],
            ascending=[
                False,
                True,
                True,
                False,
                False,
                True,
                True,
                True,
            ],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    support_candidates.to_csv(
        outdir / "05_random_control_support_candidates.csv", index=False
    )

    total_both = int(
        (
            all_results["random_control_support_class"]
            == "BOTH_RANDOM_CONTROLS_SUPPORTED"
        ).sum()
    )
    total_one = int(
        (
            all_results["random_control_support_class"]
            == "ONE_RANDOM_CONTROL_SUPPORTED"
        ).sum()
    )
    total_none = int(
        (
            all_results["random_control_support_class"]
            == "RANDOM_CONTROLS_NOT_SUPPORTED"
        ).sum()
    )

    summary_lines = [
        "# Step320 Multi-Cancer Same-Size Random Controls v1.1",
        "",
        "- Status: **PASS**",
        f"- Datasets: **{', '.join(args.datasets)}**",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        f"- BRCA random-control regression: **{brca_reg['status']}**",
        f"- Frozen modules evaluated: **{len(all_results)}**",
        f"- Random controls per tested module: **{RANDOM_CONTROLS}**",
        f"- Stored random-control rows: **{len(all_controls)}**",
        "- Step300 module boundaries modified: **False**",
        "- Step310 point estimates reproduced: **True**",
        "- Reactome read: **False**",
        "- N1/N1-CF read: **False**",
        "",
        "## Global random-control support counts",
        "",
        f"- BOTH_RANDOM_CONTROLS_SUPPORTED: **{total_both}**",
        f"- ONE_RANDOM_CONTROL_SUPPORTED: **{total_one}**",
        f"- RANDOM_CONTROLS_NOT_SUPPORTED: **{total_none}**",
        "",
        "## Subtype-level summary",
        "",
        subtype_summary.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "Step320 establishes only whether expression separation of "
            "frozen Audit-Core modules exceeds same-size random gene-set "
            "behavior. Reactome pathway context has not yet been evaluated, "
            "so no module should yet be assigned a final mechanism-candidate "
            "class."
        ),
        "",
        "## Next step",
        "",
        (
            "Proceed to Step330 Reactome enrichment on the same frozen "
            "Step300 module gene sets."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    global_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "PASS",
        "datasets": list(args.datasets),
        "frozen_step117": {
            "path": str(step117_path),
            "sha256": step117_sha,
            "function": "validate_modules_expression",
        },
        "upstream": {
            "step300_path": str(step300_dir),
            "step300_manifest_sha256": sha256(
                step300_dir / "run_manifest.json"
            ),
            "step310_path": str(step310_dir),
            "step310_manifest_sha256": sha256(
                step310_dir / "run_manifest.json"
            ),
        },
        "brca_random_control_regression": brca_reg,
        "random_control_policy": {
            "n": RANDOM_CONTROLS,
            "base_seed": BASE_SEED,
            "brca_regression_background": "EXACT_HISTORICAL_STEP117_FULL_AUDIT_PLUS_N1_GRAPH_ALIGNED_EXPRESSION",
            "multicancer_formal_background": "DATASET_EXPRESSION_SUPPORTED_V1",
            "seed_rule": "2024_PLUS_SUBTYPE",
            "sampling": "WITHOUT_REPLACEMENT",
            "matching": "GENE_COUNT_ONLY",
            "background": "DATASET_EXPRESSION_SUPPORTED_V1",
            "empirical_p_threshold": P_THRESHOLD,
        },
        "input_hashes": input_hashes,
        "counts": {
            "subtypes": int(len(validation)),
            "modules": int(len(all_results)),
            "tested_modules": int(
                all_results["status"].astype(str).eq("TESTED").sum()
            ),
            "random_control_rows": int(len(all_controls)),
            "both_supported": total_both,
            "one_supported": total_one,
            "not_supported": total_none,
        },
        "scientific_firewall": {
            "step300_module_boundaries_modified": False,
            "step310_point_estimates_reproduced": True,
            "reactome_read": False,
            "n1_n1cf_read": False,
            "benchmark_reference_map_read": False,
            "fei_read": False,
            "synthetic_truth_read": False,
            "mechanism_candidate_classified": False,
        },
        "v1_1_fix": (
            "BRCA regression now reconstructs the exact historical Step117 "
            "full-audit + frozen-N1 graph-gene expression background; "
            "no scientific change to the formal multi-cancer random-control policy."
        ),
        "next_step": "STEP330_REACTOME_ENRICHMENT",
    }
    write_json(global_manifest, outdir / "run_manifest.json")

    print("=" * 110)
    print("[STEP320] PASS")
    print(f"[SUBTYPES] {len(validation)}")
    print(f"[MODULES] {len(all_results)}")
    print(f"[RANDOM CONTROL ROWS] {len(all_controls)}")
    print(
        "[SUPPORT] "
        f"both={total_both} one={total_one} none={total_none}"
    )
    print(f"[BRCA REGRESSION] {brca_reg['status']}")
    print(f"[OUTPUT] {outdir}")
    print("=" * 110)


if __name__ == "__main__":
    main()
