#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_SUBTYPE_EXPRESSION_SPECIFICITY_V1_0"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP300_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "300_audit_core_module_discovery_v1_1"
)
OUT0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "310_subtype_expression_specificity_v1_0"
)

STEP117_REL = Path("scripts/build_brca_subtype_mechanism_pilot.py")
STEP117_SHA256 = (
    "23416ac5c79202394949996b3c0814e7f741532493eda71c2772b083fd77262b"
)

DATASETS = ["GBM", "LGG", "OV"]
EXPECTED_SUBTYPES = {
    "GBM": [0, 1, 2, 3, 4],
    "LGG": [0, 1, 2],
    "OV": [0, 1, 2, 3],
}
EXPECTED_GENE_COUNTS = {
    "GBM": 71,
    "LGG": 66,
    "OV": 50,
}
EXPECTED_STEP300_MODULES = 58

BRCA_HISTORICAL_ROOT = (
    ROOT0
    / "runs"
    / "BRCA_results_expanded_v1"
    / "37_subtype_mechanism_explanation_v1_1"
    / "subtype_0_pilot"
)
BRCA_EXPR = (
    ROOT0
    / "network_inputs"
    / "BRCA"
    / "tree_grn"
    / "BRCA_expression_102_sample_by_gene.csv"
)
BRCA_LABELS = (
    ROOT0
    / "network_inputs"
    / "BRCA"
    / "tree_grn"
    / "BRCA_sample_labels.csv"
)

EXPR_REGRESSION_NUMERIC_COLUMNS = [
    "module_score_target_mean",
    "module_score_rest_mean",
    "cohen_d",
    "abs_cohen_d",
    "auc_target_high",
    "auc_separability",
    "mannwhitney_u",
    "mannwhitney_p",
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
            f"Expected={STEP117_SHA256}\n"
            f"Observed={observed}"
        )

    spec = importlib.util.spec_from_file_location(
        "frozen_brca_step117_expression",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import frozen Step117")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for fn in [
        "load_expression_and_labels",
        "validate_modules_expression",
    ]:
        if not hasattr(mod, fn):
            raise RuntimeError(
                f"Frozen Step117 missing required function: {fn}"
            )

    return mod, path, observed


def resolve_step300(step300_dir: Path) -> dict[str, Any]:
    mp = step300_dir / "run_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(mp)

    m = json.loads(mp.read_text(encoding="utf-8"))

    if m.get("status") != "PASS":
        raise RuntimeError(
            f"Step300 status is not PASS: {m.get('status')}"
        )
    if m.get("protocol") != (
        "MULTICANCER_AUDIT_CORE_MODULE_DISCOVERY_V1_1"
    ):
        raise RuntimeError(
            f"Unexpected Step300 protocol: {m.get('protocol')}"
        )
    if not m.get("module_boundaries_frozen_after_step300"):
        raise RuntimeError(
            "Step300 did not freeze module boundaries"
        )

    reg = m.get("brca_step117_regression", {})
    if reg.get("status") != "PASS" or reg.get("passed") is not True:
        raise RuntimeError(
            "Step300 BRCA module regression gate did not PASS"
        )

    if int(m.get("module_count_total", -1)) != EXPECTED_STEP300_MODULES:
        raise RuntimeError(
            "Step300 module total drift: "
            f"expected={EXPECTED_STEP300_MODULES}, "
            f"observed={m.get('module_count_total')}"
        )

    fw = m.get("scientific_firewall", {})
    for key in [
        "n1_n1cf_read",
        "benchmark_reference_map_read",
        "fei_read",
        "synthetic_truth_read",
        "expression_values_read",
        "reactome_read",
    ]:
        if fw.get(key) is not False:
            raise RuntimeError(
                f"Unexpected Step300 firewall state: {key}={fw.get(key)}"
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
            f"{path}: expected {expected_n} genes, got {len(genes)}"
        )
    if len(set(genes)) != len(genes):
        raise RuntimeError(
            f"{path}: duplicate formal genes"
        )

    return genes


def module_instance_id(ds: str, subtype: int, module_id: str) -> str:
    return f"{ds}:S{subtype}:{module_id}"


def effect_direction(d: float) -> str:
    if not np.isfinite(d):
        return "UNAVAILABLE"
    if d > 0:
        return "HIGHER_IN_TARGET_SUBTYPE"
    if d < 0:
        return "LOWER_IN_TARGET_SUBTYPE"
    return "NO_DIFFERENCE"


def run_brca_expression_regression(
    step117,
    root: Path,
) -> dict[str, Any]:
    modules_path = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "37_subtype_mechanism_explanation_v1_1"
        / "subtype_0_pilot"
        / "subtype_0_audit_core_modules.csv"
    )
    hist_expr_path = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "37_subtype_mechanism_explanation_v1_1"
        / "subtype_0_pilot"
        / "subtype_0_audit_core_module_expression_validation.csv"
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

    for p in [
        modules_path,
        hist_expr_path,
        expr_path,
        labels_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(
                f"BRCA Step310 regression input missing: {p}"
            )

    modules = pd.read_csv(modules_path)
    historical = pd.read_csv(hist_expr_path)

    graph_genes = set()
    for val in modules["genes"].astype(str):
        graph_genes.update(
            x for x in val.split("|") if x
        )

    expr, labels, diag = step117.load_expression_and_labels(
        expr_path,
        labels_path,
        graph_genes,
    )

    regenerated, controls = step117.validate_modules_expression(
        modules=modules,
        expr=expr,
        labels=labels,
        subtype=0,
        random_controls=0,
        seed=2024,
    )

    if len(controls) != 0:
        raise RuntimeError(
            "Step310 regression unexpectedly produced random controls"
        )

    regen = regenerated.sort_values("module_id").reset_index(drop=True)
    hist = historical.sort_values("module_id").reset_index(drop=True)

    if list(regen["module_id"].astype(str)) != list(
        hist["module_id"].astype(str)
    ):
        raise RuntimeError(
            "BRCA expression regression module IDs differ"
        )

    if "tested_gene_count" not in hist.columns:
        raise RuntimeError(
            "Historical BRCA expression file lacks tested_gene_count"
        )

    tested_match = np.array_equal(
        pd.to_numeric(
            regen["tested_gene_count"],
            errors="raise",
        ).to_numpy(dtype=int),
        pd.to_numeric(
            hist["tested_gene_count"],
            errors="raise",
        ).to_numpy(dtype=int),
    )

    compared = []
    numeric_pass = True

    for c in EXPR_REGRESSION_NUMERIC_COLUMNS:
        if c not in regen.columns or c not in hist.columns:
            continue

        a = pd.to_numeric(
            regen[c],
            errors="coerce",
        ).to_numpy(dtype=float)
        b = pd.to_numeric(
            hist[c],
            errors="coerce",
        ).to_numpy(dtype=float)

        ok = bool(
            np.allclose(
                a,
                b,
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
            )
        )
        compared.append({
            "column": c,
            "passed": ok,
            "max_abs_diff": (
                float(
                    np.nanmax(
                        np.abs(a - b)
                    )
                )
                if np.isfinite(a - b).any()
                else 0.0
            ),
        })
        numeric_pass = numeric_pass and ok

    passed = bool(tested_match and numeric_pass)

    result = {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "subtype": 0,
        "historical_modules_path": str(modules_path),
        "historical_expression_validation_path":
            str(hist_expr_path),
        "expression_path": str(expr_path),
        "labels_path": str(labels_path),
        "historical_modules_sha256": sha256(modules_path),
        "historical_expression_validation_sha256":
            sha256(hist_expr_path),
        "tested_gene_count_match": tested_match,
        "numeric_columns_compared": compared,
        "expression_diagnostics": diag,
        "random_controls_executed": 0,
    }

    if not passed:
        raise RuntimeError(
            "BRCA Step117 expression regression failed"
        )

    return result


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    dst = (
        outdir.parent
        / "_310_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def make_subtype_summary(
    ds: str,
    subtype: int,
    result: pd.DataFrame,
    diag: dict[str, Any],
    step117_sha: str,
) -> str:
    show = [
        "module_instance_id",
        "module_id",
        "gene_count",
        "tested_gene_count",
        "expression_gene_coverage",
        "cohen_d",
        "auc_target_high",
        "auc_separability",
        "mannwhitney_p",
        "effect_direction",
        "small_module_lt5_genes",
    ]
    show = [c for c in show if c in result.columns]

    lines = [
        f"# {ds} subtype {subtype} expression specificity",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        "- Step300 module boundaries modified: **False**",
        "- Same-size random controls: **Not run at Step310**",
        "- Reactome: **Not read**",
        "",
        "## Expression diagnostics",
        "",
    ]
    for k, v in diag.items():
        lines.append(f"- {k}: `{v}`")

    lines += [
        "",
        "## Frozen-module subtype-vs-rest results",
        "",
        result[show].to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "Cohen's d, AUC and Mann-Whitney p describe expression "
            "separation of already-frozen Audit-Core modules. They do not "
            "by themselves establish module-specificity beyond random gene "
            "sets, pathway mechanism, biological truth, or causality."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT0,
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        choices=DATASETS,
    )
    ap.add_argument(
        "--step300-dir",
        type=Path,
        default=STEP300_DIR0,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=OUT0,
    )
    ap.add_argument(
        "--archive-incompatible",
        action="store_true",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step300_dir = args.step300_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory already exists and is non-empty: {outdir}. "
                "Use --archive-incompatible."
            )
        print("[ARCHIVE]", archive_existing(outdir))

    outdir.mkdir(parents=True, exist_ok=True)

    step300 = resolve_step300(step300_dir)
    step117, step117_path, step117_sha = load_step117(root)

    brca_reg = run_brca_expression_regression(
        step117=step117,
        root=root,
    )
    write_json(
        brca_reg,
        outdir / "03_brca_expression_regression.json",
    )

    module_summary_path = step300_dir / "01_module_summary_all.csv"
    if not module_summary_path.is_file():
        raise FileNotFoundError(module_summary_path)

    modules_all = pd.read_csv(module_summary_path)

    if len(modules_all) != EXPECTED_STEP300_MODULES:
        raise RuntimeError(
            f"Expected {EXPECTED_STEP300_MODULES} Step300 modules, "
            f"got {len(modules_all)}"
        )

    required_module_cols = [
        "dataset",
        "subtype",
        "module_instance_id",
        "module_id",
        "module_priority_rank",
        "gene_count",
        "genes",
    ]
    missing = [
        c for c in required_module_cols
        if c not in modules_all.columns
    ]
    if missing:
        raise RuntimeError(
            f"Step300 module summary missing columns: {missing}"
        )

    if modules_all["module_instance_id"].duplicated().any():
        raise RuntimeError(
            "Step300 module_instance_id is not unique"
        )

    validation_rows = []
    result_frames = []
    subtype_summary_rows = []
    input_hashes: dict[str, Any] = {}

    for ds in args.datasets:
        p = formal_paths(root, ds)
        genes = read_formal_genes(
            p["gene_universe"],
            EXPECTED_GENE_COUNTS[ds],
        )
        formal_genes = set(genes)

        for key, path in p.items():
            if not path.is_file():
                raise FileNotFoundError(path)

        input_hashes[ds] = {
            key: {
                "path": str(path.resolve()),
                "sha256": sha256(path),
            }
            for key, path in p.items()
        }

        ds_modules = modules_all[
            modules_all["dataset"].astype(str).eq(ds)
        ].copy()

        observed_subtypes = sorted(
            pd.to_numeric(
                ds_modules["subtype"],
                errors="raise",
            )
            .astype(int)
            .unique()
            .tolist()
        )
        if observed_subtypes != EXPECTED_SUBTYPES[ds]:
            raise RuntimeError(
                f"{ds}: Step300 module subtype roster drift. "
                f"Observed={observed_subtypes}"
            )

        # Pass the full formal expression-supported universe to the exact
        # historical loader. This does not alter module scores, because
        # z-scoring is gene-wise, and it preserves the formally frozen
        # background universe for later Step320 random controls.
        expr, labels, expr_diag = step117.load_expression_and_labels(
            p["expression"],
            p["labels"],
            formal_genes,
        )

        if set(expr.columns) != formal_genes:
            missing_expr = sorted(
                formal_genes - set(expr.columns)
            )
            extra_expr = sorted(
                set(expr.columns) - formal_genes
            )
            raise RuntimeError(
                f"{ds}: aligned expression universe differs from formal "
                f"expression_supported_v1 universe. "
                f"missing={missing_expr}, extra={extra_expr}"
            )

        labels_int = pd.to_numeric(
            labels,
            errors="raise",
        ).astype(int)

        for subtype in EXPECTED_SUBTYPES[ds]:
            m = ds_modules[
                pd.to_numeric(
                    ds_modules["subtype"],
                    errors="raise",
                ).astype(int).eq(subtype)
            ].copy()

            if m.empty:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: no Step300 modules"
                )

            expected_ids = {
                module_instance_id(
                    ds,
                    subtype,
                    str(x),
                )
                for x in m["module_id"].astype(str)
            }
            observed_ids = set(
                m["module_instance_id"].astype(str)
            )
            if observed_ids != expected_ids:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: module_instance_id drift"
                )

            # Exact historical expression scoring, with the random-control
            # loop deliberately disabled.
            expr_result, controls = (
                step117.validate_modules_expression(
                    modules=m,
                    expr=expr,
                    labels=labels_int,
                    subtype=subtype,
                    random_controls=0,
                    seed=2024 + subtype,
                )
            )

            if len(controls) != 0:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: Step310 unexpectedly "
                    "created random controls"
                )

            if len(expr_result) != len(m):
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: expression result/module "
                    f"count mismatch {len(expr_result)} vs {len(m)}"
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
            context_cols = [
                c for c in context_cols if c in m.columns
            ]

            context = m[context_cols].copy()
            res = context.merge(
                expr_result.drop(
                    columns=[
                        "module_priority_rank",
                    ],
                    errors="ignore",
                ),
                on="module_id",
                how="left",
                validate="one_to_one",
            )

            res.insert(0, "dataset", ds)
            res.insert(1, "subtype", subtype)

            res["expression_gene_coverage"] = (
                pd.to_numeric(
                    res["tested_gene_count"],
                    errors="coerce",
                )
                / pd.to_numeric(
                    res["gene_count"],
                    errors="coerce",
                )
            )
            res["effect_direction"] = pd.to_numeric(
                res["cohen_d"],
                errors="coerce",
            ).map(effect_direction)

            res["small_module_lt5_genes"] = (
                pd.to_numeric(
                    res["gene_count"],
                    errors="raise",
                ) < 5
            )
            target_n = int(
                labels_int.eq(subtype).sum()
            )
            rest_n = int(
                (~labels_int.eq(subtype)).sum()
            )
            res["target_subtype_n"] = target_n
            res["rest_n"] = rest_n
            res["small_subtype_lt30"] = target_n < 30
            res["near_small_subtype_30_to_35"] = (
                30 <= target_n <= 35
            )

            # Remove Step117 random-control placeholders from formal Step310
            # output so they cannot be mistaken for evaluated p-values.
            for c in [
                "random_control_n",
                "empirical_p_abs_cohen_d",
                "empirical_p_auc_separability",
            ]:
                if c in res.columns:
                    res = res.drop(columns=[c])

            if not np.allclose(
                pd.to_numeric(
                    res["expression_gene_coverage"],
                    errors="coerce",
                ),
                1.0,
                rtol=0,
                atol=0,
                equal_nan=False,
            ):
                bad = res.loc[
                    ~np.isclose(
                        pd.to_numeric(
                            res["expression_gene_coverage"],
                            errors="coerce",
                        ),
                        1.0,
                    ),
                    [
                        "module_instance_id",
                        "gene_count",
                        "tested_gene_count",
                        "expression_gene_coverage",
                    ],
                ]
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: module expression coverage "
                    "is not 100%:\n"
                    + bad.to_string(index=False)
                )

            subdir = outdir / ds / f"subtype_{subtype}"
            subdir.mkdir(parents=True, exist_ok=True)

            result_path = (
                subdir
                / f"subtype_{subtype}_module_expression_specificity.csv"
            )
            summary_path = subdir / "summary.md"
            manifest_path = subdir / "run_manifest.json"

            res.to_csv(
                result_path,
                index=False,
            )
            summary_path.write_text(
                make_subtype_summary(
                    ds=ds,
                    subtype=subtype,
                    result=res,
                    diag=expr_diag,
                    step117_sha=step117_sha,
                ),
                encoding="utf-8",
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
                    "functions": [
                        "load_expression_and_labels",
                        "validate_modules_expression",
                    ],
                },
                "step300_module_boundaries_modified": False,
                "step300_module_count": int(len(m)),
                "input_hashes": input_hashes[ds],
                "expression_diagnostics": expr_diag,
                "target_subtype_n": target_n,
                "rest_n": rest_n,
                "scientific_firewall": {
                    "random_controls_run": False,
                    "reactome_read": False,
                    "n1_n1cf_read": False,
                    "benchmark_reference_map_read": False,
                    "fei_read": False,
                    "synthetic_truth_read": False,
                },
                "metric_contract": {
                    "gene_standardization":
                        "FROZEN_STEP117_GENEWISE_ZSCORE",
                    "module_score":
                        "MEAN_OF_GENEWISE_ZSCORED_EXPRESSION",
                    "cohen_d":
                        "TARGET_SUBTYPE_MINUS_REST_POOLED_SD",
                    "auc_target_high":
                        "ROC_AUC_TARGET_LABEL_VS_MODULE_SCORE",
                    "auc_separability":
                        "MAX_AUC_OR_1_MINUS_AUC",
                    "mannwhitney":
                        "TWO_SIDED",
                },
                "outputs": {
                    "module_expression_specificity":
                        str(result_path),
                    "summary":
                        str(summary_path),
                },
                "interpretation_boundary": (
                    "Expression separation is descriptive subtype support "
                    "for frozen Audit-Core modules. Random-set specificity, "
                    "pathway context and mechanism-candidate classification "
                    "are not evaluated at Step310."
                ),
            }
            write_json(manifest, manifest_path)

            validation_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "status": "PASS",
                "module_count": int(len(m)),
                "target_n": target_n,
                "rest_n": rest_n,
                "tested_module_count": int(
                    res["status"].astype(str).eq(
                        "TESTED"
                    ).sum()
                ),
                "full_expression_gene_coverage":
                    bool(
                        np.allclose(
                            pd.to_numeric(
                                res["expression_gene_coverage"],
                                errors="coerce",
                            ),
                            1.0,
                        )
                    ),
                "small_subtype_lt30":
                    target_n < 30,
                "near_small_subtype_30_to_35":
                    30 <= target_n <= 35,
                "output_dir": str(subdir),
            })

            subtype_summary_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "module_count": int(len(res)),
                "target_n": target_n,
                "mean_abs_cohen_d": float(
                    pd.to_numeric(
                        res["abs_cohen_d"],
                        errors="coerce",
                    ).mean()
                ),
                "max_abs_cohen_d": float(
                    pd.to_numeric(
                        res["abs_cohen_d"],
                        errors="coerce",
                    ).max()
                ),
                "mean_auc_separability": float(
                    pd.to_numeric(
                        res["auc_separability"],
                        errors="coerce",
                    ).mean()
                ),
                "max_auc_separability": float(
                    pd.to_numeric(
                        res["auc_separability"],
                        errors="coerce",
                    ).max()
                ),
                "mannwhitney_p_lt_0_05_count": int(
                    (
                        pd.to_numeric(
                            res["mannwhitney_p"],
                            errors="coerce",
                        ) < 0.05
                    ).sum()
                ),
                "small_module_lt5_count": int(
                    res["small_module_lt5_genes"].sum()
                ),
            })

            result_frames.append(res)

            print(
                f"[PASS] {ds}/subtype={subtype} "
                f"modules={len(res)} target_n={target_n} "
                f"max|d|={pd.to_numeric(res['abs_cohen_d'], errors='coerce').max():.4f} "
                f"maxAUCsep={pd.to_numeric(res['auc_separability'], errors='coerce').max():.4f}"
            )

    validation = pd.DataFrame(validation_rows)
    all_results = pd.concat(
        result_frames,
        ignore_index=True,
    )
    subtype_summary = pd.DataFrame(
        subtype_summary_rows
    )

    if len(all_results) != EXPECTED_STEP300_MODULES:
        raise RuntimeError(
            "Step310 output module count does not equal frozen Step300 "
            f"count: {len(all_results)}"
        )

    if all_results["module_instance_id"].duplicated().any():
        raise RuntimeError(
            "Step310 produced duplicate module_instance_id values"
        )

    validation.to_csv(
        outdir / "00_run_validation.csv",
        index=False,
    )
    all_results.to_csv(
        outdir / "01_module_expression_specificity_all.csv",
        index=False,
    )
    subtype_summary.to_csv(
        outdir / "02_subtype_expression_summary.csv",
        index=False,
    )

    # Descriptive-only candidate ranking for inspection. This is NOT a
    # mechanism-candidate classifier and does not alter any scientific tier.
    inspection = all_results.copy()
    inspection = inspection.sort_values(
        [
            "abs_cohen_d",
            "auc_separability",
            "mannwhitney_p",
            "dataset",
            "subtype",
            "module_priority_rank",
        ],
        ascending=[
            False,
            False,
            True,
            True,
            True,
            True,
        ],
        kind="mergesort",
    )
    inspection.to_csv(
        outdir / "04_expression_signal_inspection_order.csv",
        index=False,
    )

    summary_lines = [
        "# Step310 Multi-Cancer Subtype-vs-Rest Expression Specificity v1.0",
        "",
        "- Status: **PASS**",
        f"- Datasets: **{', '.join(args.datasets)}**",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        f"- BRCA expression regression: **{brca_reg['status']}**",
        f"- Frozen Step300 modules evaluated: **{len(all_results)}**",
        "- Step300 module boundaries modified: **False**",
        "- Same-size random controls run: **False**",
        "- Reactome read: **False**",
        "- N1/N1-CF read: **False**",
        "",
        "## Subtype-level descriptive summary",
        "",
        subtype_summary.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "Step310 reports expression separation only. A low Mann-Whitney "
            "p-value or large |d|/AUC does not yet establish that a module is "
            "more subtype-specific than random same-size gene sets. That "
            "question is reserved for Step320."
        ),
        "",
        "## Next step",
        "",
        (
            "Proceed to Step320 using the same frozen module sets and the "
            "same formal expression_supported_v1 background, with the exact "
            "historical Step117 same-size random-control procedure "
            "(n=1000, seed=2024+subtype)."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    global_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "PASS",
        "datasets": list(args.datasets),
        "frozen_step117": {
            "path": str(step117_path),
            "sha256": step117_sha,
        },
        "step300": {
            "path": str(step300_dir),
            "manifest_sha256": sha256(
                step300_dir / "run_manifest.json"
            ),
            "module_count": int(
                step300.get("module_count_total")
            ),
        },
        "brca_expression_regression": brca_reg,
        "input_hashes": input_hashes,
        "counts": {
            "subtypes": int(len(validation)),
            "modules": int(len(all_results)),
            "tested_modules": int(
                all_results["status"].astype(str).eq(
                    "TESTED"
                ).sum()
            ),
        },
        "scientific_firewall": {
            "step300_module_boundaries_modified": False,
            "random_controls_run": False,
            "reactome_read": False,
            "n1_n1cf_read": False,
            "benchmark_reference_map_read": False,
            "fei_read": False,
            "synthetic_truth_read": False,
        },
        "next_step": (
            "STEP320_SAME_SIZE_RANDOM_CONTROLS"
        ),
    }
    write_json(
        global_manifest,
        outdir / "run_manifest.json",
    )

    print("=" * 110)
    print("[STEP310] PASS")
    print(f"[SUBTYPES] {len(validation)}")
    print(f"[MODULES] {len(all_results)}")
    print(f"[BRCA REGRESSION] {brca_reg['status']}")
    print(f"[OUTPUT] {outdir}")
    print("=" * 110)


if __name__ == "__main__":
    main()
