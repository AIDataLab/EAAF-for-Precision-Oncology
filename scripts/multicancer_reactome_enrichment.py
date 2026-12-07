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


PROTOCOL = "MULTICANCER_REACTOME_ENRICHMENT_V1_0"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP300_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "300_audit_core_module_discovery_v1_1"
)
STEP320_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "320_same_size_random_controls_v1_1"
)
OUT0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "330_reactome_enrichment_v1_0"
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
EXPECTED_GENE_COUNTS = {"GBM": 71, "LGG": 66, "OV": 50}
EXPECTED_MODULE_COUNT = 58
FDR_THRESHOLD = 0.05

REACTOME_CANDIDATES = [
    Path(
        "/data/WJR/gesubnet_agent/"
        "1_native_gen_network_explainer/"
        "04_biological_validation/"
        "external_databases/reatcome/ReactomePathways.gmt"
    ),
    Path(
        "/data/WJR/gesubnet_agent/"
        "1_native_gen_network_explainer/"
        "04_biological_validation/"
        "external_databases/reactome/ReactomePathways.gmt"
    ),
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


def first_file(paths: list[Path], label: str) -> Path:
    for p in paths:
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(label + "\n" + "\n".join(map(str, paths)))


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
        "frozen_brca_step117_reactome",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen Step117: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = [
        "build_subtype_evidence_sources",
        "load_expression_and_labels",
        "read_reactome_gmt",
        "enrich_modules_reactome",
    ]
    missing = [x for x in required if not hasattr(mod, x)]
    if missing:
        raise RuntimeError(
            f"Frozen Step117 lacks required functions: {missing}"
        )
    return mod, path, observed


def load_manifest(path: Path, expected_protocol: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("status") != "PASS":
        raise RuntimeError(
            f"{path}: upstream status is not PASS: {m.get('status')}"
        )
    if m.get("protocol") != expected_protocol:
        raise RuntimeError(
            f"{path}: protocol mismatch. "
            f"expected={expected_protocol}, observed={m.get('protocol')}"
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
            f"{path}: expected {expected_n} genes, observed={len(genes)}"
        )
    if len(genes) != len(set(genes)):
        raise RuntimeError(f"{path}: duplicate formal genes")
    return genes


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = (
        outdir.parent
        / "_330_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def normalize_enrichment_for_compare(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "module_id",
        "pathway",
        "module_gene_count",
        "background_gene_count",
        "pathway_background_gene_count",
        "overlap_count",
        "overlap_genes",
        "p_value",
        "fdr_bh",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Enrichment regression table missing columns: {missing}"
        )

    out = df[required].copy()
    for c in [
        "module_gene_count",
        "background_gene_count",
        "pathway_background_gene_count",
        "overlap_count",
    ]:
        out[c] = pd.to_numeric(out[c], errors="raise").astype(int)

    for c in ["p_value", "fdr_bh"]:
        out[c] = pd.to_numeric(out[c], errors="raise").astype(float)

    for c in ["module_id", "pathway", "overlap_genes"]:
        out[c] = out[c].fillna("").astype(str)

    return out.sort_values(
        ["module_id", "fdr_bh", "p_value", "overlap_count", "pathway"],
        ascending=[True, True, True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def run_brca_reactome_regression(
    step117,
    root: Path,
    reactome_path: Path,
) -> dict[str, Any]:
    hist_root = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "37_subtype_mechanism_explanation_v1_1"
        / "subtype_0_pilot"
    )
    modules_path = hist_root / "subtype_0_audit_core_modules.csv"
    historical_enrich_path = (
        hist_root / "subtype_0_audit_core_reactome_enrichment.csv"
    )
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
        historical_enrich_path,
        full_audit_path,
        n1_cf_path,
        expr_path,
        labels_path,
        reactome_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(
                f"BRCA Step330 regression input missing: {p}"
            )

    modules = pd.read_csv(modules_path)
    historical = pd.read_csv(historical_enrich_path)

    # Exact historical Step117 background reconstruction:
    # full-audit subtype genes UNION frozen N1 genes -> expression alignment.
    final = pd.read_parquet(full_audit_path)
    n1 = pd.read_parquet(n1_cf_path)
    audit_edges, n1_agg, source_qc = (
        step117.build_subtype_evidence_sources(
            final=final,
            n1=n1,
            subtype=0,
        )
    )

    graph_genes = (
        set(audit_edges["skeleton_gene_a"].astype(str))
        | set(audit_edges["skeleton_gene_b"].astype(str))
        | set(
            n1_agg.get(
                "skeleton_gene_a",
                pd.Series(dtype=str),
            ).astype(str)
        )
        | set(
            n1_agg.get(
                "skeleton_gene_b",
                pd.Series(dtype=str),
            ).astype(str)
        )
    )

    expr, labels, expr_diag = (
        step117.load_expression_and_labels(
            expr_path,
            labels_path,
            graph_genes,
        )
    )

    pathways = step117.read_reactome_gmt(
        reactome_path
    )
    background = set(expr.columns)

    regenerated = step117.enrich_modules_reactome(
        modules=modules,
        pathways=pathways,
        background=background,
    )

    regen = normalize_enrichment_for_compare(
        regenerated
    )
    hist = normalize_enrichment_for_compare(
        historical
    )

    structure_cols = [
        "module_id",
        "pathway",
        "module_gene_count",
        "background_gene_count",
        "pathway_background_gene_count",
        "overlap_count",
        "overlap_genes",
    ]
    structure_pass = regen[
        structure_cols
    ].equals(hist[structure_cols])

    numeric_diag = []
    numeric_pass = True
    if len(regen) != len(hist):
        numeric_pass = False
    else:
        for c in ["p_value", "fdr_bh"]:
            x = regen[c].to_numpy(dtype=float)
            y = hist[c].to_numpy(dtype=float)
            ok = bool(
                np.allclose(
                    x,
                    y,
                    rtol=1e-10,
                    atol=1e-12,
                    equal_nan=True,
                )
            )
            diff = np.abs(x - y)
            finite = np.isfinite(diff)
            numeric_diag.append({
                "column": c,
                "passed": ok,
                "max_abs_diff": (
                    float(diff[finite].max())
                    if finite.any()
                    else 0.0
                ),
            })
            numeric_pass = numeric_pass and ok

    passed = bool(
        len(regen) == len(hist)
        and structure_pass
        and numeric_pass
    )

    result = {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "subtype": 0,
        "historical_modules_path":
            str(modules_path),
        "historical_enrichment_path":
            str(historical_enrich_path),
        "historical_enrichment_sha256":
            sha256(historical_enrich_path),
        "reactome_path":
            str(reactome_path),
        "reactome_sha256":
            sha256(reactome_path),
        "historical_background_reconstruction": {
            "full_audit_path":
                str(full_audit_path),
            "full_audit_sha256":
                sha256(full_audit_path),
            "n1_cf_path":
                str(n1_cf_path),
            "n1_cf_sha256":
                sha256(n1_cf_path),
            "graph_gene_count_before_expression_alignment":
                int(len(graph_genes)),
            "aligned_reactome_background_gene_count":
                int(len(background)),
            "source_qc":
                source_qc,
            "expression_diagnostics":
                expr_diag,
            "background_rule":
                "EXACT_STEP117_FULL_AUDIT_PLUS_FROZEN_N1_GRAPH_GENES_THEN_EXPRESSION_ALIGNMENT",
        },
        "regenerated_enrichment_rows":
            int(len(regen)),
        "historical_enrichment_rows":
            int(len(hist)),
        "structure_pass":
            bool(structure_pass),
        "numeric_diagnostics":
            numeric_diag,
    }

    if not passed:
        raise RuntimeError(
            "BRCA Step117 Reactome regression failed"
        )

    return result


def build_module_reactome_summary(
    modules: pd.DataFrame,
    enrichment: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for m in modules.itertuples(index=False):
        mid = str(m.module_id)

        if enrichment.empty:
            e = enrichment.copy()
        else:
            e = enrichment[
                enrichment["module_id"].astype(str).eq(mid)
            ].copy()

        sig = (
            e[
                pd.to_numeric(
                    e["fdr_bh"],
                    errors="coerce",
                ) <= FDR_THRESHOLD
            ].copy()
            if not e.empty
            else e
        )

        top = (
            e.sort_values(
                ["fdr_bh", "p_value", "overlap_count", "pathway"],
                ascending=[True, True, False, True],
                kind="mergesort",
            ).iloc[0]
            if not e.empty
            else None
        )

        top_sig = (
            sig.sort_values(
                ["fdr_bh", "p_value", "overlap_count", "pathway"],
                ascending=[True, True, False, True],
                kind="mergesort",
            ).iloc[0]
            if not sig.empty
            else None
        )

        rows.append({
            "module_instance_id":
                str(m.module_instance_id),
            "module_id":
                mid,
            "module_priority_rank":
                int(m.module_priority_rank),
            "gene_count":
                int(m.gene_count),
            "genes":
                str(m.genes),
            "reactome_output_row_count":
                int(len(e)),
            "significant_reactome_pathway_count":
                int(len(sig)),
            "pathway_supported":
                bool(len(sig) > 0),
            "best_pathway":
                (
                    str(top["pathway"])
                    if top is not None
                    else ""
                ),
            "best_fdr_bh":
                (
                    float(top["fdr_bh"])
                    if top is not None
                    else np.nan
                ),
            "best_overlap_count":
                (
                    int(top["overlap_count"])
                    if top is not None
                    else 0
                ),
            "best_overlap_genes":
                (
                    str(top["overlap_genes"])
                    if top is not None
                    else ""
                ),
            "best_significant_pathway":
                (
                    str(top_sig["pathway"])
                    if top_sig is not None
                    else ""
                ),
            "best_significant_fdr_bh":
                (
                    float(top_sig["fdr_bh"])
                    if top_sig is not None
                    else np.nan
                ),
            "best_significant_overlap_count":
                (
                    int(top_sig["overlap_count"])
                    if top_sig is not None
                    else 0
                ),
            "best_significant_overlap_genes":
                (
                    str(top_sig["overlap_genes"])
                    if top_sig is not None
                    else ""
                ),
        })

    return pd.DataFrame(rows)


def make_subtype_summary(
    ds: str,
    subtype: int,
    module_summary: pd.DataFrame,
    enrichment: pd.DataFrame,
    background_n: int,
    step117_sha: str,
) -> str:
    show = [
        "module_instance_id",
        "module_id",
        "gene_count",
        "significant_reactome_pathway_count",
        "pathway_supported",
        "best_significant_pathway",
        "best_significant_fdr_bh",
        "best_significant_overlap_count",
    ]
    show = [
        c for c in show
        if c in module_summary.columns
    ]

    lines = [
        f"# {ds} subtype {subtype} Reactome enrichment",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        f"- Formal Reactome background genes: **{background_n}**",
        f"- FDR threshold: **{FDR_THRESHOLD}**",
        "- Step300 module boundaries modified: **False**",
        "- Step320 support used to select modules: **False**",
        "- N1/N1-CF read for this dataset: **False**",
        "",
        "## Module-level pathway summary",
        "",
        module_summary[show].to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "Reactome enrichment supplies pathway context for frozen "
            "Audit-Core modules. A significant pathway does not by itself "
            "establish subtype-specificity or causal regulation; Step340 "
            "will combine pathway support with the already-frozen Step320 "
            "random-control support classes."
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
        "--step320-dir",
        type=Path,
        default=STEP320_DIR0,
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
    step320_dir = args.step320_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory is non-empty: {outdir}. "
                "Use --archive-incompatible."
            )
        print(
            "[ARCHIVE]",
            archive_existing(outdir),
        )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    step300 = load_manifest(
        step300_dir / "run_manifest.json",
        "MULTICANCER_AUDIT_CORE_MODULE_DISCOVERY_V1_1",
    )
    step320 = load_manifest(
        step320_dir / "run_manifest.json",
        "MULTICANCER_SAME_SIZE_RANDOM_CONTROLS_V1_1",
    )

    if int(
        step300.get(
            "module_count_total",
            -1,
        )
    ) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            "Step300 module count drift"
        )

    if int(
        step320.get(
            "counts",
            {},
        ).get(
            "modules",
            -1,
        )
    ) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            "Step320 module count drift"
        )

    fw320 = step320.get(
        "scientific_firewall",
        {},
    )

    if fw320.get(
        "step300_module_boundaries_modified"
    ) is not False:
        raise RuntimeError(
            "Step320 reports modified module boundaries"
        )

    if fw320.get(
        "reactome_read"
    ) is not False:
        raise RuntimeError(
            "Step320 unexpectedly read Reactome"
        )

    step117, step117_path, step117_sha = (
        load_step117(root)
    )

    reactome_path = first_file(
        REACTOME_CANDIDATES,
        "ReactomePathways.gmt",
    )

    pathways = step117.read_reactome_gmt(
        reactome_path
    )

    if not pathways:
        raise RuntimeError(
            "Reactome GMT produced zero pathways"
        )

    brca_reg = run_brca_reactome_regression(
        step117=step117,
        root=root,
        reactome_path=reactome_path,
    )

    write_json(
        brca_reg,
        outdir / "04_brca_reactome_regression.json",
    )

    modules_path = (
        step300_dir
        / "01_module_summary_all.csv"
    )

    if not modules_path.is_file():
        raise FileNotFoundError(
            modules_path
        )

    modules_all = pd.read_csv(
        modules_path
    )

    if len(modules_all) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            f"Step300 modules={len(modules_all)} "
            f"!= {EXPECTED_MODULE_COUNT}"
        )

    if modules_all[
        "module_instance_id"
    ].duplicated().any():
        raise RuntimeError(
            "Step300 module_instance_id is not unique"
        )

    validation_rows = []
    enrichment_frames = []
    module_summary_frames = []
    subtype_summary_rows = []
    input_hashes: dict[str, Any] = {}

    for ds in args.datasets:
        p = formal_paths(
            root,
            ds,
        )

        for path in p.values():
            if not path.is_file():
                raise FileNotFoundError(
                    path
                )

        genes = read_formal_genes(
            p["gene_universe"],
            EXPECTED_GENE_COUNTS[ds],
        )
        formal_background = set(genes)

        # Defensive check that formal expression columns equal the frozen
        # expression-supported gene universe. Values are not used for enrichment.
        expr_raw = pd.read_csv(
            p["expression"]
        )
        expr_gene_cols = {
            str(c).strip().upper()
            for c in expr_raw.columns
            if str(c).strip().upper()
            in formal_background
        }

        if expr_gene_cols != formal_background:
            raise RuntimeError(
                f"{ds}: expression-supported gene-universe mismatch. "
                f"missing={sorted(formal_background - expr_gene_cols)}"
            )

        input_hashes[ds] = {
            "gene_universe": {
                "path":
                    str(
                        p["gene_universe"].resolve()
                    ),
                "sha256":
                    sha256(
                        p["gene_universe"]
                    ),
            },
            "expression": {
                "path":
                    str(
                        p["expression"].resolve()
                    ),
                "sha256":
                    sha256(
                        p["expression"]
                    ),
            },
        }

        ds_modules = modules_all[
            modules_all[
                "dataset"
            ].astype(str).eq(ds)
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
                f"{ds}: Step300 subtype roster drift: "
                f"{observed_subtypes}"
            )

        for subtype in EXPECTED_SUBTYPES[ds]:
            modules = ds_modules[
                pd.to_numeric(
                    ds_modules["subtype"],
                    errors="raise",
                )
                .astype(int)
                .eq(subtype)
            ].copy()

            modules = modules.sort_values(
                "module_priority_rank",
                kind="mergesort",
            ).reset_index(drop=True)

            if modules.empty:
                raise RuntimeError(
                    f"{ds}/subtype={subtype}: no modules"
                )

            # Every module gene must be inside the frozen formal background.
            for row in modules.itertuples(index=False):
                mg = {
                    x
                    for x in str(row.genes).split("|")
                    if x
                }
                outside = sorted(
                    mg - formal_background
                )
                if outside:
                    raise RuntimeError(
                        f"{ds}/subtype={subtype}/{row.module_id}: "
                        f"module genes outside formal background: {outside}"
                    )

            # Exact historical Step117 enrichment function.
            enrichment = (
                step117.enrich_modules_reactome(
                    modules=modules,
                    pathways=pathways,
                    background=formal_background,
                )
            )

            if enrichment.empty:
                enrichment = pd.DataFrame(
                    columns=[
                        "module_id",
                        "module_priority_rank",
                        "pathway",
                        "module_gene_count",
                        "background_gene_count",
                        "pathway_background_gene_count",
                        "overlap_count",
                        "overlap_genes",
                        "p_value",
                        "fdr_bh",
                    ]
                )

            id_map = dict(
                zip(
                    modules["module_id"].astype(str),
                    modules[
                        "module_instance_id"
                    ].astype(str),
                )
            )

            if not enrichment.empty:
                enrichment = enrichment.copy()
                enrichment.insert(
                    0,
                    "dataset",
                    ds,
                )
                enrichment.insert(
                    1,
                    "subtype",
                    subtype,
                )
                enrichment.insert(
                    2,
                    "module_instance_id",
                    enrichment[
                        "module_id"
                    ].astype(str).map(
                        id_map
                    ),
                )

            module_summary = (
                build_module_reactome_summary(
                    modules=modules,
                    enrichment=enrichment,
                )
            )
            module_summary.insert(
                0,
                "dataset",
                ds,
            )
            module_summary.insert(
                1,
                "subtype",
                subtype,
            )

            significant = (
                enrichment[
                    pd.to_numeric(
                        enrichment[
                            "fdr_bh"
                        ],
                        errors="coerce",
                    ) <= FDR_THRESHOLD
                ].copy()
                if not enrichment.empty
                else enrichment.copy()
            )

            subdir = (
                outdir
                / ds
                / f"subtype_{subtype}"
            )
            subdir.mkdir(
                parents=True,
                exist_ok=True,
            )

            enrichment_path = (
                subdir
                / f"subtype_{subtype}_reactome_enrichment.csv"
            )
            module_summary_path = (
                subdir
                / f"subtype_{subtype}_module_reactome_summary.csv"
            )
            summary_path = (
                subdir / "summary.md"
            )
            manifest_path = (
                subdir / "run_manifest.json"
            )

            enrichment.to_csv(
                enrichment_path,
                index=False,
            )
            module_summary.to_csv(
                module_summary_path,
                index=False,
            )

            summary_path.write_text(
                make_subtype_summary(
                    ds=ds,
                    subtype=subtype,
                    module_summary=module_summary,
                    enrichment=enrichment,
                    background_n=len(
                        formal_background
                    ),
                    step117_sha=step117_sha,
                ),
                encoding="utf-8",
            )

            pathway_supported_count = int(
                module_summary[
                    "pathway_supported"
                ]
                .fillna(False)
                .astype(bool)
                .sum()
            )

            manifest = {
                "protocol": PROTOCOL,
                "created_at_utc": utc_now(),
                "status": "PASS",
                "dataset": ds,
                "subtype": subtype,
                "frozen_step117": {
                    "path":
                        str(step117_path),
                    "sha256":
                        step117_sha,
                    "functions": [
                        "read_reactome_gmt",
                        "enrich_modules_reactome",
                    ],
                },
                "reactome": {
                    "path":
                        str(reactome_path),
                    "sha256":
                        sha256(
                            reactome_path
                        ),
                    "pathway_count":
                        int(len(pathways)),
                    "fdr_threshold":
                        FDR_THRESHOLD,
                },
                "background_policy": {
                    "type":
                        "DATASET_EXPRESSION_SUPPORTED_V1",
                    "gene_count":
                        int(
                            len(
                                formal_background
                            )
                        ),
                    "bh_scope":
                        "WITHIN_MODULE_ACROSS_ALL_TESTED_REACTOME_PATHWAYS_K_GE_2",
                    "output_overlap_filter":
                        "OVERLAP_COUNT_GE_2_AFTER_BH",
                },
                "counts": {
                    "modules":
                        int(len(modules)),
                    "enrichment_rows":
                        int(
                            len(
                                enrichment
                            )
                        ),
                    "significant_enrichment_rows":
                        int(
                            len(
                                significant
                            )
                        ),
                    "pathway_supported_modules":
                        pathway_supported_count,
                },
                "scientific_firewall": {
                    "step300_module_boundaries_modified":
                        False,
                    "step320_used_to_select_modules":
                        False,
                    "n1_n1cf_read":
                        False,
                    "benchmark_reference_map_read":
                        False,
                    "fei_read":
                        False,
                    "synthetic_truth_read":
                        False,
                    "literature_read":
                        False,
                    "mechanism_candidate_classified":
                        False,
                },
                "outputs": {
                    "reactome_enrichment":
                        str(
                            enrichment_path
                        ),
                    "module_reactome_summary":
                        str(
                            module_summary_path
                        ),
                    "summary":
                        str(
                            summary_path
                        ),
                },
                "interpretation_boundary": (
                    "Reactome enrichment is pathway context for frozen "
                    "Audit-Core modules and is not by itself proof of "
                    "subtype specificity, causal regulation, or experimental truth."
                ),
            }

            write_json(
                manifest,
                manifest_path,
            )

            validation_rows.append({
                "dataset":
                    ds,
                "subtype":
                    subtype,
                "status":
                    "PASS",
                "module_count":
                    int(
                        len(
                            modules
                        )
                    ),
                "formal_background_gene_count":
                    int(
                        len(
                            formal_background
                        )
                    ),
                "enrichment_rows":
                    int(
                        len(
                            enrichment
                        )
                    ),
                "significant_enrichment_rows":
                    int(
                        len(
                            significant
                        )
                    ),
                "pathway_supported_modules":
                    pathway_supported_count,
                "output_dir":
                    str(
                        subdir
                    ),
            })

            subtype_summary_rows.append({
                "dataset":
                    ds,
                "subtype":
                    subtype,
                "module_count":
                    int(
                        len(
                            modules
                        )
                    ),
                "pathway_supported_modules":
                    pathway_supported_count,
                "pathway_unsupported_modules":
                    int(
                        len(
                            modules
                        )
                    ) - pathway_supported_count,
                "significant_reactome_pathway_rows":
                    int(
                        len(
                            significant
                        )
                    ),
                "best_fdr_bh":
                    (
                        float(
                            pd.to_numeric(
                                enrichment[
                                    "fdr_bh"
                                ],
                                errors="coerce",
                            ).min()
                        )
                        if not enrichment.empty
                        else np.nan
                    ),
            })

            enrichment_frames.append(
                enrichment
            )
            module_summary_frames.append(
                module_summary
            )

            print(
                f"[PASS] {ds}/subtype={subtype} "
                f"modules={len(modules)} "
                f"pathway_supported={pathway_supported_count} "
                f"significant_rows={len(significant)}"
            )

    validation = pd.DataFrame(
        validation_rows
    )

    all_enrichment = pd.concat(
        enrichment_frames,
        ignore_index=True,
    )

    all_module_summary = pd.concat(
        module_summary_frames,
        ignore_index=True,
    )

    subtype_summary = pd.DataFrame(
        subtype_summary_rows
    )

    if len(
        all_module_summary
    ) != EXPECTED_MODULE_COUNT:
        raise RuntimeError(
            "Step330 module summary count drift: "
            f"{len(all_module_summary)} != {EXPECTED_MODULE_COUNT}"
        )

    if all_module_summary[
        "module_instance_id"
    ].duplicated().any():
        raise RuntimeError(
            "Step330 duplicate module_instance_id"
        )

    significant_all = (
        all_enrichment[
            pd.to_numeric(
                all_enrichment[
                    "fdr_bh"
                ],
                errors="coerce",
            ) <= FDR_THRESHOLD
        ].copy()
        if not all_enrichment.empty
        else all_enrichment.copy()
    )

    top_per_module = (
        all_enrichment
        .sort_values(
            [
                "dataset",
                "subtype",
                "module_instance_id",
                "fdr_bh",
                "p_value",
                "overlap_count",
                "pathway",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                True,
                False,
                True,
            ],
            kind="mergesort",
        )
        .groupby(
            "module_instance_id",
            sort=False,
            as_index=False,
        )
        .head(1)
        .reset_index(drop=True)
        if not all_enrichment.empty
        else all_enrichment.copy()
    )

    validation.to_csv(
        outdir
        / "00_run_validation.csv",
        index=False,
    )

    all_enrichment.to_csv(
        outdir
        / "01_reactome_enrichment_all.csv",
        index=False,
    )

    all_module_summary.to_csv(
        outdir
        / "02_module_reactome_summary.csv",
        index=False,
    )

    subtype_summary.to_csv(
        outdir
        / "03_subtype_reactome_summary.csv",
        index=False,
    )

    significant_all.to_csv(
        outdir
        / "05_significant_reactome_enrichment.csv",
        index=False,
    )

    top_per_module.to_csv(
        outdir
        / "06_top_reactome_per_module.csv",
        index=False,
    )

    pathway_supported_total = int(
        all_module_summary[
            "pathway_supported"
        ]
        .fillna(False)
        .astype(bool)
        .sum()
    )

    summary_lines = [
        "# Step330 Multi-Cancer Reactome Enrichment v1.0",
        "",
        "- Status: **PASS**",
        f"- Datasets: **{', '.join(args.datasets)}**",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        f"- BRCA Reactome regression: **{brca_reg['status']}**",
        f"- Frozen modules evaluated: **{len(all_module_summary)}**",
        f"- Pathway-supported modules (FDR <= {FDR_THRESHOLD}): **{pathway_supported_total}**",
        f"- Significant Reactome rows: **{len(significant_all)}**",
        "- Step300 module boundaries modified: **False**",
        "- Step320 support used to select modules: **False**",
        "- N1/N1-CF read for GBM/LGG/OV: **False**",
        "",
        "## Subtype-level summary",
        "",
        subtype_summary.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "Step330 supplies Reactome pathway context only. Random-control "
            "support and pathway support remain separate evidence axes until "
            "Step340. A significant pathway is not by itself a subtype-specific "
            "mechanism claim."
        ),
        "",
        "## Next step",
        "",
        (
            "Proceed to Step340. Join Step320 random-control support to Step330 "
            "pathway support by immutable module_instance_id and apply the "
            "frozen BRCA rule-based mechanism-candidate classes."
        ),
        "",
    ]

    (
        outdir / "summary.md"
    ).write_text(
        "\n".join(
            summary_lines
        ),
        encoding="utf-8",
    )

    global_manifest = {
        "protocol":
            PROTOCOL,
        "created_at_utc":
            utc_now(),
        "status":
            "PASS",
        "datasets":
            list(
                args.datasets
            ),
        "frozen_step117": {
            "path":
                str(
                    step117_path
                ),
            "sha256":
                step117_sha,
            "functions": [
                "read_reactome_gmt",
                "enrich_modules_reactome",
            ],
        },
        "upstream": {
            "step300_path":
                str(
                    step300_dir
                ),
            "step300_manifest_sha256":
                sha256(
                    step300_dir
                    / "run_manifest.json"
                ),
            "step320_path":
                str(
                    step320_dir
                ),
            "step320_manifest_sha256":
                sha256(
                    step320_dir
                    / "run_manifest.json"
                ),
        },
        "brca_reactome_regression":
            brca_reg,
        "reactome": {
            "path":
                str(
                    reactome_path
                ),
            "sha256":
                sha256(
                    reactome_path
                ),
            "pathway_count":
                int(
                    len(
                        pathways
                    )
                ),
            "fdr_threshold":
                FDR_THRESHOLD,
        },
        "background_policy": {
            "multicancer_formal_background":
                "DATASET_EXPRESSION_SUPPORTED_V1",
            "expected_gene_counts":
                EXPECTED_GENE_COUNTS,
            "brca_regression_background":
                "EXACT_HISTORICAL_STEP117_FULL_AUDIT_PLUS_N1_GRAPH_ALIGNED_EXPRESSION",
            "bh_scope":
                "WITHIN_MODULE_ACROSS_ALL_TESTED_REACTOME_PATHWAYS_K_GE_2",
            "output_overlap_filter":
                "OVERLAP_COUNT_GE_2_AFTER_BH",
        },
        "input_hashes":
            input_hashes,
        "counts": {
            "subtypes":
                int(
                    len(
                        validation
                    )
                ),
            "modules":
                int(
                    len(
                        all_module_summary
                    )
                ),
            "pathway_supported_modules":
                pathway_supported_total,
            "significant_reactome_rows":
                int(
                    len(
                        significant_all
                    )
                ),
            "all_enrichment_rows":
                int(
                    len(
                        all_enrichment
                    )
                ),
        },
        "scientific_firewall": {
            "step300_module_boundaries_modified":
                False,
            "step320_used_to_select_modules":
                False,
            "n1_n1cf_read_for_multicancer":
                False,
            "benchmark_reference_map_read":
                False,
            "fei_read":
                False,
            "synthetic_truth_read":
                False,
            "literature_read":
                False,
            "mechanism_candidate_classified":
                False,
        },
        "next_step":
            "STEP340_RULE_BASED_MECHANISM_CANDIDATE_CLASSIFICATION",
    }

    write_json(
        global_manifest,
        outdir / "run_manifest.json",
    )

    print("=" * 110)
    print("[STEP330] PASS")
    print(f"[SUBTYPES] {len(validation)}")
    print(f"[MODULES] {len(all_module_summary)}")
    print(
        f"[PATHWAY SUPPORTED MODULES] {pathway_supported_total}"
    )
    print(
        f"[SIGNIFICANT REACTOME ROWS] {len(significant_all)}"
    )
    print(
        f"[BRCA REGRESSION] {brca_reg['status']}"
    )
    print(f"[OUTPUT] {outdir}")
    print("=" * 110)


if __name__ == "__main__":
    main()
