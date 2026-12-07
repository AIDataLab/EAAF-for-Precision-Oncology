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


PROTOCOL = "MULTICANCER_AUDIT_CORE_MODULE_DISCOVERY_V1_1"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
OUT0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "300_audit_core_module_discovery_v1_1"
)

STEP290_DIR0 = (
    ROOT0
    / "runs"
    / "multicancer_mechanism"
    / "290_mechanism_portability_preflight_v1_1"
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

PRIMARY = "PRIMARY_MECHANISM_CANDIDATE"
SECONDARY = "SECONDARY_MECHANISM_CANDIDATE"

RANKING_CRITICAL_COLUMNS = [
    "cross_family_computational_support",
    "qualified_any_external_support",
]

BRCA_FINAL = (
    ROOT0
    / "runs"
    / "BRCA_results_expanded_v1"
    / "34_expanded10_full_audit_baseline_v1_0"
    / "05_final_integration"
    / "final_audited_edges.parquet"
)
BRCA_HISTORICAL_MODULES = (
    ROOT0
    / "runs"
    / "BRCA_results_expanded_v1"
    / "37_subtype_mechanism_explanation_v1_1"
    / "subtype_0_pilot"
    / "subtype_0_audit_core_modules.csv"
)

BRCA_REGRESSION_COLUMNS = [
    "module_id",
    "module_priority_rank",
    "gene_count",
    "edge_count",
    "genes",
    "primary_edge_count",
    "secondary_edge_count",
    "audit_cross_family_edge_count",
    "audit_external_supported_edge_count",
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


def canonical_json_hash(obj: Any) -> str:
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_frozen_step117(root: Path):
    path = (root / STEP117_REL).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen Step117 source is missing: {path}"
        )

    observed = sha256(path)
    if observed != STEP117_SHA256:
        raise RuntimeError(
            "Frozen Step117 SHA256 mismatch.\n"
            f"Expected: {STEP117_SHA256}\n"
            f"Observed: {observed}\n"
            f"Path: {path}"
        )

    spec = importlib.util.spec_from_file_location(
        "frozen_brca_step117",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen Step117: {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = [
        "ensure_pair_columns",
        "discover_audit_core_modules",
        "as_bool_series",
    ]
    missing = [x for x in required if not hasattr(mod, x)]
    if missing:
        raise RuntimeError(
            f"Frozen Step117 lacks required functions: {missing}"
        )

    return mod, path, observed


def resolve_step290(step290_dir: Path) -> dict[str, Any]:
    mp = step290_dir / "run_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(
            f"Step290 v1.1 manifest missing: {mp}"
        )
    m = json.loads(mp.read_text(encoding="utf-8"))

    if m.get("status") != "PASS_READY_FOR_STEP300":
        raise RuntimeError(
            "Step290 v1.1 is not ready for Step300: "
            f"{m.get('status')}"
        )

    if m.get("protocol") != (
        "MULTICANCER_MECHANISM_PORTABILITY_PREFLIGHT_V1_1"
    ):
        raise RuntimeError(
            f"Unexpected Step290 protocol: {m.get('protocol')}"
        )

    if not m.get("historical_brca_mechanism_source_found"):
        raise RuntimeError(
            "Step290 did not validate the exact frozen BRCA Step117 source."
        )

    formal = m.get("formal_input_policy", {})
    if formal.get("expression_and_labels") != "expression_supported_v1":
        raise RuntimeError(
            "Step290 formal expression policy is not expression_supported_v1"
        )
    if formal.get("gene_universe") != "expression_supported_v1":
        raise RuntimeError(
            "Step290 formal gene-universe policy is not expression_supported_v1"
        )

    expected_counts = formal.get("expected_gene_counts", {})
    normalized_counts = {
        str(k): int(v) for k, v in expected_counts.items()
    }
    if normalized_counts != EXPECTED_GENE_COUNTS:
        raise RuntimeError(
            "Step290 frozen gene counts differ from Step300 contract: "
            f"{normalized_counts}"
        )
    return m


def formal_paths(root: Path, ds: str) -> dict[str, Path]:
    return {
        "gene_universe": (
            root
            / "network_inputs"
            / ds
            / "expression_supported_v1"
            / f"{ds}_gene_universe.txt"
        ),
        "final_audit": (
            root
            / "runs"
            / f"{ds}_results_expanded_v1"
            / "05_final_integration"
            / "final_audited_edges.parquet"
        ),
    }


def load_gene_universe(path: Path, expected_count: int) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)

    genes = [
        x.strip().upper()
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    if len(genes) != expected_count:
        raise RuntimeError(
            f"{path}: expected {expected_count} genes, got {len(genes)}"
        )
    if len(genes) != len(set(genes)):
        raise RuntimeError(
            f"{path}: duplicated genes in formal universe"
        )
    return genes


def recommendation_column(df: pd.DataFrame) -> str:
    for c in [
        "mechanism_use_recommendation",
        "recommendation",
        "mechanism_recommendation",
    ]:
        if c in df.columns:
            return c
    raise RuntimeError(
        "Final audit lacks mechanism recommendation column"
    )


def prepare_step117_input(
    step117,
    final: pd.DataFrame,
    subtype: int,
    formal_genes: set[str] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Create exactly the columns that frozen Step117's
    discover_audit_core_modules() expects.

    N1/N1-CF is never read here.
    """
    work = step117.ensure_pair_columns(final)

    if "subtype" not in work.columns:
        raise RuntimeError("Final audit lacks subtype column")

    st = pd.to_numeric(work["subtype"], errors="coerce")
    sub = work[st.eq(subtype)].copy()
    if sub.empty:
        raise RuntimeError(f"No final-audit rows for subtype={subtype}")

    if sub["_skeleton_key"].duplicated().any():
        dup = (
            sub.loc[
                sub["_skeleton_key"].duplicated(False),
                "_skeleton_key",
            ]
            .head(20)
            .tolist()
        )
        raise RuntimeError(
            f"Subtype={subtype} has duplicate skeletons: {dup}"
        )

    rec_col = recommendation_column(sub)

    sub["audit_mechanism_use_recommendation"] = (
        sub[rec_col].fillna("").astype(str)
    )
    sub["is_primary_mechanism"] = (
        sub[rec_col].astype(str).eq(PRIMARY)
    )
    sub["is_secondary_mechanism"] = (
        sub[rec_col].astype(str).eq(SECONDARY)
    )
    sub["audit_core_included"] = (
        sub["is_primary_mechanism"]
        | sub["is_secondary_mechanism"]
    )

    for c in RANKING_CRITICAL_COLUMNS:
        if c not in sub.columns:
            raise RuntimeError(
                f"Subtype={subtype}: ranking-critical Step117 column "
                f"is missing: {c}"
            )

    core = sub[sub["audit_core_included"]].copy()
    if core.empty:
        raise RuntimeError(
            f"Subtype={subtype}: Audit-Core graph is empty"
        )

    endpoint_genes = (
        set(core["skeleton_gene_a"].astype(str))
        | set(core["skeleton_gene_b"].astype(str))
    )

    outside = []
    if formal_genes is not None:
        outside = sorted(endpoint_genes - formal_genes)
        if outside:
            raise RuntimeError(
                f"Subtype={subtype}: Audit-Core endpoints outside formal "
                f"expression_supported_v1 universe: {outside[:30]}"
            )

    qc = {
        "subtype": int(subtype),
        "final_audit_rows": int(len(sub)),
        "primary_edges": int(sub["is_primary_mechanism"].sum()),
        "secondary_edges": int(sub["is_secondary_mechanism"].sum()),
        "audit_core_edges": int(sub["audit_core_included"].sum()),
        "audit_core_gene_count": int(len(endpoint_genes)),
        "audit_core_endpoint_outside_formal_universe": len(outside),
    }

    return sub, qc


def normalized_structural_table(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in BRCA_REGRESSION_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(
            "Module table missing BRCA regression columns: "
            + ", ".join(missing)
        )

    out = df[BRCA_REGRESSION_COLUMNS].copy()
    out["module_priority_rank"] = pd.to_numeric(
        out["module_priority_rank"], errors="raise"
    ).astype(int)
    out["gene_count"] = pd.to_numeric(
        out["gene_count"], errors="raise"
    ).astype(int)
    out["edge_count"] = pd.to_numeric(
        out["edge_count"], errors="raise"
    ).astype(int)

    for c in [
        "primary_edge_count",
        "secondary_edge_count",
        "audit_cross_family_edge_count",
        "audit_external_supported_edge_count",
    ]:
        out[c] = pd.to_numeric(
            out[c], errors="raise"
        ).astype(int)

    out["module_id"] = out["module_id"].astype(str)
    out["genes"] = out["genes"].astype(str)

    return (
        out.sort_values(
            ["module_priority_rank", "module_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


def run_brca_regression(
    root: Path,
    step117,
    skip: bool,
) -> dict[str, Any]:
    if skip:
        return {
            "status": "SKIPPED_DIAGNOSTIC_ONLY",
            "passed": False,
        }

    final_path = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "34_expanded10_full_audit_baseline_v1_0"
        / "05_final_integration"
        / "final_audited_edges.parquet"
    )
    historical_path = (
        root
        / "runs"
        / "BRCA_results_expanded_v1"
        / "37_subtype_mechanism_explanation_v1_1"
        / "subtype_0_pilot"
        / "subtype_0_audit_core_modules.csv"
    )

    if not final_path.is_file():
        raise FileNotFoundError(
            f"BRCA regression final audit missing: {final_path}"
        )
    if not historical_path.is_file():
        raise FileNotFoundError(
            f"BRCA historical Step117 module output missing: {historical_path}"
        )

    final = pd.read_parquet(final_path)
    inp, qc = prepare_step117_input(
        step117=step117,
        final=final,
        subtype=0,
        formal_genes=None,
    )

    regenerated, _, _ = step117.discover_audit_core_modules(
        inp,
        min_genes=3,
    )
    historical = pd.read_csv(historical_path)

    regen_n = normalized_structural_table(regenerated)
    hist_n = normalized_structural_table(historical)

    same = regen_n.equals(hist_n)

    result = {
        "status": "PASS" if same else "FAIL",
        "passed": bool(same),
        "brca_subtype": 0,
        "final_audit_path": str(final_path.resolve()),
        "final_audit_sha256": sha256(final_path),
        "historical_modules_path": str(historical_path.resolve()),
        "historical_modules_sha256": sha256(historical_path),
        "regenerated_module_count": int(len(regen_n)),
        "historical_module_count": int(len(hist_n)),
        "regenerated_structural_sha256": canonical_json_hash(
            regen_n.to_dict(orient="records")
        ),
        "historical_structural_sha256": canonical_json_hash(
            hist_n.to_dict(orient="records")
        ),
        "qc": qc,
    }

    if not same:
        # Compact mismatch diagnostics.
        merged = regen_n.merge(
            hist_n,
            on="module_id",
            how="outer",
            suffixes=("_regen", "_hist"),
            indicator=True,
        )
        result["mismatch_preview"] = (
            merged.head(20).to_dict(orient="records")
        )
        raise RuntimeError(
            "BRCA Step117 regression failed. "
            "The exact historical module-discovery behavior was not reproduced."
        )

    return result



def attach_module_context(
    df: pd.DataFrame,
    dataset: str,
    subtype: int,
) -> pd.DataFrame:
    """
    Add dataset/subtype/module_instance_id without assuming Step117 stripped
    provenance columns.

    Frozen Step117's module_edges are created from m_edges.copy(), so any
    dataset/subtype columns already present in the Final Integration input
    survive into module_edges.  Re-inserting them with DataFrame.insert()
    raises:
        ValueError: cannot insert dataset, already exists

    We validate any surviving provenance values, drop only these wrapper
    columns, and then re-add them in a deterministic front-column order.
    No scientific/evidence column is modified.
    """
    out = df.copy()

    if "dataset" in out.columns:
        observed = sorted(
            set(
                out["dataset"]
                .dropna()
                .astype(str)
                .str.strip()
                .tolist()
            )
        )
        if observed and observed != [str(dataset)]:
            raise RuntimeError(
                f"Dataset provenance mismatch before context attachment: "
                f"expected={dataset}, observed={observed}"
            )
        out = out.drop(columns=["dataset"])

    if "subtype" in out.columns:
        observed_subtypes = sorted(
            pd.to_numeric(
                out["subtype"],
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if observed_subtypes and observed_subtypes != [int(subtype)]:
            raise RuntimeError(
                f"Subtype provenance mismatch before context attachment: "
                f"expected={subtype}, observed={observed_subtypes}"
            )
        out = out.drop(columns=["subtype"])

    if "module_instance_id" in out.columns:
        out = out.drop(columns=["module_instance_id"])

    if "module_id" not in out.columns:
        raise RuntimeError(
            "Cannot attach module context because module_id is missing"
        )

    out.insert(0, "dataset", str(dataset))
    out.insert(1, "subtype", int(subtype))
    out.insert(
        2,
        "module_instance_id",
        out["module_id"].astype(str).map(
            lambda x: f"{dataset}:S{subtype}:{x}"
        ),
    )
    return out


def deterministic_replay_check(
    step117,
    prepared: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    m1, e1, g1 = step117.discover_audit_core_modules(
        prepared,
        min_genes=3,
    )
    m2, e2, g2 = step117.discover_audit_core_modules(
        prepared,
        min_genes=3,
    )

    structural1 = normalized_structural_table(m1)
    structural2 = normalized_structural_table(m2)

    if not structural1.equals(structural2):
        raise RuntimeError(
            "Frozen Step117 module discovery is not deterministic on replay"
        )

    h = canonical_json_hash(
        structural1.to_dict(orient="records")
    )
    return m1, e1, g1, h


def per_subtype_summary(
    dataset: str,
    subtype: int,
    qc: dict[str, Any],
    modules: pd.DataFrame,
    source_sha: str,
) -> str:
    cols = [
        "module_id",
        "module_priority_rank",
        "gene_count",
        "edge_count",
        "primary_edge_count",
        "secondary_edge_count",
        "audit_cross_family_edge_count",
        "audit_external_supported_edge_count",
        "genes",
    ]
    cols = [c for c in cols if c in modules.columns]

    lines = [
        f"# {dataset} subtype {subtype} Audit-Core modules",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Frozen BRCA Step117 SHA256: `{source_sha}`",
        "- Module boundary source: **clean Final Integration Primary + Secondary only**",
        "- Graph: **undirected, unweighted**",
        "- Community implementation: **direct call to frozen Step117 `discover_audit_core_modules()`**",
        "- N1/N1-CF read: **False**",
        "- Expression values read: **False**",
        "- Reactome read: **False**",
        "",
        "## Input QC",
        "",
    ]
    for k, v in qc.items():
        lines.append(f"- {k}: `{v}`")

    lines += [
        "",
        "## Frozen Audit-Core modules",
        "",
        modules[cols].to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "These are topology/evidence-defined Audit-Core modules. "
            "They are not yet subtype-specific biological mechanism claims. "
            "Subtype specificity, random controls and pathway interpretation "
            "belong to later stages."
        ),
        "",
    ]
    return "\n".join(lines)


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    dst = (
        outdir.parent
        / "_300_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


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
        "--step290-dir",
        type=Path,
        default=STEP290_DIR0,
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
    ap.add_argument(
        "--skip-brca-regression",
        action="store_true",
        help=(
            "Diagnostic only. Formal paper run should NOT use this flag."
        ),
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step290_dir = args.step290_dir.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory is non-empty: {outdir}. "
                "Use --archive-incompatible to preserve the previous run."
            )
        archived = archive_existing(outdir)
        print(f"[ARCHIVE] {archived}")

    outdir.mkdir(parents=True, exist_ok=True)

    step290_manifest = resolve_step290(step290_dir)
    step117, step117_path, step117_sha = load_frozen_step117(root)

    brca_reg = run_brca_regression(
        root=root,
        step117=step117,
        skip=args.skip_brca_regression,
    )
    write_json(
        brca_reg,
        outdir / "05_brca_step117_regression.json",
    )

    if not args.skip_brca_regression and not brca_reg["passed"]:
        raise RuntimeError(
            "Formal Step300 requires a passing BRCA regression gate"
        )

    validation_rows = []
    module_frames = []
    membership_frames = []
    edge_frames = []
    count_rows = []
    input_hashes = {}

    for ds in args.datasets:
        p = formal_paths(root, ds)

        genes = load_gene_universe(
            p["gene_universe"],
            EXPECTED_GENE_COUNTS[ds],
        )
        formal_genes = set(genes)

        if not p["final_audit"].is_file():
            raise FileNotFoundError(p["final_audit"])

        final = pd.read_parquet(p["final_audit"])

        observed_subtypes = sorted(
            pd.to_numeric(
                final["subtype"],
                errors="raise",
            )
            .astype(int)
            .unique()
            .tolist()
        )
        if observed_subtypes != EXPECTED_SUBTYPES[ds]:
            raise RuntimeError(
                f"{ds}: final-audit subtype roster drift. "
                f"Expected={EXPECTED_SUBTYPES[ds]}, "
                f"observed={observed_subtypes}"
            )

        input_hashes[ds] = {
            "final_audit_path": str(p["final_audit"].resolve()),
            "final_audit_sha256": sha256(p["final_audit"]),
            "gene_universe_path": str(
                p["gene_universe"].resolve()
            ),
            "gene_universe_sha256": sha256(
                p["gene_universe"]
            ),
        }

        for subtype in EXPECTED_SUBTYPES[ds]:
            subdir = outdir / ds / f"subtype_{subtype}"
            subdir.mkdir(parents=True, exist_ok=True)

            prepared, qc = prepare_step117_input(
                step117=step117,
                final=final,
                subtype=subtype,
                formal_genes=formal_genes,
            )

            modules, module_edges, membership, replay_sha = (
                deterministic_replay_check(
                    step117,
                    prepared,
                )
            )

            modules = attach_module_context(
                modules,
                dataset=ds,
                subtype=subtype,
            )
            module_edges = attach_module_context(
                module_edges,
                dataset=ds,
                subtype=subtype,
            )
            membership = attach_module_context(
                membership,
                dataset=ds,
                subtype=subtype,
            )

            core = prepared[
                prepared["audit_core_included"]
            ].copy()

            graph_path = (
                subdir
                / f"subtype_{subtype}_audit_core_graph_edges.parquet"
            )
            modules_path = (
                subdir
                / f"subtype_{subtype}_audit_core_modules.csv"
            )
            edges_path = (
                subdir
                / f"subtype_{subtype}_audit_core_module_edges.parquet"
            )
            membership_path = (
                subdir
                / f"subtype_{subtype}_audit_core_module_gene_membership.csv"
            )
            summary_path = subdir / "summary.md"
            manifest_path = subdir / "run_manifest.json"

            core.to_parquet(graph_path, index=False)
            modules.to_csv(modules_path, index=False)
            module_edges.to_parquet(edges_path, index=False)
            membership.to_csv(membership_path, index=False)

            summary_path.write_text(
                per_subtype_summary(
                    dataset=ds,
                    subtype=subtype,
                    qc=qc,
                    modules=modules,
                    source_sha=step117_sha,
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
                    "direct_function_call": (
                        "discover_audit_core_modules"
                    ),
                },
                "step290_manifest_sha256": sha256(
                    step290_dir / "run_manifest.json"
                ),
                "inputs": input_hashes[ds],
                "formal_gene_count": len(genes),
                "scientific_firewall": {
                    "n1_n1cf_read": False,
                    "benchmark_reference_map_read": False,
                    "fei_read": False,
                    "synthetic_truth_read": False,
                    "expression_values_read": False,
                    "reactome_read": False,
                },
                "module_policy": {
                    "edge_eligibility": (
                        "PRIMARY_MECHANISM_CANDIDATE OR "
                        "SECONDARY_MECHANISM_CANDIDATE"
                    ),
                    "graph": "UNDIRECTED_UNWEIGHTED",
                    "community_algorithm": (
                        "EXACT_FROZEN_STEP117"
                    ),
                    "min_genes_argument": 3,
                    "module_priority": (
                        "EXACT_FROZEN_STEP117_LEXICOGRAPHIC"
                    ),
                },
                "qc": qc,
                "counts": {
                    "module_count": int(len(modules)),
                    "module_edge_rows": int(
                        len(module_edges)
                    ),
                    "membership_rows": int(
                        len(membership)
                    ),
                },
                "deterministic_replay_structural_sha256":
                    replay_sha,
                "outputs": {
                    "audit_core_graph_edges":
                        str(graph_path),
                    "audit_core_modules":
                        str(modules_path),
                    "audit_core_module_edges":
                        str(edges_path),
                    "audit_core_module_gene_membership":
                        str(membership_path),
                    "summary":
                        str(summary_path),
                },
                "interpretation_boundary": (
                    "Step300 freezes Audit-Core module topology only. "
                    "It does not establish subtype specificity, pathway "
                    "mechanism, biological truth, or causality."
                ),
            }
            write_json(manifest, manifest_path)

            validation_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "status": "PASS",
                **qc,
                "module_count": int(len(modules)),
                "deterministic_replay_structural_sha256":
                    replay_sha,
                "output_dir": str(subdir),
            })

            count_rows.append({
                "dataset": ds,
                "subtype": subtype,
                "audit_core_edges": qc["audit_core_edges"],
                "audit_core_genes": qc["audit_core_gene_count"],
                "primary_edges": qc["primary_edges"],
                "secondary_edges": qc["secondary_edges"],
                "module_count": int(len(modules)),
                "largest_module_genes": int(
                    modules["gene_count"].max()
                ),
                "largest_module_edges": int(
                    modules["edge_count"].max()
                ),
                "small_module_lt5_count": int(
                    (
                        pd.to_numeric(
                            modules["gene_count"],
                            errors="raise",
                        ) < 5
                    ).sum()
                ),
            })

            module_frames.append(modules)
            membership_frames.append(membership)
            edge_frames.append(module_edges)

            print(
                f"[PASS] {ds}/subtype={subtype} "
                f"core_edges={qc['audit_core_edges']} "
                f"core_genes={qc['audit_core_gene_count']} "
                f"modules={len(modules)}"
            )

    validation = pd.DataFrame(validation_rows)
    all_modules = pd.concat(
        module_frames,
        ignore_index=True,
    )
    all_membership = pd.concat(
        membership_frames,
        ignore_index=True,
    )
    all_edges = pd.concat(
        edge_frames,
        ignore_index=True,
    )
    counts = pd.DataFrame(count_rows)

    validation.to_csv(
        outdir / "00_run_validation.csv",
        index=False,
    )
    all_modules.to_csv(
        outdir / "01_module_summary_all.csv",
        index=False,
    )
    counts.to_csv(
        outdir / "02_subtype_module_counts.csv",
        index=False,
    )
    all_membership.to_csv(
        outdir / "03_module_gene_membership_all.csv",
        index=False,
    )
    all_edges.to_parquet(
        outdir / "04_module_edges_all.parquet",
        index=False,
    )

    summary_lines = [
        "# Step300 Multi-Cancer Audit-Core Module Discovery v1.1",
        "",
        "- Status: **PASS**",
        f"- Datasets: **{', '.join(args.datasets)}**",
        f"- Frozen Step117 SHA256: `{step117_sha}`",
        (
            "- BRCA subtype-0 historical regression: "
            f"**{brca_reg['status']}**"
        ),
        "- N1/N1-CF read: **False**",
        "- Expression values read: **False**",
        "- Reactome read: **False**",
        "",
        "## Exact frozen module algorithm",
        "",
        (
            "Step300 directly calls frozen Step117 "
            "`discover_audit_core_modules()` rather than "
            "reimplementing community detection."
        ),
        "",
        "## Subtype module counts",
        "",
        counts.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "These modules are Audit-Core topology/evidence units only. "
            "They become subtype-mechanism candidates only after the "
            "later expression-specificity, same-size random-control and "
            "Reactome stages."
        ),
        "",
        "## Next step",
        "",
        (
            "Proceed to Step310 using these frozen module gene sets for "
            "subtype-vs-rest expression specificity. Module boundaries "
            "must not be modified downstream."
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
            "exact_historical_sha_required": True,
        },
        "step290": {
            "path": str(step290_dir),
            "manifest_sha256": sha256(
                step290_dir / "run_manifest.json"
            ),
            "status": step290_manifest.get("status"),
        },
        "brca_step117_regression": brca_reg,
        "input_hashes": input_hashes,
        "subtype_count": int(len(validation)),
        "module_count_total": int(len(all_modules)),
        "scientific_firewall": {
            "n1_n1cf_read": False,
            "benchmark_reference_map_read": False,
            "fei_read": False,
            "synthetic_truth_read": False,
            "expression_values_read": False,
            "reactome_read": False,
        },
        "module_boundaries_frozen_after_step300": True,
        "v1_1_fix": "PROVENANCE_SAFE_CONTEXT_ATTACHMENT_ONLY_NO_SCIENTIFIC_CHANGE",
        "next_step": (
            "STEP310_SUBTYPE_EXPRESSION_SPECIFICITY"
        ),
    }
    write_json(
        global_manifest,
        outdir / "run_manifest.json",
    )

    print("=" * 110)
    print("[STEP300] PASS")
    print(f"[SUBTYPES] {len(validation)}")
    print(f"[MODULES] {len(all_modules)}")
    print(f"[OUTPUT] {outdir}")
    print("=" * 110)


if __name__ == "__main__":
    main()
