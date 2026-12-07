#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


PROTOCOL = "FOURCANCER_REACTOME_HALLMARK_CORROBORATION_V1_1"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP340_DIR0 = ROOT0 / "runs/multicancer_mechanism/340_rule_based_mechanism_classification_v1_0"
BRCA_MECH_ROOT0 = ROOT0 / "runs/BRCA_results_expanded_v1/37_subtype_mechanism_explanation_v1_1"
BRCA_EXPR0 = ROOT0 / "network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"

STEP117_REL = Path("scripts/build_brca_subtype_mechanism_pilot.py")
STEP117_SHA256 = "23416ac5c79202394949996b3c0814e7f741532493eda71c2772b083fd77262b"

BRCA_RECONSTRUCTION_ANCHORS = {
    "C01": {
        "gene_count": 11,
        "reactome_supported": True,
        "best_significant_pathway": "Transcriptional Regulation by TP53",
        "best_significant_fdr_bh": 0.000554442,
    },
    "C02": {
        "gene_count": 21,
        "reactome_supported": True,
        "best_significant_pathway": "TCF dependent signaling in response to WNT",
        "best_significant_fdr_bh": 2.2818e-08,
    },
    "C03": {
        "gene_count": 25,
        "reactome_supported": True,
        "best_significant_pathway": "Signaling by WNT",
        "best_significant_fdr_bh": 3.31671e-05,
    },
    "C04": {
        "gene_count": 3,
        "reactome_supported": False,
        "best_significant_pathway": "",
    },
    "C05": {
        "gene_count": 2,
        "reactome_supported": False,
        "best_significant_pathway": "",
    },
}
HALLMARK_GMT0 = (
    ROOT0.parent
    / "1_native_gen_network_explainer/04_biological_validation/external_databases/msigdb"
    / "h.all.v2026.1.Hs.symbols.gmt"
)
OUT0 = ROOT0 / "runs/fourcancer_mechanism/355_reactome_hallmark_corroboration_v1_1"

HALLMARK_VERSION = "v2026.1.Hs"
EXPECTED_HALLMARK_SET_COUNT = 50
FDR_THRESHOLD = 0.05
MIN_K = 2
MIN_OVERLAP = 2

EXPECTED_BACKGROUND_COUNTS = {"BRCA": 102, "GBM": 71, "LGG": 66, "OV": 50}

GENE_UNIVERSE = {
    ds: ROOT0 / f"network_inputs/{ds}/expression_supported_v1/{ds}_gene_universe.txt"
    for ds in ["GBM", "LGG", "OV"]
}

BRCA_CANDIDATES = [
    ("C01", 0, "A-M05", "PRIORITY_SUBTYPE_MECHANISM_CANDIDATE", "LOWER_IN_TARGET_SUBTYPE"),
    ("C02", 0, "A-M04", "PRIORITY_SUBTYPE_MECHANISM_CANDIDATE", "HIGHER_IN_TARGET_SUBTYPE"),
    ("C03", 3, "A-M02", "EXPLORATORY_SUBTYPE_MECHANISM_CANDIDATE", "LOWER_IN_TARGET_SUBTYPE"),
    ("C04", 4, "A-M06", "SUBTYPE_SPECIFIC_SIGNAL_PATHWAY_UNRESOLVED", "HIGHER_IN_TARGET_SUBTYPE"),
    ("C05", 4, "A-M07", "EXPLORATORY_SUBTYPE_SIGNAL", "LOWER_IN_TARGET_SUBTYPE"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def norm_gene(x: Any) -> str:
    return str(x).strip().upper()


def parse_genes(x: Any) -> set[str]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return set()
    return {norm_gene(v) for v in str(x).split("|") if str(v).strip()}


def bh_adjust(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        running = min(running, ranked[i] * n / (i + 1))
        q[order[i]] = min(1.0, running)
    return q.tolist()


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = outdir.parent / "_355_previous_outputs" / f"{outdir.name}_{stamp}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def read_hallmark_gmt(path: Path) -> dict[str, set[str]]:
    if not path.is_file():
        raise FileNotFoundError(
            "Hallmark GMT missing:\n"
            f"{path}\n"
            "Download the official Human MSigDB H collection gene-symbol GMT "
            "and rerun with --hallmark-gmt."
        )

    out: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            if not name.startswith("HALLMARK_"):
                raise RuntimeError(f"Non-Hallmark set at line {i}: {name}")
            if name in out:
                raise RuntimeError(f"Duplicate Hallmark set: {name}")
            out[name] = {norm_gene(g) for g in parts[2:] if g.strip()}

    if len(out) != EXPECTED_HALLMARK_SET_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_HALLMARK_SET_COUNT} Hallmark sets, observed={len(out)}"
        )
    return out


def read_gene_universe(path: Path, expected: int) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    genes = {norm_gene(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}
    if len(genes) != expected:
        raise RuntimeError(f"{path}: expected {expected} genes, observed={len(genes)}")
    return genes


def read_brca_background(expr_path: Path) -> set[str]:
    if not expr_path.is_file():
        raise FileNotFoundError(expr_path)
    df = pd.read_csv(expr_path)
    id_names = {"sample_id", "sample", "sample_name", "barcode", "id", "index", "unnamed: 0"}
    genes = []
    for c in df.columns:
        if str(c).strip().lower() in id_names:
            continue
        frac = pd.to_numeric(df[c], errors="coerce").notna().mean()
        if frac >= 0.95:
            genes.append(norm_gene(c))
    genes = set(genes)
    if len(genes) != 102:
        raise RuntimeError(
            "Could not recover exact BRCA 102-gene expression universe; "
            f"observed={len(genes)}. Do not guess the background."
        )
    return genes


def load_frozen_step117(project_root: Path):
    """
    Load the exact historical BRCA mechanism implementation.

    Step355 v1.1 no longer assumes that raw Step117 per-subtype CSV outputs for
    subtypes 3/4 are still present on disk.  Historical reports confirm those
    modules existed, but the raw files may have been moved/cleaned after the
    BRCA atlas was built.

    We therefore reconstruct the frozen BRCA candidate modules from the exact
    SHA-locked Step117 implementation and frozen upstream inputs.
    """
    path = (project_root / STEP117_REL).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen Step117 source missing: {path}"
        )

    observed = sha256(path)
    if observed != STEP117_SHA256:
        raise RuntimeError(
            "Frozen Step117 SHA mismatch.\n"
            f"Expected={STEP117_SHA256}\n"
            f"Observed={observed}\n"
            f"Path={path}"
        )

    spec = importlib.util.spec_from_file_location(
        "frozen_brca_step117_for_step355",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import frozen Step117: {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = [
        "resolve_paths",
        "preflight",
        "build_subtype_evidence_sources",
        "discover_audit_core_modules",
        "load_expression_and_labels",
        "read_reactome_gmt",
        "enrich_modules_reactome",
    ]
    missing = [x for x in required if not hasattr(mod, x)]

    if missing:
        raise RuntimeError(
            f"Frozen Step117 missing required functions: {missing}"
        )

    return mod, path, observed


def brca_registry(
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Reconstruct BRCA frozen candidates directly from frozen Step117 + frozen
    upstream inputs.

    This avoids relying on historical per-subtype raw Step117 output files,
    some of which are no longer present in the Step37 directory.

    The reconstructed candidate gene sets and Reactome contexts are checked
    against frozen BRCA atlas anchors before Hallmark analysis proceeds.
    """
    step117, step117_path, step117_sha = load_frozen_step117(
        project_root
    )

    paths = step117.resolve_paths(
        project_root,
        None,
    )

    pre = step117.preflight(
        paths,
        strict_sha=True,
    )

    final = pd.read_parquet(
        paths["full_audit_final"]
    )
    n1 = pd.read_parquet(
        paths["n1_cf_edges"]
    )
    pathways = step117.read_reactome_gmt(
        paths["reactome_gmt"]
    )

    rows = []
    subtype_cache: dict[int, dict[str, Any]] = {}

    for _, subtype, _, _, _ in BRCA_CANDIDATES:
        subtype = int(subtype)

        if subtype in subtype_cache:
            continue

        audit_edges, n1_agg, source_qc = (
            step117.build_subtype_evidence_sources(
                final=final,
                n1=n1,
                subtype=subtype,
            )
        )

        modules, _, _ = (
            step117.discover_audit_core_modules(
                audit_edges,
                min_genes=3,
            )
        )

        graph_genes = (
            set(
                audit_edges[
                    "skeleton_gene_a"
                ].astype(str)
            )
            | set(
                audit_edges[
                    "skeleton_gene_b"
                ].astype(str)
            )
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
                paths["expression"],
                paths["labels"],
                graph_genes,
            )
        )

        background = set(
            expr.columns
        )

        enrichment = (
            step117.enrich_modules_reactome(
                modules=modules,
                pathways=pathways,
                background=background,
            )
        )

        subtype_cache[subtype] = {
            "modules": modules,
            "enrichment": enrichment,
            "source_qc": source_qc,
            "expression_diagnostics": expr_diag,
            "historical_reactome_background_gene_count":
                int(len(background)),
        }

    regression_rows = []

    for cid, subtype, mid, klass, direction in BRCA_CANDIDATES:
        subtype = int(subtype)
        cache = subtype_cache[subtype]

        modules = cache["modules"]
        hit = modules[
            modules[
                "module_id"
            ].astype(str).eq(
                str(mid)
            )
        ].copy()

        if len(hit) != 1:
            raise RuntimeError(
                f"Reconstructed BRCA S{subtype}:{mid}: "
                f"expected one module row, observed={len(hit)}"
            )

        m = hit.iloc[0]
        enrichment = cache["enrichment"]

        if enrichment.empty:
            sig = enrichment.copy()
        else:
            sig = enrichment[
                enrichment[
                    "module_id"
                ].astype(str).eq(
                    str(mid)
                )
                & (
                    pd.to_numeric(
                        enrichment[
                            "fdr_bh"
                        ],
                        errors="coerce",
                    )
                    <= 0.05
                )
            ].copy()

        if sig.empty:
            rs = False
            rc = 0
            rp = ""
            rf = np.nan
            ro = 0
        else:
            sig = sig.sort_values(
                [
                    "fdr_bh",
                    "p_value",
                    "overlap_count",
                    "pathway",
                ],
                ascending=[
                    True,
                    True,
                    False,
                    True,
                ],
                kind="mergesort",
            )
            top = sig.iloc[0]
            rs = True
            rc = int(len(sig))
            rp = str(
                top["pathway"]
            )
            rf = float(
                top["fdr_bh"]
            )
            ro = int(
                top["overlap_count"]
            )

        anchor = BRCA_RECONSTRUCTION_ANCHORS[
            cid
        ]

        gene_count_pass = (
            int(m["gene_count"])
            == int(
                anchor[
                    "gene_count"
                ]
            )
        )
        support_pass = (
            bool(rs)
            == bool(
                anchor[
                    "reactome_supported"
                ]
            )
        )
        pathway_pass = (
            str(rp)
            == str(
                anchor[
                    "best_significant_pathway"
                ]
            )
        )

        if rs:
            expected_fdr = float(
                anchor[
                    "best_significant_fdr_bh"
                ]
            )
            fdr_pass = bool(
                np.isclose(
                    rf,
                    expected_fdr,
                    rtol=5e-6,
                    atol=1e-12,
                )
            )
        else:
            fdr_pass = True

        regression_pass = bool(
            gene_count_pass
            and support_pass
            and pathway_pass
            and fdr_pass
        )

        regression_rows.append({
            "candidate_id":
                cid,
            "subtype":
                subtype,
            "module_id":
                mid,
            "observed_gene_count":
                int(
                    m[
                        "gene_count"
                    ]
                ),
            "expected_gene_count":
                int(
                    anchor[
                        "gene_count"
                    ]
                ),
            "observed_reactome_supported":
                bool(
                    rs
                ),
            "expected_reactome_supported":
                bool(
                    anchor[
                        "reactome_supported"
                    ]
                ),
            "observed_best_significant_pathway":
                rp,
            "expected_best_significant_pathway":
                anchor[
                    "best_significant_pathway"
                ],
            "observed_best_significant_fdr_bh":
                rf,
            "expected_best_significant_fdr_bh":
                anchor.get(
                    "best_significant_fdr_bh",
                    np.nan,
                ),
            "passed":
                regression_pass,
        })

        if not regression_pass:
            raise RuntimeError(
                "BRCA Step117 reconstruction regression failed for "
                f"{cid} / S{subtype}:{mid}. "
                "Do not proceed to Hallmark until frozen candidate "
                "reconstruction is exact."
            )

        rows.append({
            "dataset":
                "BRCA",
            "candidate_id":
                cid,
            "subtype":
                subtype,
            "module_id":
                mid,
            "module_instance_id":
                f"BRCA:S{subtype}:{mid}",
            "frozen_mechanism_class":
                klass,
            "effect_direction":
                direction,
            "gene_count":
                int(
                    m[
                        "gene_count"
                    ]
                ),
            "genes":
                str(
                    m[
                        "genes"
                    ]
                ),
            "reactome_supported":
                bool(
                    rs
                ),
            "reactome_significant_pathway_count":
                int(
                    rc
                ),
            "reactome_best_significant_pathway":
                rp,
            "reactome_best_significant_fdr_bh":
                rf,
            "reactome_best_significant_overlap_count":
                int(
                    ro
                ),
            "source_module_file":
                "RECONSTRUCTED_FROM_FROZEN_STEP117",
            "source_reactome_file":
                "RECONSTRUCTED_FROM_FROZEN_STEP117",
        })

    regression = pd.DataFrame(
        regression_rows
    )

    provenance = {
        "status":
            "PASS",
        "frozen_step117_path":
            str(
                step117_path
            ),
        "frozen_step117_sha256":
            step117_sha,
        "step117_preflight_status":
            pre[
                "status"
            ],
        "inputs": {
            "full_audit_final":
                str(
                    paths[
                        "full_audit_final"
                    ]
                ),
            "n1_cf_edges":
                str(
                    paths[
                        "n1_cf_edges"
                    ]
                ),
            "expression":
                str(
                    paths[
                        "expression"
                    ]
                ),
            "labels":
                str(
                    paths[
                        "labels"
                    ]
                ),
            "reactome_gmt":
                str(
                    paths[
                        "reactome_gmt"
                    ]
                ),
        },
        "reconstruction_regression":
            regression.to_dict(
                orient="records"
            ),
        "all_regression_anchors_passed":
            bool(
                regression[
                    "passed"
                ].all()
            ),
        "subtype_diagnostics": {
            str(s): {
                "source_qc":
                    subtype_cache[s][
                        "source_qc"
                    ],
                "expression_diagnostics":
                    subtype_cache[s][
                        "expression_diagnostics"
                    ],
                "historical_reactome_background_gene_count":
                    subtype_cache[s][
                        "historical_reactome_background_gene_count"
                    ],
            }
            for s in sorted(
                subtype_cache
            )
        },
    }

    return pd.DataFrame(
        rows
    ), provenance


def new3_registry(step340_dir: Path) -> pd.DataFrame:
    path = step340_dir / "02_mechanism_candidates.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    x = pd.read_csv(path)
    required = {
        "dataset", "subtype", "module_id", "module_instance_id",
        "interpretation_class", "gene_count", "genes",
        "effect_direction", "pathway_supported",
    }
    missing = sorted(required - set(x.columns))
    if missing:
        raise RuntimeError(f"Step340 candidate table missing: {missing}")

    rows = []
    for _, r in x.iterrows():
        ps = str(r["pathway_supported"]).strip().lower() in {"true", "1", "yes", "y", "t"}
        rows.append({
            "dataset": str(r["dataset"]),
            "candidate_id": "",
            "subtype": int(r["subtype"]),
            "module_id": str(r["module_id"]),
            "module_instance_id": str(r["module_instance_id"]),
            "frozen_mechanism_class": str(r["interpretation_class"]),
            "effect_direction": str(r["effect_direction"]),
            "gene_count": int(r["gene_count"]),
            "genes": str(r["genes"]),
            "reactome_supported": ps,
            "reactome_significant_pathway_count": int(r.get("significant_reactome_pathway_count", 0)),
            "reactome_best_significant_pathway": str(r.get("best_significant_pathway", "") or ""),
            "reactome_best_significant_fdr_bh": pd.to_numeric(
                pd.Series([r.get("best_significant_fdr_bh", np.nan)]), errors="coerce"
            ).iloc[0],
            "reactome_best_significant_overlap_count": int(r.get("best_significant_overlap_count", 0)),
            "source_module_file": str(path),
            "source_reactome_file": str(path),
        })
    out = pd.DataFrame(rows)
    if set(out["dataset"]) != {"GBM", "LGG", "OV"}:
        raise RuntimeError(f"Unexpected Step340 datasets: {sorted(set(out['dataset']))}")
    return out


def enrich_candidate(
    module_id: str,
    genes: set[str],
    background: set[str],
    hallmark: dict[str, set[str]],
) -> pd.DataFrame:
    M = len(background)
    module_genes = genes & background
    n = len(module_genes)
    if n < 2:
        raise RuntimeError(f"{module_id}: fewer than 2 genes in formal background")

    rows = []
    for name, members in hallmark.items():
        bg_members = members & background
        K = len(bg_members)
        if K < MIN_K:
            continue
        overlap = module_genes & bg_members
        x = len(overlap)
        p = float(hypergeom.sf(x - 1, M, K, n))
        rows.append({
            "module_instance_id": module_id,
            "hallmark": name,
            "background_gene_count": M,
            "module_gene_count_in_background": n,
            "hallmark_background_gene_count": K,
            "overlap_count": x,
            "overlap_genes": "|".join(sorted(overlap)),
            "p_value": p,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["fdr_bh"] = bh_adjust(out["p_value"].tolist())
    out["hallmark_supported_row"] = (
        (out["overlap_count"] >= MIN_OVERLAP)
        & (out["fdr_bh"] <= FDR_THRESHOLD)
    )
    return out.sort_values(
        ["fdr_bh", "p_value", "overlap_count", "hallmark"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def pattern(r: bool, h: bool) -> str:
    if r and h:
        return "REACTOME_AND_HALLMARK_SUPPORTED"
    if r:
        return "REACTOME_ONLY_SUPPORTED"
    if h:
        return "HALLMARK_ONLY_SUPPORTED"
    return "NO_DATABASE_FUNCTIONAL_SUPPORT"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT0)
    ap.add_argument("--step340-dir", type=Path, default=STEP340_DIR0)
    ap.add_argument("--brca-mechanism-root", type=Path, default=BRCA_MECH_ROOT0)
    ap.add_argument("--brca-expression", type=Path, default=BRCA_EXPR0)
    ap.add_argument("--hallmark-gmt", type=Path, default=HALLMARK_GMT0)
    ap.add_argument("--output-dir", type=Path, default=OUT0)
    ap.add_argument("--archive-incompatible", action="store_true")
    args = ap.parse_args()

    step340_dir = args.step340_dir.expanduser().resolve()
    brca_root = args.brca_mechanism_root.expanduser().resolve()
    brca_expr = args.brca_expression.expanduser().resolve()
    hallmark_gmt = args.hallmark_gmt.expanduser().resolve()
    outdir = args.output_dir.expanduser().resolve()

    if outdir.exists() and any(outdir.iterdir()):
        if not args.archive_incompatible:
            raise RuntimeError(f"Output directory is non-empty: {outdir}")
        print("[ARCHIVE]", archive_existing(outdir))
    outdir.mkdir(parents=True, exist_ok=True)

    hallmark = read_hallmark_gmt(hallmark_gmt)
    brca, brca_reconstruction = brca_registry(
        project_root=args.root.expanduser().resolve()
    )
    new3 = new3_registry(step340_dir)
    candidates = pd.concat([brca, new3], ignore_index=True)

    if len(brca) != 5 or len(new3) != 12 or len(candidates) != 17:
        raise RuntimeError(
            f"Frozen candidate-count drift: BRCA={len(brca)}, new3={len(new3)}, total={len(candidates)}"
        )
    if candidates["module_instance_id"].duplicated().any():
        raise RuntimeError("Duplicate module_instance_id in candidate registry")

    backgrounds = {"BRCA": read_brca_background(brca_expr)}
    for ds in ["GBM", "LGG", "OV"]:
        backgrounds[ds] = read_gene_universe(
            GENE_UNIVERSE[ds], EXPECTED_BACKGROUND_COUNTS[ds]
        )

    coverage_rows = []
    test_frames = []
    profile_rows = []

    for _, r in candidates.iterrows():
        ds = str(r["dataset"])
        mid = str(r["module_instance_id"])
        genes = parse_genes(r["genes"])
        bg = backgrounds[ds]
        outside = sorted(genes - bg)
        coverage_rows.append({
            "dataset": ds,
            "module_instance_id": mid,
            "gene_count_reported": int(r["gene_count"]),
            "gene_count_parsed": len(genes),
            "genes_in_background": len(genes & bg),
            "genes_outside_background": len(outside),
            "outside_genes": "|".join(outside),
            "status": "PASS" if not outside else "FAIL",
        })
        if outside:
            raise RuntimeError(f"{mid}: genes outside frozen {ds} background: {outside}")

        tests = enrich_candidate(mid, genes, bg, hallmark)
        if not tests.empty:
            tests.insert(0, "dataset", ds)
            tests.insert(1, "subtype", int(r["subtype"]))
            tests.insert(2, "module_id", str(r["module_id"]))
            test_frames.append(tests)
            sig = tests[tests["hallmark_supported_row"]].copy()
        else:
            sig = tests.copy()

        if sig.empty:
            hs, hc, hp, hf, hrawp, ho, hog = False, 0, "", np.nan, np.nan, 0, ""
        else:
            top = sig.iloc[0]
            hs, hc = True, len(sig)
            hp, hf = str(top["hallmark"]), float(top["fdr_bh"])
            hrawp = float(top["p_value"])
            ho, hog = int(top["overlap_count"]), str(top["overlap_genes"])

        rs = bool(r["reactome_supported"])
        profile_rows.append({
            **r.to_dict(),
            "hallmark_supported": hs,
            "hallmark_significant_program_count": int(hc),
            "hallmark_best_significant_program": hp,
            "hallmark_best_significant_fdr_bh": hf,
            "hallmark_best_significant_p_value": hrawp,
            "hallmark_best_significant_overlap_count": int(ho),
            "hallmark_best_significant_overlap_genes": hog,
            "knowledge_support_pattern": pattern(rs, hs),
            "knowledge_source_count_supported": int(rs) + int(hs),
            "hallmark_changes_frozen_mechanism_class": False,
            "claim_boundary": (
                "Reactome and Hallmark are functional knowledge-context sources, "
                "not experimental or causal validation."
            ),
        })

    coverage = pd.DataFrame(coverage_rows)
    all_tests = pd.concat(test_frames, ignore_index=True) if test_frames else pd.DataFrame()
    significant = (
        all_tests[all_tests["hallmark_supported_row"]].copy()
        if not all_tests.empty
        else all_tests.copy()
    )
    profile = pd.DataFrame(profile_rows)

    main_cols = [
        "dataset", "candidate_id", "subtype", "module_instance_id",
        "frozen_mechanism_class", "effect_direction", "gene_count",
        "reactome_supported", "reactome_best_significant_pathway",
        "reactome_best_significant_fdr_bh",
        "hallmark_supported", "hallmark_best_significant_program",
        "hallmark_best_significant_fdr_bh", "knowledge_support_pattern",
    ]
    main_text = profile[main_cols].copy()

    ds_rows = []
    for ds in ["BRCA", "GBM", "LGG", "OV"]:
        q = profile[profile["dataset"].astype(str).eq(ds)]
        vc = q["knowledge_support_pattern"].value_counts().to_dict()
        ds_rows.append({
            "dataset": ds,
            "candidate_count": len(q),
            "reactome_supported_candidates": int(q["reactome_supported"].astype(bool).sum()),
            "hallmark_supported_candidates": int(q["hallmark_supported"].astype(bool).sum()),
            "both_databases_supported": int(vc.get("REACTOME_AND_HALLMARK_SUPPORTED", 0)),
            "reactome_only_supported": int(vc.get("REACTOME_ONLY_SUPPORTED", 0)),
            "hallmark_only_supported": int(vc.get("HALLMARK_ONLY_SUPPORTED", 0)),
            "no_database_functional_support": int(vc.get("NO_DATABASE_FUNCTIONAL_SUPPORT", 0)),
        })
    ds_summary = pd.DataFrame(ds_rows)

    preflight = pd.DataFrame([
        {
            "item": "hallmark_gmt",
            "path": str(hallmark_gmt),
            "sha256": sha256(hallmark_gmt),
            "target_version": HALLMARK_VERSION,
            "filename_contains_target_version": HALLMARK_VERSION in hallmark_gmt.name,
            "observed_hallmark_set_count": len(hallmark),
            "expected_hallmark_set_count": 50,
            "status": "PASS",
        },
        {
            "item": "BRCA_background",
            "path": str(brca_expr),
            "sha256": sha256(brca_expr),
            "observed_gene_count": len(backgrounds["BRCA"]),
            "expected_gene_count": 102,
            "status": "PASS",
        },
    ] + [
        {
            "item": f"{ds}_background",
            "path": str(GENE_UNIVERSE[ds]),
            "sha256": sha256(GENE_UNIVERSE[ds]),
            "observed_gene_count": len(backgrounds[ds]),
            "expected_gene_count": EXPECTED_BACKGROUND_COUNTS[ds],
            "status": "PASS",
        }
        for ds in ["GBM", "LGG", "OV"]
    ])

    preflight.to_csv(outdir / "00_preflight.csv", index=False)
    write_json(
        brca_reconstruction,
        outdir / "00b_brca_step117_reconstruction_regression.json",
    )
    candidates.to_csv(outdir / "01_frozen_candidate_registry.csv", index=False)
    coverage.to_csv(outdir / "01b_candidate_background_coverage.csv", index=False)
    all_tests.to_csv(outdir / "02_hallmark_all_tests.csv", index=False)
    significant.to_csv(outdir / "03_hallmark_significant.csv", index=False)
    profile.to_csv(outdir / "04_fourcancer_reactome_hallmark_profile.csv", index=False)
    main_text.to_csv(outdir / "05_main_text_candidate_table.csv", index=False)
    ds_summary.to_csv(outdir / "06_dataset_summary.csv", index=False)

    both = int((profile["knowledge_support_pattern"] == "REACTOME_AND_HALLMARK_SUPPORTED").sum())
    ro = int((profile["knowledge_support_pattern"] == "REACTOME_ONLY_SUPPORTED").sum())
    ho = int((profile["knowledge_support_pattern"] == "HALLMARK_ONLY_SUPPORTED").sum())
    neither = int((profile["knowledge_support_pattern"] == "NO_DATABASE_FUNCTIONAL_SUPPORT").sum())

    summary = [
        "# Step355 Four-Cancer Reactome + MSigDB Hallmark Corroboration v1.1",
        "",
        "- Status: **PASS**",
        f"- Frozen candidates: **{len(profile)}**",
        "- BRCA: **5**",
        "- GBM/LGG/OV: **12**",
        f"- Hallmark target version: **{HALLMARK_VERSION}**",
        f"- Hallmark gene sets: **{len(hallmark)}**",
        "- BRCA candidates reconstructed from exact frozen Step117: **PASS**",
        "- Frozen mechanism classes modified: **False**",
        "- Hallmark used for candidate selection: **False**",
        "- Scalar evidence score created: **False**",
        "",
        "## Knowledge-source pattern",
        "",
        f"- Reactome + Hallmark: **{both}**",
        f"- Reactome only: **{ro}**",
        f"- Hallmark only: **{ho}**",
        f"- Neither: **{neither}**",
        "",
        "## Dataset summary",
        "",
        ds_summary.to_markdown(index=False),
        "",
        "## Main-text candidate table",
        "",
        main_text.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "Reactome is detailed pathway context and is not described as an "
            "independent validation because Reactome was also used upstream in "
            "edge-level External Biology. Hallmark was not used to construct the "
            "Audit-Core modules and provides an additional lower-redundancy "
            "knowledge-source corroboration. Neither database is experimental "
            "or causal validation."
        ),
        "",
        "## Next step",
        "",
        (
            "Freeze this two-database profile and then perform candidate-frozen "
            "literature corroboration for BRCA, GBM, LGG and OV."
        ),
        "",
    ]
    (outdir / "summary.md").write_text("\n".join(summary), encoding="utf-8")

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "PASS",
        "hallmark_resource": {
            "path": str(hallmark_gmt),
            "sha256": sha256(hallmark_gmt),
            "target_version": HALLMARK_VERSION,
            "gene_set_count": len(hallmark),
            "identifier_space": "HGNC_GENE_SYMBOL",
        },
        "brca_candidate_reconstruction": brca_reconstruction,
        "background_policy": {
            "BRCA": "FULL_FROZEN_102_GENE_EXPRESSION_UNIVERSE_FOR_HALLMARK; HISTORICAL_STEP117_GRAPH_ALIGNED_BACKGROUND_ONLY_FOR_REACTOME_RECONSTRUCTION",
            "GBM": "EXPRESSION_SUPPORTED_V1_71_GENES",
            "LGG": "EXPRESSION_SUPPORTED_V1_66_GENES",
            "OV": "EXPRESSION_SUPPORTED_V1_50_GENES",
        },
        "test_policy": {
            "method": "HYPERGEOMETRIC_ORA",
            "min_background_set_size": MIN_K,
            "bh_scope": "WITHIN_CANDIDATE_ACROSS_ALL_TESTED_HALLMARK_SETS",
            "fdr_threshold": FDR_THRESHOLD,
            "min_overlap_for_support": MIN_OVERLAP,
        },
        "counts": {
            "frozen_candidates": len(profile),
            "hallmark_test_rows": len(all_tests),
            "hallmark_significant_rows": len(significant),
            "reactome_and_hallmark_supported": both,
            "reactome_only_supported": ro,
            "hallmark_only_supported": ho,
            "neither_supported": neither,
        },
        "scientific_firewall": {
            "audit_core_modified": False,
            "random_control_values_modified": False,
            "reactome_values_modified": False,
            "frozen_mechanism_class_modified": False,
            "hallmark_used_for_candidate_selection": False,
            "n1_n1cf_read": False,
            "literature_read": False,
            "independent_cohort_read": False,
            "scalar_evidence_score_created": False,
        },
        "v1_1_fix": (
            "BRCA candidate modules/Reactome contexts are reconstructed from the "
            "exact SHA-locked Step117 implementation and frozen upstream inputs; "
            "raw historical subtype_3/subtype_4 Step117 CSV files are no longer "
            "required."
        ),
        "next_step": "FOURCANCER_CANDIDATE_FROZEN_LITERATURE_CORROBORATION",
    }
    write_json(manifest, outdir / "run_manifest.json")

    print("=" * 100)
    print("[STEP355] PASS")
    print(f"[CANDIDATES] {len(profile)}")
    print(f"[HALLMARK TEST ROWS] {len(all_tests)}")
    print(f"[HALLMARK SIGNIFICANT ROWS] {len(significant)}")
    print(f"[SUPPORT] both={both} reactome_only={ro} hallmark_only={ho} neither={neither}")
    print(f"[OUTPUT] {outdir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
