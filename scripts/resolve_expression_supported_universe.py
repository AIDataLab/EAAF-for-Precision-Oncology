#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

VAR_TOL = 1e-12


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(x, path):
    Path(path).write_text(
        json.dumps(x, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def norm(x):
    return str(x).strip().upper()


def read_expr(path):
    df = pd.read_csv(path, low_memory=False)
    if "sample_id" not in df.columns:
        raise RuntimeError(f"missing sample_id: {path}")
    ids = df["sample_id"].astype(str).tolist()
    x = df.drop(columns=["sample_id"]).copy()
    x.columns = [norm(c) for c in x.columns]
    x = x.apply(pd.to_numeric, errors="raise")
    x.index = ids
    return x


def read_labels(path):
    df = pd.read_csv(path, low_memory=False)
    if not {"sample_id","subtype"}.issubset(df.columns):
        raise RuntimeError(f"invalid labels schema: {path}")
    y = pd.Series(
        pd.to_numeric(df["subtype"], errors="raise").astype(int).to_numpy(),
        index=df["sample_id"].astype(str),
        name="subtype",
    )
    return y, df[["sample_id","subtype"]].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical-registry", required=True)
    ap.add_argument("--step126c-root", required=True)
    ap.add_argument("--step126d-root", required=True)
    ap.add_argument("--step126e1-root", required=True)
    ap.add_argument("--step126e2-root", required=True)
    ap.add_argument(
        "--network-input-root",
        default="/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs",
    )
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    reg = pd.read_csv(args.canonical_registry)
    croot = Path(args.step126c_root).resolve()
    droot = Path(args.step126d_root).resolve()
    e1root = Path(args.step126e1_root).resolve()
    e2root = Path(args.step126e2_root).resolve()
    input_root = Path(args.network_input_root).resolve()
    out = Path(args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)

    e2_manifest = json.loads(
        (e2root/"run_manifest.json").read_text(encoding="utf-8")
    )
    if e2_manifest.get("status") != "VARIANCE_AWARE_COMPATIBILITY_RESOLUTION_PASS":
        raise RuntimeError(
            "Step126E2 must PASS before Step126F. "
            f"Observed={e2_manifest.get('status')}"
        )

    e1_var = pd.read_csv(e1root/"subtype_variance_qc.csv")

    global_rows = []
    gene_rows = []
    registry_rows = []

    for rr in reg.itertuples(index=False):
        ds = str(rr.dataset)
        print(f"[EXPRESSION-SUPPORTED UNIVERSE] {ds}", flush=True)

        expr_path = Path(rr.expression_path).resolve()
        labels_path = Path(rr.labels_path).resolve()
        expr = read_expr(expr_path)
        labels, labels_df = read_labels(labels_path)

        if list(expr.index) != list(labels.index):
            raise RuntimeError(f"{ds}: expression/label order mismatch")

        global_var = expr.var(axis=0, ddof=0)
        global_zero = set(global_var.index[global_var <= VAR_TOL].tolist())
        global_supported = [
            g for g in expr.columns if g not in global_zero
        ]

        subtype_zero_sets = {}
        for subtype in sorted(labels.unique()):
            X = expr.loc[labels == subtype]
            v = X.var(axis=0, ddof=0)
            subtype_zero_sets[int(subtype)] = set(
                v.index[v <= VAR_TOL].tolist()
            )

        subtype_union = set().union(*subtype_zero_sets.values())
        subtype_intersection = set(expr.columns)
        for s in subtype_zero_sets.values():
            subtype_intersection &= s

        global_variable_subtype_constant = subtype_union - global_zero
        global_zero_not_all_subtypes = global_zero - subtype_intersection

        if global_zero_not_all_subtypes:
            raise RuntimeError(
                f"{ds}: impossible/inconsistent state: globally constant genes "
                f"not constant in every subtype: "
                f"{sorted(global_zero_not_all_subtypes)[:20]}"
            )

        # Validate E1 counts/list semantics against current canonical source.
        e1_ds = e1_var[e1_var["dataset"].astype(str) == ds]
        for subtype, zset in subtype_zero_sets.items():
            hit = e1_ds[e1_ds["subtype"] == subtype]
            if len(hit) != 1:
                raise RuntimeError(f"{ds} subtype {subtype}: E1 row missing")
            e1_count = int(hit.iloc[0]["zero_variance_count"])
            if e1_count != len(zset):
                raise RuntimeError(
                    f"{ds} subtype {subtype}: E1 zero count {e1_count} "
                    f"!= recomputed {len(zset)}"
                )

        fixed_dataset_universe_sufficient = (
            len(global_variable_subtype_constant) == 0
        )
        policy = (
            "FIXED_DATASET_LEVEL_EXPRESSION_SUPPORTED_UNIVERSE"
            if fixed_dataset_universe_sufficient
            else
            "DATASET_LEVEL_GLOBAL_FILTER_PLUS_SUBTYPE_METHOD_ADMISSIBILITY"
        )

        analysis_dir = input_root / ds / "expression_supported_v1"
        analysis_dir.mkdir(parents=True, exist_ok=True)

        analysis_expr = expr.loc[:, global_supported].copy()
        expr_out = analysis_dir / f"{ds}_expression_sample_by_gene.csv"
        temp = analysis_expr.copy()
        temp.insert(0, "sample_id", analysis_expr.index)
        temp.to_csv(expr_out, index=False)

        labels_out = analysis_dir / f"{ds}_sample_labels.csv"
        labels_df.to_csv(labels_out, index=False)

        genes_out = analysis_dir / f"{ds}_gene_universe.txt"
        genes_out.write_text(
            "\n".join(global_supported) + "\n",
            encoding="utf-8"
        )

        map_df = pd.DataFrame({
            "gene": expr.columns,
            "canonical_gene": True,
            "global_variance": [
                float(global_var[g]) for g in expr.columns
            ],
            "global_expression_supported": [
                g not in global_zero for g in expr.columns
            ],
            "availability_class": [
                (
                    "EXPRESSION_UNAVAILABLE_GLOBAL_CONSTANT"
                    if g in global_zero
                    else (
                        "GLOBAL_VARIABLE_SUBTYPE_CONSTANT"
                        if g in global_variable_subtype_constant
                        else "EXPRESSION_SUPPORTED_ALL_SUBTYPES"
                    )
                )
                for g in expr.columns
            ],
        })
        map_out = analysis_dir / f"{ds}_canonical_to_analysis_gene_map.csv"
        map_df.to_csv(map_out, index=False)

        for r in map_df.itertuples(index=False):
            gene_rows.append({
                "dataset": ds,
                "gene": r.gene,
                "global_variance": r.global_variance,
                "global_expression_supported": r.global_expression_supported,
                "availability_class": r.availability_class,
            })

        # Deterministically subset existing GIRAFFE priors; no new biological
        # information is introduced and FIMO is not rerun.
        motif_in = droot / ds / f"giraffe_{ds.lower()}_motif_prior.csv"
        ppi_in = croot / ds / f"giraffe_{ds.lower()}_ppi_prior.csv"
        if not motif_in.exists() or not ppi_in.exists():
            raise FileNotFoundError(
                f"{ds}: missing Step126C/D GIRAFFE prior"
            )

        motif = pd.read_csv(motif_in, index_col=0)
        motif.index = motif.index.map(norm)
        motif.columns = [norm(c) for c in motif.columns]
        analysis_tfs = [
            tf for tf in motif.columns
            if tf in set(global_supported)
        ]
        motif_sub = motif.loc[global_supported, analysis_tfs]

        ppi = pd.read_csv(ppi_in, index_col=0)
        ppi.index = ppi.index.map(norm)
        ppi.columns = [norm(c) for c in ppi.columns]
        ppi_sub = ppi.loc[analysis_tfs, analysis_tfs]

        motif_out = analysis_dir / f"{ds}_giraffe_motif_prior.csv"
        ppi_out = analysis_dir / f"{ds}_giraffe_ppi_prior.csv"
        tf_out = analysis_dir / f"{ds}_giraffe_selected_source_tfs.txt"
        motif_sub.to_csv(motif_out)
        ppi_sub.to_csv(ppi_out)
        tf_out.write_text(
            "\n".join(analysis_tfs) + "\n", encoding="utf-8"
        )

        if not np.allclose(
            ppi_sub.to_numpy(float),
            ppi_sub.to_numpy(float).T,
            atol=1e-12,
            rtol=0,
        ):
            raise RuntimeError(f"{ds}: subset GIRAFFE PPI not symmetric")
        if len(ppi_sub) and not np.allclose(
            np.diag(ppi_sub.to_numpy(float)),
            1.0,
            atol=1e-12,
            rtol=0,
        ):
            raise RuntimeError(f"{ds}: subset GIRAFFE PPI diag != 1")

        manifest = {
            "step": "126F_EXPRESSION_SUPPORTED_UNIVERSE_V1_0",
            "dataset": ds,
            "created_utc": utc_now(),
            "variance_threshold": VAR_TOL,
            "canonical_gene_count": len(expr.columns),
            "global_constant_gene_count": len(global_zero),
            "global_constant_genes": sorted(global_zero),
            "analysis_gene_count": len(global_supported),
            "analysis_genes": global_supported,
            "subtype_zero_variance_union_count": len(subtype_union),
            "all_subtype_constant_gene_count": len(subtype_intersection),
            "global_variable_subtype_constant_gene_count":
                len(global_variable_subtype_constant),
            "global_variable_subtype_constant_genes":
                sorted(global_variable_subtype_constant),
            "fixed_dataset_level_universe_sufficient":
                fixed_dataset_universe_sufficient,
            "formal_policy": policy,
            "canonical_inputs_overwritten": False,
            "canonical_gene_universe_preserved": True,
            "derived_analysis_universe_created": True,
            "gesubnet_model_retrained": False,
            "giraffe_fimo_rerun": False,
            "giraffe_prior_operation":
                "deterministic subset of frozen Step126C/D priors",
            "outputs": {
                "expression": {
                    "path": str(expr_out),
                    "sha256": sha256(expr_out),
                },
                "labels": {
                    "path": str(labels_out),
                    "sha256": sha256(labels_out),
                },
                "genes": {
                    "path": str(genes_out),
                    "sha256": sha256(genes_out),
                },
                "gene_map": {
                    "path": str(map_out),
                    "sha256": sha256(map_out),
                },
                "giraffe_motif": {
                    "path": str(motif_out),
                    "sha256": sha256(motif_out),
                },
                "giraffe_ppi": {
                    "path": str(ppi_out),
                    "sha256": sha256(ppi_out),
                },
                "giraffe_tfs": {
                    "path": str(tf_out),
                    "sha256": sha256(tf_out),
                },
            },
        }
        manifest_out = analysis_dir / "analysis_universe_manifest.json"
        write_json(manifest, manifest_out)

        global_rows.append({
            "dataset": ds,
            "canonical_gene_count": len(expr.columns),
            "global_constant_gene_count": len(global_zero),
            "analysis_gene_count": len(global_supported),
            "subtype_zero_variance_union_count": len(subtype_union),
            "all_subtype_constant_gene_count":
                len(subtype_intersection),
            "global_variable_subtype_constant_gene_count":
                len(global_variable_subtype_constant),
            "fixed_dataset_level_universe_sufficient":
                fixed_dataset_universe_sufficient,
            "formal_policy": policy,
            "giraffe_source_tf_count_after_global_filter":
                len(analysis_tfs),
        })

        registry_rows.append({
            "dataset": ds,
            "expression_path": str(expr_out),
            "labels_path": str(labels_out),
            "gene_universe_path": str(genes_out),
            "gene_map_path": str(map_out),
            "analysis_manifest_path": str(manifest_out),
            "giraffe_motif_prior_path": str(motif_out),
            "giraffe_ppi_prior_path": str(ppi_out),
            "giraffe_tf_file": str(tf_out),
            "gene_count": len(global_supported),
            "formal_policy": policy,
        })

    global_df = pd.DataFrame(global_rows)
    genes_df = pd.DataFrame(gene_rows)
    registry_df = pd.DataFrame(registry_rows)

    global_df.to_csv(out/"global_variance_qc.csv", index=False)
    genes_df.to_csv(out/"gene_availability_classification.csv", index=False)
    registry_df.to_csv(out/"analysis_universe_registry.csv", index=False)

    all_fixed = bool(
        global_df["fixed_dataset_level_universe_sufficient"].all()
    )
    status = (
        "FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY"
        if all_fixed
        else "MIXED_GLOBAL_AND_SUBTYPE_ADMISSIBILITY_REQUIRED"
    )

    lines = [
        "# Step126F Expression-supported Analysis Universe Resolution",
        "",
        f"- Status: **{status}**",
        f"- all datasets can use a fixed dataset-level supported universe: **{all_fixed}**",
        "- canonical_v1 overwritten: **False**",
        "- GeSuBNet retrained: **False**",
        "- GIRAFFE FIMO rerun: **False**",
        "",
        "## Dataset resolution",
        "",
        global_df.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Genes with global variance <=1e-12 are not called biologically absent. "
        "They are expression-unavailable for expression-driven network reconstruction "
        "in this dataset. The immutable canonical input is retained for provenance; "
        "formal expression-driven analyses use the derived expression_supported_v1 universe.",
        "",
        "If `global_variable_subtype_constant_gene_count` is zero, the same fixed "
        "analysis universe can be used for every subtype and every expression-driven "
        "method, which is directly analogous to the frozen BRCA 146→102 resolution.",
        "",
        "Existing GeSuBNet trained assets are not rerun here. Their candidate/output "
        "edges should be intersected with the derived analysis universe before unified "
        "registration, as was done when BRCA GeSuBNet assets were restricted to the "
        "expression-supported universe.",
        "",
        "## Next step",
        "",
        "If status is FIXED_EXPRESSION_SUPPORTED_UNIVERSES_READY, use "
        "analysis_universe_registry.csv as the sole expression-driven input contract "
        "for formal LGG network construction and Native Audit. Patch/wrap the legacy "
        "Pearson/Spearman/WGCNA/Tree-GRN/DAGMA/GRNFormer/RegDiffusion/GIRAFFE runners "
        "against this registry rather than repeatedly filtering the same global constants."
    ]
    (out/"summary.md").write_text("\n".join(lines), encoding="utf-8")

    top_manifest = {
        "step": "126F_EXPRESSION_SUPPORTED_UNIVERSE_RESOLUTION_V1_0",
        "created_utc": utc_now(),
        "status": status,
        "variance_threshold": VAR_TOL,
        "canonical_inputs_overwritten": False,
        "derived_analysis_inputs_created": True,
        "all_datasets_fixed_universe_ready": all_fixed,
        "network_construction_performed": False,
        "native_audit_performed": False,
        "benchmark_performed": False,
        "fei_performed": False,
        "gesubnet_retrained": False,
        "giraffe_fimo_rerun": False,
        "inputs": {
            "canonical_registry": str(
                Path(args.canonical_registry).resolve()
            ),
            "canonical_registry_sha256":
                sha256(Path(args.canonical_registry).resolve()),
            "step126e2_manifest_sha256":
                sha256(e2root/"run_manifest.json"),
        },
    }
    write_json(top_manifest, out/"run_manifest.json")

    print("[DONE]", status, flush=True)
    print(global_df.to_string(index=False), flush=True)
    print("[OUTPUT]", out, flush=True)


if __name__ == "__main__":
    main()
