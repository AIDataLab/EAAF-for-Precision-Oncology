#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse, hashlib, json, re, shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path, chunk=1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(obj, path):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )


def detect_label_column(df):
    # Prefer semantic names first.
    preferred = [
        "Subtype", "subtype", "label", "Label", "class", "Class",
        "cluster", "Cluster", "subtype_num", "Subtype_num"
    ]
    for c in preferred:
        if c in df.columns:
            x = pd.to_numeric(df[c], errors="coerce")
            if x.notna().all():
                return c

    # Otherwise find numeric columns with a plausible number of classes.
    candidates = []
    for c in df.columns:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().all():
            nunique = int(x.nunique())
            if 2 <= nunique <= 20:
                candidates.append((c, nunique))
    if len(candidates) == 1:
        return candidates[0][0]
    if len(candidates) > 1:
        semantic = [
            x for x in candidates
            if any(k in str(x[0]).lower() for k in ["subtype","label","class","cluster"])
        ]
        if len(semantic) == 1:
            return semantic[0][0]
    raise RuntimeError(
        "Could not uniquely identify label column. "
        f"Columns={list(df.columns)} candidates={candidates}"
    )


def normalize_gene(x):
    return str(x).strip().upper()


def read_tf_symbols(path):
    df = pd.read_csv(path, low_memory=False)
    preferred = ["TF", "tf", "gene", "Gene", "symbol", "Symbol", "gene_symbol"]
    for c in preferred:
        if c in df.columns:
            vals = df[c].dropna().map(normalize_gene)
            return sorted(set(v for v in vals if v))
    # Fallback: first column only, never pool all columns.
    vals = df.iloc[:,0].dropna().map(normalize_gene)
    return sorted(set(v for v in vals if v))


def parse_meme_ids(path):
    ids = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MOTIF "):
                parts = line.strip().split()
                if len(parts) >= 2:
                    ids.append(normalize_gene(parts[1]))
    return sorted(set(ids))


def read_string_gene_edges(info_path, links_path, min_score):
    # STRING v12 protein info is tab-separated.
    info = pd.read_csv(info_path, sep="\t", compression="gzip", low_memory=False)
    id_candidates = [
        "protein_external_id", "#string_protein_id", "string_protein_id",
        "protein_id"
    ]
    name_candidates = ["preferred_name", "preferred_name ", "gene", "symbol"]

    id_col = next((c for c in id_candidates if c in info.columns), None)
    name_col = next((c for c in name_candidates if c in info.columns), None)
    if id_col is None or name_col is None:
        raise RuntimeError(
            f"Cannot resolve STRING info columns. Available={list(info.columns)}"
        )

    id_to_gene = {
        str(pid): normalize_gene(g)
        for pid, g in zip(info[id_col], info[name_col])
        if pd.notna(pid) and pd.notna(g)
    }

    links = pd.read_csv(
        links_path, sep=r"\s+", compression="gzip", low_memory=False
    )
    needed = ["protein1", "protein2"]
    if not all(c in links.columns for c in needed):
        raise RuntimeError(
            f"Cannot resolve STRING link endpoints. Available={list(links.columns)}"
        )
    score_col = "combined_score" if "combined_score" in links.columns else None
    if score_col is None:
        numeric_cols = [
            c for c in links.columns
            if c not in ["protein1","protein2"]
            and pd.api.types.is_numeric_dtype(links[c])
        ]
        if not numeric_cols:
            raise RuntimeError("No usable STRING physical score column.")
        score_col = numeric_cols[-1]

    links = links[pd.to_numeric(links[score_col], errors="coerce") >= float(min_score)].copy()
    links["gene1"] = links["protein1"].map(id_to_gene)
    links["gene2"] = links["protein2"].map(id_to_gene)
    links = links.dropna(subset=["gene1","gene2"])
    links = links[links["gene1"] != links["gene2"]].copy()

    a = np.minimum(links["gene1"].to_numpy(dtype=str), links["gene2"].to_numpy(dtype=str))
    b = np.maximum(links["gene1"].to_numpy(dtype=str), links["gene2"].to_numpy(dtype=str))
    out = pd.DataFrame({"gene_a":a, "gene_b":b}).drop_duplicates()
    return out


def canonicalize_dataset(ds_cfg, canonical_root):
    ds = ds_cfg["dataset_id"]
    node_p = Path(ds_cfg["node_file"])
    label_p = Path(ds_cfg["label_file"])
    prior_p = Path(ds_cfg["prior_edge_file"])

    observed = {
        "node": sha256(node_p),
        "label": sha256(label_p),
        "prior": sha256(prior_p),
    }
    expected = {
        "node": ds_cfg["expected_node_sha256"],
        "label": ds_cfg["expected_label_sha256"],
        "prior": ds_cfg["expected_prior_edge_sha256"],
    }
    if observed != expected:
        raise RuntimeError(
            f"{ds}: source hash mismatch. observed={observed}, expected={expected}"
        )

    node = pd.read_csv(node_p, low_memory=False)
    genes_original = node.iloc[:,0].astype(str).str.strip().tolist()
    genes = [normalize_gene(g) for g in genes_original]
    if len(set(genes)) != len(genes):
        raise RuntimeError(f"{ds}: duplicate genes after uppercase normalization.")

    sample_ids = [str(x) for x in node.columns[1:]]
    expr_gene_by_sample = node.iloc[:,1:].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(expr_gene_by_sample.to_numpy(dtype=float)).all():
        raise RuntimeError(f"{ds}: non-finite expression.")

    expression = expr_gene_by_sample.T.copy()
    expression.columns = genes
    expression.insert(0, "sample_id", sample_ids)

    labels_raw = pd.read_csv(label_p, low_memory=False)
    label_col = detect_label_column(labels_raw)
    y = pd.to_numeric(labels_raw[label_col], errors="raise").astype(int)
    if len(y) != len(sample_ids):
        raise RuntimeError(f"{ds}: sample/label count mismatch.")
    subtype_ids = sorted(y.unique().tolist())
    if subtype_ids != list(range(len(subtype_ids))):
        raise RuntimeError(
            f"{ds}: labels must be contiguous 0..K-1; got {subtype_ids}"
        )
    labels = pd.DataFrame({"sample_id":sample_ids, "subtype":y.to_numpy()})

    prior = pd.read_csv(prior_p, low_memory=False)
    if prior.shape[1] < 2:
        raise RuntimeError(f"{ds}: prior edge file has <2 columns.")
    u = pd.to_numeric(prior.iloc[:,0], errors="raise").astype(int)
    v = pd.to_numeric(prior.iloc[:,1], errors="raise").astype(int)
    if (u < 0).any() or (v < 0).any() or (u >= len(genes)).any() or (v >= len(genes)).any():
        raise RuntimeError(f"{ds}: prior edge endpoint out of range.")

    mapped_prior = pd.DataFrame({
        "source_idx":u,
        "target_idx":v,
        "source_gene":[genes[i] for i in u],
        "target_gene":[genes[i] for i in v],
    })
    mapped_prior = mapped_prior[mapped_prior["source_idx"] != mapped_prior["target_idx"]].copy()

    outdir = Path(canonical_root) / ds / "canonical_v1"
    outdir.mkdir(parents=True, exist_ok=True)

    expr_out = outdir / f"{ds}_expression_sample_by_gene.csv"
    labels_out = outdir / f"{ds}_sample_labels.csv"
    genes_out = outdir / f"{ds}_gene_universe.txt"
    prior_out = outdir / f"{ds}_gesubnet_prior_edges_mapped.csv"

    expression.to_csv(expr_out, index=False)
    labels.to_csv(labels_out, index=False)
    genes_out.write_text("\n".join(genes) + "\n", encoding="utf-8")
    mapped_prior.to_csv(prior_out, index=False)

    manifest = {
        "dataset": ds,
        "created_utc": utc_now(),
        "source_hashes_verified": True,
        "source_files": {
            "node": str(node_p),
            "label": str(label_p),
            "prior_edge": str(prior_p),
        },
        "source_sha256": observed,
        "label_source_column": label_col,
        "gene_count": len(genes),
        "sample_count": len(sample_ids),
        "subtype_ids": subtype_ids,
        "subtype_counts": {
            str(int(k)): int(v)
            for k,v in y.value_counts().sort_index().items()
        },
        "canonical_outputs": {
            "expression": {"path":str(expr_out), "sha256":sha256(expr_out)},
            "labels": {"path":str(labels_out), "sha256":sha256(labels_out)},
            "genes": {"path":str(genes_out), "sha256":sha256(genes_out)},
            "mapped_prior": {"path":str(prior_out), "sha256":sha256(prior_out)},
        },
        "brca_rows_reused": False,
        "brca_gene_universe_forced": False,
    }
    write_json(manifest, outdir / "canonical_manifest.json")

    return {
        "dataset":ds,
        "genes":genes,
        "gene_set":set(genes),
        "subtype_ids":subtype_ids,
        "expression_path":str(expr_out),
        "labels_path":str(labels_out),
        "gene_universe_path":str(genes_out),
        "mapped_prior_path":str(prior_out),
        "canonical_manifest_path":str(outdir/"canonical_manifest.json"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    cfg = load_json(args.config)
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)

    canonical = []
    for ds_cfg in cfg["datasets"]:
        ds = ds_cfg["dataset_id"]
        print(f"[CANONICAL FREEZE] {ds}", flush=True)
        canonical.append(
            canonicalize_dataset(ds_cfg, cfg["canonical_root"])
        )

    # ---------------- GRNFormer preflight ----------------
    grn = cfg["grnformer"]
    repo = Path(grn["repo"])
    ckpt = Path(grn["checkpoint"])
    tf_file = Path(grn["tf_file"])

    grn_global_checks = {
        "repo_exists": repo.exists(),
        "infer_grn_exists": (repo/"infer_grn.py").exists(),
        "checkpoint_exists": ckpt.exists(),
        "tf_file_exists": tf_file.exists(),
    }
    if ckpt.exists():
        grn_global_checks["checkpoint_sha256_match"] = (
            sha256(ckpt) == grn["checkpoint_expected_sha256"]
        )
    else:
        grn_global_checks["checkpoint_sha256_match"] = False
    if tf_file.exists():
        grn_global_checks["tf_file_sha256_match"] = (
            sha256(tf_file) == grn["tf_file_expected_sha256"]
        )
    else:
        grn_global_checks["tf_file_sha256_match"] = False

    tf_symbols = read_tf_symbols(tf_file) if tf_file.exists() else []
    tf_set = set(tf_symbols)

    grn_rows = []
    target_n = int(grn["native_candidate_target_n"])
    for x in canonical:
        genes = x["gene_set"]
        tf_overlap = sorted(genes & tf_set)
        directed_capacity = sum(len(genes)-1 for tf in tf_overlap if tf in genes)
        # skeleton capacity cannot exceed directed capacity; this conservative
        # lower-level gate only checks whether Top-N is even possible.
        capacity_pass = directed_capacity >= target_n
        grn_rows.append({
            "dataset":x["dataset"],
            "gene_count":len(genes),
            "human_tf_annotation_count":len(tf_set),
            "tf_overlap_count":len(tf_overlap),
            "tf_overlap_genes":"|".join(tf_overlap),
            "directed_admissible_capacity_upper":directed_capacity,
            "native_candidate_target_n":target_n,
            "input_capacity_pass":capacity_pass,
            "repo_checkpoint_tf_assets_pass":all(grn_global_checks.values()),
            "preflight_pass":bool(capacity_pass and all(grn_global_checks.values())),
        })
    grn_df = pd.DataFrame(grn_rows)
    grn_df.to_csv(out/"grnformer_preflight.csv", index=False)

    # ---------------- GIRAFFE source-asset preflight ----------------
    gir = cfg["giraffe"]
    meme = Path(gir["meme_file"])
    tss = Path(gir["tss_file"])
    rds = Path(gir["cisbp_rds"])
    string_links = Path(gir["string_physical_links"])
    string_info = Path(gir["string_protein_info"])
    fimo = shutil.which("fimo")

    gir_asset_checks = {
        "meme_exists":meme.exists(),
        "tss_exists":tss.exists(),
        "cisbp_rds_exists":rds.exists(),
        "string_links_exists":string_links.exists(),
        "string_info_exists":string_info.exists(),
        "fimo_available":fimo is not None,
    }

    motif_ids = set(parse_meme_ids(meme)) if meme.exists() else set()
    string_edges = None
    string_error = ""
    if string_links.exists() and string_info.exists():
        try:
            string_edges = read_string_gene_edges(
                string_info, string_links,
                gir["generic_string_preflight_min_score"]
            )
        except Exception as e:
            string_error = repr(e)

    gir_rows = []
    for x in canonical:
        genes = x["gene_set"]
        motif_tf_overlap = sorted(genes & motif_ids)
        if string_edges is not None:
            sub = string_edges[
                string_edges["gene_a"].isin(genes)
                & string_edges["gene_b"].isin(genes)
            ].copy()
            ppi_edges = len(sub)
            ppi_genes = set(sub["gene_a"]) | set(sub["gene_b"])
        else:
            ppi_edges = 0
            ppi_genes = set()

        # Candidate capacity heuristic: motif-compatible TFs x targets.
        directed_capacity = sum(len(genes)-1 for tf in motif_tf_overlap)
        capacity_pass = directed_capacity >= int(gir["native_candidate_target_n"])

        gir_rows.append({
            "dataset":x["dataset"],
            "gene_count":len(genes),
            "cisbp_motif_id_count":len(motif_ids),
            "motif_tf_overlap_count":len(motif_tf_overlap),
            "motif_tf_overlap_genes":"|".join(motif_tf_overlap),
            "generic_string_physical_edge_count_in_gene_universe":int(ppi_edges),
            "generic_string_gene_coverage_count":len(ppi_genes),
            "generic_string_gene_coverage_fraction":(
                len(ppi_genes)/len(genes) if genes else np.nan
            ),
            "candidate_capacity_upper":directed_capacity,
            "native_candidate_target_n":int(gir["native_candidate_target_n"]),
            "candidate_capacity_pass":capacity_pass,
            "public_source_assets_pass":all(gir_asset_checks.values()),
            "formal_prior_built":False,
            "preflight_status":(
                "READY_FOR_DATASET_SPECIFIC_PRIOR_BUILD"
                if capacity_pass and all(gir_asset_checks.values()) and not string_error
                else "REQUIRES_REVIEW"
            ),
            "string_parse_error":string_error,
        })
    gir_df = pd.DataFrame(gir_rows)
    gir_df.to_csv(out/"giraffe_source_preflight.csv", index=False)

    can_df = pd.DataFrame([
        {
            "dataset":x["dataset"],
            "subtype_count":len(x["subtype_ids"]),
            "subtype_ids":"|".join(map(str,x["subtype_ids"])),
            "expression_path":x["expression_path"],
            "labels_path":x["labels_path"],
            "gene_universe_path":x["gene_universe_path"],
            "mapped_prior_path":x["mapped_prior_path"],
            "canonical_manifest_path":x["canonical_manifest_path"],
        }
        for x in canonical
    ])
    can_df.to_csv(out/"canonical_input_registry.csv", index=False)

    full_grn_pass = bool(grn_df["preflight_pass"].all())
    giraffe_ready = bool(
        gir_df["preflight_status"].eq("READY_FOR_DATASET_SPECIFIC_PRIOR_BUILD").all()
    )

    status = (
        "CANONICAL_INPUTS_FROZEN_METHOD_PREFLIGHT_PASS"
        if full_grn_pass and giraffe_ready
        else "CANONICAL_INPUTS_FROZEN_METHOD_PREFLIGHT_REQUIRES_REVIEW"
    )

    lines = [
        "# Step126B Canonical Input Freeze + Method-specific Preflight",
        "",
        f"- Status: **{status}**",
        "- canonical input hashes verified against Step126A: **True**",
        f"- GRNFormer preflight all pass: **{full_grn_pass}**",
        f"- GIRAFFE source preflight ready for prior build: **{giraffe_ready}**",
        "",
        "## Canonical inputs",
        "",
        can_df.to_markdown(index=False),
        "",
        "## GRNFormer",
        "",
        grn_df.to_markdown(index=False),
        "",
        "## GIRAFFE",
        "",
        gir_df.to_markdown(index=False),
        "",
        "## Scientific boundary",
        "",
        "- No BRCA candidate edges, modules, Reference Map rows, or subtype mappings are copied.",
        "- GRNFormer reuses the same frozen pretrained checkpoint and human TF annotation; only target-cancer expression/gene universe changes.",
        "- GIRAFFE does NOT reuse BRCA/breast-specific prior rows. This step only checks public CIS-BP/STRING source compatibility.",
        "- Formal dataset-specific GIRAFFE motif/PPI matrices must be built next under a frozen cross-cancer prior policy.",
        "- No network model was fit in Step126B.",
    ]
    (out/"summary.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "step":"126B_MULTICANCER_CANONICAL_FREEZE_METHOD_PREFLIGHT_V1_0",
        "created_utc":utc_now(),
        "status":status,
        "datasets":[x["dataset"] for x in canonical],
        "grnformer_global_checks":grn_global_checks,
        "giraffe_source_asset_checks":gir_asset_checks,
        "grnformer_all_pass":full_grn_pass,
        "giraffe_ready_for_prior_build":giraffe_ready,
        "brca_candidate_edges_reused":False,
        "brca_reference_map_rows_reused":False,
        "brca_mechanism_modules_reused":False,
        "network_construction_performed":False,
        "native_audit_performed":False,
        "benchmark_performed":False,
        "fei_performed":False,
    }
    write_json(manifest, out/"run_manifest.json")

    print(f"[PASS] Step126B completed: {status}", flush=True)
    print(f"[OUTPUT] {out}", flush=True)


if __name__ == "__main__":
    main()
