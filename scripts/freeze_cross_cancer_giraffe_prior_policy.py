#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_MEME = Path(
    "/data/WJR/gesubnet_agent/external/giraffe_external_assets/"
    "figr_cisbp_hg38/human_pfms_v4_meme.txt"
)
DEFAULT_TSS = Path(
    "/data/WJR/gesubnet_agent/external/giraffe_external_assets/"
    "figr_cisbp_hg38/hg38TSSRanges.txt"
)
DEFAULT_STRING_LINKS = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/raw/"
    "9606.protein.physical.links.v12.0.txt.gz"
)
DEFAULT_STRING_INFO = Path(
    "/data/WJR/gesubnet_agent/1_native_gen_network_explainer/"
    "04_biological_validation/external_databases/raw/"
    "9606.protein.info.v12.0.txt.gz"
)

POLICY_ID = "GIRAFFE_CROSS_CANCER_PUBLIC_PRIOR_POLICY_V1_0"
STRING_MIN_SCORE = 400.0
FIMO_P_THRESHOLD = 1e-4
NATIVE_TARGET_N = 300


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_json(obj, path):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def norm_gene(x):
    return str(x).strip().upper()


def parse_meme_ids(path):
    ids = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MOTIF "):
                parts = line.strip().split()
                if len(parts) >= 2:
                    ids.append(norm_gene(parts[1]))
    return sorted(set(ids))


def read_gene_universe(path):
    genes = [
        norm_gene(x)
        for x in Path(path).read_text(encoding="utf-8").splitlines()
        if norm_gene(x)
    ]
    if len(genes) != len(set(genes)):
        raise RuntimeError(f"Duplicate genes in canonical universe: {path}")
    return genes


def resolve_tss_gene_column(tss):
    preferred = [
        "gene_name", "gene", "Gene", "symbol", "Symbol",
        "gene_symbol", "GeneSymbol", "name2"
    ]
    for c in preferred:
        if c in tss.columns:
            return c
    # Fallback: inspect a string column with reasonable gene-like uniqueness.
    candidates = []
    for c in tss.columns:
        if tss[c].dtype == object:
            vals = tss[c].dropna().astype(str).str.strip()
            if len(vals) and vals.nunique() > 100:
                candidates.append(c)
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        "Could not resolve TSS gene column. "
        f"Available columns={list(tss.columns)}; fallback candidates={candidates}"
    )


def load_string_edges(info_path, links_path, min_score):
    info = pd.read_csv(
        info_path, sep="\t", compression="gzip", low_memory=False
    )
    id_col = next(
        (
            c for c in [
                "protein_external_id", "#string_protein_id",
                "string_protein_id", "protein_id"
            ]
            if c in info.columns
        ),
        None,
    )
    name_col = next(
        (
            c for c in ["preferred_name", "gene", "symbol"]
            if c in info.columns
        ),
        None,
    )
    if id_col is None or name_col is None:
        raise RuntimeError(
            f"Cannot resolve STRING info columns. columns={list(info.columns)}"
        )

    id_to_gene = {
        str(pid): norm_gene(g)
        for pid, g in zip(info[id_col], info[name_col])
        if pd.notna(pid) and pd.notna(g)
    }
    string_mappable_genes = set(id_to_gene.values())

    links = pd.read_csv(
        links_path, sep=r"\s+", compression="gzip", low_memory=False
    )
    if "protein1" not in links.columns or "protein2" not in links.columns:
        raise RuntimeError(
            f"STRING links endpoints unresolved. columns={list(links.columns)}"
        )
    score_col = (
        "combined_score"
        if "combined_score" in links.columns
        else None
    )
    if score_col is None:
        numeric = [
            c for c in links.columns
            if c not in {"protein1", "protein2"}
            and pd.api.types.is_numeric_dtype(links[c])
        ]
        if not numeric:
            raise RuntimeError("No usable STRING score column.")
        score_col = numeric[-1]

    score = pd.to_numeric(links[score_col], errors="coerce")
    links = links[score >= float(min_score)].copy()
    links["gene1"] = links["protein1"].map(id_to_gene)
    links["gene2"] = links["protein2"].map(id_to_gene)
    links = links.dropna(subset=["gene1", "gene2"])
    links = links[links["gene1"] != links["gene2"]].copy()

    pairs = []
    for a, b in zip(links["gene1"], links["gene2"]):
        a, b = str(a), str(b)
        pairs.append((a, b) if a <= b else (b, a))

    edge_df = pd.DataFrame(
        pairs, columns=["gene_a", "gene_b"]
    ).drop_duplicates()

    return edge_df, string_mappable_genes, score_col


def build_ppi(selected_tfs, string_edges):
    tfs = list(selected_tfs)
    ppi = pd.DataFrame(
        0.0, index=tfs, columns=tfs, dtype=float
    )

    selected = set(tfs)
    sub = string_edges[
        string_edges["gene_a"].isin(selected)
        & string_edges["gene_b"].isin(selected)
    ].copy()

    for r in sub.itertuples(index=False):
        ppi.loc[r.gene_a, r.gene_b] = 1.0
        ppi.loc[r.gene_b, r.gene_a] = 1.0

    # Required identity/self prior. This is a structural prior convention,
    # not evidence that a TF physically interacts with itself.
    np.fill_diagonal(ppi.values, 1.0)

    return ppi, sub


def build_candidate_universe(genes, tfs):
    rows = []
    for tf in tfs:
        for target in genes:
            if tf == target:
                continue
            lo, hi = sorted((tf, target))
            rows.append(
                {
                    "source_tf": tf,
                    "target_gene": target,
                    "gene_low": lo,
                    "gene_high": hi,
                    "skeleton_key": f"{lo}--{hi}",
                }
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical-registry", required=True)
    ap.add_argument("--step126b1-root", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--meme", type=Path, default=DEFAULT_MEME)
    ap.add_argument("--tss", type=Path, default=DEFAULT_TSS)
    ap.add_argument(
        "--string-links", type=Path, default=DEFAULT_STRING_LINKS
    )
    ap.add_argument(
        "--string-info", type=Path, default=DEFAULT_STRING_INFO
    )
    ap.add_argument(
        "--string-min-score", type=float, default=STRING_MIN_SCORE
    )
    args = ap.parse_args()

    registry_path = Path(args.canonical_registry).resolve()
    prev = Path(args.step126b1_root).resolve()
    out = Path(args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)

    prev_manifest = prev / "run_manifest.json"
    if not prev_manifest.exists():
        raise FileNotFoundError(prev_manifest)
    prev_obj = json.loads(prev_manifest.read_text(encoding="utf-8"))
    if prev_obj.get("status") != "METHOD_SPECIFIC_PREFLIGHT_PASS":
        raise RuntimeError(
            "Step126B1 must PASS before Step126C. "
            f"Observed={prev_obj.get('status')}"
        )

    for p in [registry_path, args.meme, args.tss, args.string_links, args.string_info]:
        if not Path(p).exists():
            raise FileNotFoundError(p)

    reg = pd.read_csv(registry_path)
    required = {
        "dataset", "gene_universe_path",
        "expression_path", "labels_path"
    }
    missing = required - set(reg.columns)
    if missing:
        raise RuntimeError(
            f"canonical registry missing columns: {sorted(missing)}"
        )

    motif_ids = set(parse_meme_ids(args.meme))
    tss = pd.read_csv(args.tss, sep="\t", low_memory=False)
    tss_gene_col = resolve_tss_gene_column(tss)
    tss_genes = {
        norm_gene(x)
        for x in tss[tss_gene_col].dropna().tolist()
        if norm_gene(x)
    }

    string_edges, string_mappable_genes, string_score_col = load_string_edges(
        args.string_info,
        args.string_links,
        args.string_min_score,
    )

    qc_rows = []
    datasets = []

    for row in reg.itertuples(index=False):
        ds = str(row.dataset)
        print(f"[GIRAFFE STATIC PRIOR] {ds}", flush=True)
        genes = read_gene_universe(Path(row.gene_universe_path))
        gset = set(genes)

        # Cross-cancer policy: source TF eligibility does not depend on
        # observed subtype expression, Benchmark evidence, or cancer-specific
        # pathway databases.
        selected_tfs = sorted(gset & motif_ids)
        if not selected_tfs:
            raise RuntimeError(f"{ds}: zero CIS-BP motif TFs in gene universe.")

        dsdir = out / ds
        dsdir.mkdir(parents=True, exist_ok=True)

        (dsdir / "selected_source_tfs.txt").write_text(
            "\n".join(selected_tfs) + "\n",
            encoding="utf-8",
        )

        ppi, selected_ppi_edges = build_ppi(
            selected_tfs, string_edges
        )
        ppi_path = dsdir / f"giraffe_{ds.lower()}_ppi_prior.csv"
        ppi.to_csv(ppi_path)

        candidate = build_candidate_universe(
            genes, selected_tfs
        )
        candidate_path = (
            dsdir / f"giraffe_{ds.lower()}_candidate_universe.csv"
        )
        candidate.to_csv(candidate_path, index=False)

        tss_rows = pd.DataFrame(
            {
                "gene": genes,
                "has_hg38_tss": [g in tss_genes for g in genes],
                "is_selected_source_tf": [
                    g in set(selected_tfs) for g in genes
                ],
                "string_mappable": [
                    g in string_mappable_genes for g in genes
                ],
            }
        )
        tss_cov_path = dsdir / f"giraffe_{ds.lower()}_tss_coverage.csv"
        tss_rows.to_csv(tss_cov_path, index=False)

        unique_skeletons = int(candidate["skeleton_key"].nunique())
        capacity_pass = unique_skeletons >= NATIVE_TARGET_N

        ppi_arr = ppi.to_numpy(float)
        ppi_symmetric = bool(
            np.allclose(ppi_arr, ppi_arr.T, atol=1e-12, rtol=0)
        )
        ppi_diag_one = bool(
            np.allclose(np.diag(ppi_arr), 1.0, atol=1e-12, rtol=0)
        )

        offdiag_edges = int(len(selected_ppi_edges))
        tss_count = int(tss_rows["has_hg38_tss"].sum())
        string_map_count = int(tss_rows["string_mappable"].sum())

        warnings = []
        if tss_count < len(genes):
            warnings.append("INCOMPLETE_TSS_COVERAGE")
        if offdiag_edges == 0:
            warnings.append("NO_STRING_TF_TF_OFFDIAGONAL_EDGES")
        if not ppi_symmetric:
            warnings.append("PPI_NOT_SYMMETRIC")
        if not ppi_diag_one:
            warnings.append("PPI_DIAGONAL_NOT_ONE")
        if not capacity_pass:
            warnings.append("CANDIDATE_CAPACITY_LT_300")

        static_pass = bool(
            capacity_pass and ppi_symmetric and ppi_diag_one
        )

        static_manifest = {
            "protocol_id": POLICY_ID,
            "dataset": ds,
            "created_utc": utc_now(),
            "gene_count": len(genes),
            "selected_source_tf_count": len(selected_tfs),
            "selected_source_tfs": selected_tfs,
            "source_tf_rule":
                "canonical_gene_universe INTERSECT CIS-BP/FigR motif IDs",
            "target_rule": "all canonical dataset genes",
            "ppi_rule": {
                "resource": "STRING v12 physical links",
                "score_column": string_score_col,
                "minimum_score": float(args.string_min_score),
                "matrix_rule":
                    "binary symmetric selected-TF x selected-TF; diagonal forced to 1",
                "diagonal_interpretation":
                    "identity/self prior convention, not physical self-interaction evidence",
            },
            "motif_rule_frozen_for_next_step": {
                "genome": "hg38",
                "promoter_window": "[-750,+250] strand-aware TSS",
                "scanner": "FIMO",
                "p_threshold": FIMO_P_THRESHOLD,
                "multiple_transcripts":
                    "support if any transcript promoter has a significant hit",
                "candidate_filtering_by_motif": False,
            },
            "candidate_universe_rule":
                "all selected TF -> canonical target pairs; source != target",
            "candidate_directed_pairs": int(len(candidate)),
            "candidate_unique_skeletons": unique_skeletons,
            "native_candidate_target_n": NATIVE_TARGET_N,
            "capacity_pass": capacity_pass,
            "tss_coverage_count": tss_count,
            "tss_coverage_fraction": tss_count / len(genes),
            "string_mappable_gene_count": string_map_count,
            "string_mappable_gene_fraction": string_map_count / len(genes),
            "selected_tf_string_ppi_offdiag_edge_count": offdiag_edges,
            "ppi_symmetric": ppi_symmetric,
            "ppi_diagonal_all_one": ppi_diag_one,
            "static_prior_pass": static_pass,
            "warnings": warnings,
            "firewall": {
                "biogrid_read": False,
                "reactome_read": False,
                "reference_evidence_map_read": False,
                "benchmark_labels_read": False,
                "subtype_expression_used_for_prior_selection": False,
                "brca_giraffe_prior_rows_reused": False,
            },
            "inputs": {
                "gene_universe": {
                    "path": str(Path(row.gene_universe_path).resolve()),
                    "sha256": sha256(Path(row.gene_universe_path)),
                },
                "meme": {
                    "path": str(Path(args.meme).resolve()),
                    "sha256": sha256(args.meme),
                },
                "tss": {
                    "path": str(Path(args.tss).resolve()),
                    "sha256": sha256(args.tss),
                },
                "string_links": {
                    "path": str(Path(args.string_links).resolve()),
                    "sha256": sha256(args.string_links),
                },
                "string_info": {
                    "path": str(Path(args.string_info).resolve()),
                    "sha256": sha256(args.string_info),
                },
            },
            "outputs": {
                "selected_source_tfs": str(
                    dsdir / "selected_source_tfs.txt"
                ),
                "ppi_prior": str(ppi_path),
                "candidate_universe": str(candidate_path),
                "tss_coverage": str(tss_cov_path),
            },
            "formal_motif_prior_built": False,
            "network_construction_performed": False,
        }
        manifest_path = dsdir / "static_prior_manifest.json"
        write_json(static_manifest, manifest_path)

        qc_rows.append(
            {
                "dataset": ds,
                "gene_count": len(genes),
                "selected_source_tf_count": len(selected_tfs),
                "selected_tf_string_ppi_offdiag_edge_count":
                    offdiag_edges,
                "tss_coverage_count": tss_count,
                "tss_coverage_fraction": tss_count / len(genes),
                "string_mappable_gene_count": string_map_count,
                "string_mappable_gene_fraction":
                    string_map_count / len(genes),
                "candidate_directed_pairs": int(len(candidate)),
                "candidate_unique_skeletons": unique_skeletons,
                "candidate_capacity_pass": capacity_pass,
                "ppi_symmetric": ppi_symmetric,
                "ppi_diagonal_all_one": ppi_diag_one,
                "static_prior_pass": static_pass,
                "warnings": ";".join(warnings),
            }
        )
        datasets.append(ds)

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(out / "giraffe_prior_static_qc.csv", index=False)

    policy = {
        "protocol_id": POLICY_ID,
        "created_utc": utc_now(),
        "applies_to": datasets,
        "method": "giraffe",
        "method_family":
            "biologically_informed_matrix_factorization",
        "information_condition":
            "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
        "independent_evidence_eligibility":
            "CONDITIONAL_EXTERNAL_PRIOR",
        "graph_context_family_vote_eligibility":
            "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
        "adaptation_status":
            "PUBLIC_CISBP_HG38_PLUS_STRING_PHYSICAL_CROSS_CANCER_PRIOR",
        "source_tf_rule":
            "canonical_gene_universe INTERSECT FigR/CIS-BP motif IDs",
        "target_rule": "all canonical dataset genes",
        "motif_prior": {
            "genome": "hg38",
            "promoter_window": "[-750,+250] strand-aware TSS",
            "scanner": "FIMO",
            "p_threshold": FIMO_P_THRESHOLD,
            "multiple_transcripts":
                "support if any transcript promoter has a significant hit",
            "candidate_filter": False,
        },
        "ppi_prior": {
            "resource": "STRING v12 physical",
            "minimum_score": float(args.string_min_score),
            "binary": True,
            "symmetric": True,
            "diagonal": 1.0,
        },
        "candidate_universe":
            "all selected TF->target pairs, source != target",
        "native_candidate_target_n": NATIVE_TARGET_N,
        "firewall": {
            "reference_map_used": False,
            "biogrid_used": False,
            "reactome_used": False,
            "brca_specific_prior_rows_reused": False,
            "downstream_results_used_to_tune_policy": False,
        },
    }
    write_json(
        policy,
        out / "giraffe_cross_cancer_prior_policy_v1_0.json",
    )

    all_static = bool(qc["static_prior_pass"].all())
    status = (
        "GIRAFFE_CROSS_CANCER_PRIOR_POLICY_FROZEN_READY_FOR_MOTIF_BUILD"
        if all_static
        else "GIRAFFE_STATIC_PRIOR_REQUIRES_REVIEW"
    )

    lines = [
        "# Step126C GIRAFFE Cross-cancer Prior Policy Freeze",
        "",
        f"- Status: **{status}**",
        f"- policy id: `{POLICY_ID}`",
        f"- all static priors pass: **{all_static}**",
        "",
        "## Frozen policy",
        "",
        "- Source TF = canonical genes ∩ FigR/CIS-BP motif IDs.",
        "- Target = every canonical gene.",
        "- STRING v12 physical PPI threshold = combined_score >= 400.",
        "- PPI is binary and symmetric; diagonal is forced to 1 as an identity/self-prior convention.",
        "- Promoter/FIMO policy for the next step is frozen now: hg38, [-750,+250], FIMO p<=1e-4.",
        "- Candidate universe is all TF→target pairs (self loops excluded); motif hits do not filter candidates.",
        "- No BioGRID/Reactome/Reference Map/Benchmark result participates in prior construction.",
        "",
        "## Static QC",
        "",
        qc.to_markdown(index=False),
        "",
        "## Important interpretation",
        "",
        "This is an adapted public cross-cancer GIRAFFE prior, not the authors' exact "
        "cancer-specific prior. Because GIRAFFE is conditioned on external CIS-BP/"
        "STRING priors, it remains CONDITIONAL_EXTERNAL_PRIOR and must not contribute "
        "an independent Graph-Context family vote.",
        "",
        "## Next step",
        "",
        "If status is READY_FOR_MOTIF_BUILD, build the dataset-specific promoter/FIMO "
        "motif matrices under exactly this frozen policy, then run GIRAFFE/GRNFormer/"
        "RegDiffusion runtime smoke before starting LGG full network construction.",
    ]
    (out / "summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    manifest = {
        "step":
            "126C_GIRAFFE_CROSS_CANCER_PRIOR_POLICY_FREEZE_V1_0",
        "created_utc": utc_now(),
        "status": status,
        "policy_id": POLICY_ID,
        "datasets": datasets,
        "all_static_prior_pass": all_static,
        "formal_motif_prior_built": False,
        "network_construction_performed": False,
        "native_audit_performed": False,
        "benchmark_performed": False,
        "fei_performed": False,
        "brca_specific_giraffe_prior_reused": False,
        "reference_evidence_map_used": False,
    }
    write_json(manifest, out / "run_manifest.json")

    print(f"[DONE] {status}", flush=True)
    print(f"[OUTPUT] {out}", flush=True)


if __name__ == "__main__":
    main()
