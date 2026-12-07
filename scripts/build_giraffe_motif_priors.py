#!/usr/bin/env python3
# -*- coding: utf-8 -*-



import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root, resolve_release_path

import numpy as np
import pandas as pd


POLICY_ID = "GIRAFFE_CROSS_CANCER_PUBLIC_PRIOR_POLICY_V1_0"
EXPECTED_HELPER_SHA256 = (
    "e67ae27397aee31e292f0d94e05d0fb06978bff7aa161d3f57bbb03263439f44"
)
EXPECTED_FIMO_P = 1e-4

DEFAULT_ROOT = project_root()
DEFAULT_HELPER = (
    DEFAULT_ROOT / "scripts" / "frozen/giraffe_prior_firewall_gate.py"
)
DEFAULT_MEME = resolve_release_path('/data/WJR/gesubnet_agent/external/giraffe_external_assets/figr_cisbp_hg38/human_pfms_v4_meme.txt')
DEFAULT_TSS = resolve_release_path('/data/WJR/gesubnet_agent/external/giraffe_external_assets/figr_cisbp_hg38/hg38TSSRanges.txt')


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


def load_module(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import helper module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_gene_universe(path):
    genes = [
        norm_gene(x)
        for x in Path(path).read_text(encoding="utf-8").splitlines()
        if norm_gene(x)
    ]
    if len(genes) != len(set(genes)):
        raise RuntimeError(f"Duplicate canonical genes: {path}")
    return genes


def read_selected_tfs(path):
    vals = [
        norm_gene(x)
        for x in Path(path).read_text(encoding="utf-8").splitlines()
        if norm_gene(x)
    ]
    if not vals:
        raise RuntimeError(f"No selected TFs: {path}")
    if len(vals) != len(set(vals)):
        raise RuntimeError(f"Duplicate selected TFs: {path}")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical-registry", required=True)
    ap.add_argument("--step126c-root", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--helper-script", type=Path, default=DEFAULT_HELPER)
    ap.add_argument("--meme", type=Path, default=DEFAULT_MEME)
    ap.add_argument("--tss", type=Path, default=DEFAULT_TSS)
    ap.add_argument("--fimo", default="fimo")
    args = ap.parse_args()

    registry_path = Path(args.canonical_registry).resolve()
    step126c = Path(args.step126c_root).resolve()
    out = Path(args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---------- Verify upstream freeze ----------
    c_manifest_path = step126c / "run_manifest.json"
    policy_path = step126c / "giraffe_cross_cancer_prior_policy_v1_0.json"

    if not c_manifest_path.exists():
        raise FileNotFoundError(c_manifest_path)
    if not policy_path.exists():
        raise FileNotFoundError(policy_path)

    c_manifest = json.loads(c_manifest_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))

    expected_status = (
        "GIRAFFE_CROSS_CANCER_PRIOR_POLICY_FROZEN_READY_FOR_MOTIF_BUILD"
    )
    if c_manifest.get("status") != expected_status:
        raise RuntimeError(
            "Step126C did not pass. "
            f"Expected={expected_status}; observed={c_manifest.get('status')}"
        )
    if policy.get("protocol_id") != POLICY_ID:
        raise RuntimeError(
            f"Unexpected policy id: {policy.get('protocol_id')}"
        )

    motif_policy = policy.get("motif_prior", {})
    if motif_policy.get("genome") != "hg38":
        raise RuntimeError("Frozen genome is not hg38.")
    if motif_policy.get("promoter_window") != "[-750,+250] strand-aware TSS":
        raise RuntimeError("Frozen promoter-window semantics changed.")
    if str(motif_policy.get("scanner")).upper() != "FIMO":
        raise RuntimeError("Frozen scanner is not FIMO.")
    if abs(float(motif_policy.get("p_threshold")) - EXPECTED_FIMO_P) > 1e-15:
        raise RuntimeError("Frozen FIMO p-threshold changed.")
    if bool(motif_policy.get("candidate_filter")):
        raise RuntimeError("Frozen policy incorrectly uses motif as candidate filter.")

    # ---------- Verify historical helper provenance ----------
    helper_path = Path(args.helper_script).resolve()
    if not helper_path.exists():
        raise FileNotFoundError(helper_path)
    observed_helper_sha = sha256(helper_path)
    if observed_helper_sha != EXPECTED_HELPER_SHA256:
        raise RuntimeError(
            "Historical GIRAFFE promoter/FIMO helper changed. "
            f"observed={observed_helper_sha}, expected={EXPECTED_HELPER_SHA256}. "
            "Do not continue silently."
        )

    helper = load_module(helper_path, "step126d_giraffe_historical_helper")

    required_helpers = ["build_promoters", "run_fimo", "parse_fimo"]
    missing_helpers = [x for x in required_helpers if not hasattr(helper, x)]
    if missing_helpers:
        raise RuntimeError(
            f"Historical helper lacks required functions: {missing_helpers}"
        )

    helper_p = getattr(helper, "PTHRESH", None)
    if helper_p is not None:
        if abs(float(helper_p) - EXPECTED_FIMO_P) > 1e-15:
            raise RuntimeError(
                f"Historical helper PTHRESH={helper_p} "
                f"!= frozen {EXPECTED_FIMO_P}"
            )

    fimo_exe = shutil.which(args.fimo)
    if fimo_exe is None:
        raise RuntimeError(
            "FIMO not found in PATH. Install/activate the same MEME/FIMO "
            "environment used for BRCA before continuing."
        )

    for p in [registry_path, args.meme, args.tss]:
        if not Path(p).exists():
            raise FileNotFoundError(p)

    reg = pd.read_csv(registry_path)
    required_cols = {
        "dataset", "gene_universe_path",
        "expression_path", "labels_path"
    }
    missing_cols = required_cols - set(reg.columns)
    if missing_cols:
        raise RuntimeError(
            f"canonical registry missing columns: {sorted(missing_cols)}"
        )

    tss = pd.read_csv(args.tss, sep="\t", low_memory=False)

    qc_rows = []
    dataset_manifests = []

    for row in reg.itertuples(index=False):
        ds = str(row.dataset)
        print("=" * 90, flush=True)
        print(f"[MOTIF BUILD] {ds}", flush=True)

        static_dir = step126c / ds
        static_manifest_path = static_dir / "static_prior_manifest.json"
        if not static_manifest_path.exists():
            raise FileNotFoundError(static_manifest_path)
        static_manifest = json.loads(
            static_manifest_path.read_text(encoding="utf-8")
        )
        if static_manifest.get("protocol_id") != POLICY_ID:
            raise RuntimeError(f"{ds}: static policy id mismatch.")
        if not bool(static_manifest.get("static_prior_pass")):
            raise RuntimeError(f"{ds}: Step126C static prior did not pass.")

        genes = load_gene_universe(Path(row.gene_universe_path))
        gene_set = set(genes)

        selected_path = static_dir / "selected_source_tfs.txt"
        selected = read_selected_tfs(selected_path)
        if not set(selected).issubset(gene_set):
            bad = sorted(set(selected) - gene_set)
            raise RuntimeError(f"{ds}: TFs outside gene universe: {bad}")

        ppi_path = static_dir / f"giraffe_{ds.lower()}_ppi_prior.csv"
        cand_path = (
            static_dir / f"giraffe_{ds.lower()}_candidate_universe.csv"
        )
        tss_cov_path = (
            static_dir / f"giraffe_{ds.lower()}_tss_coverage.csv"
        )
        for p in [ppi_path, cand_path, tss_cov_path]:
            if not p.exists():
                raise FileNotFoundError(p)

        tss_cov = pd.read_csv(tss_cov_path)
        if set(tss_cov["gene"].map(norm_gene)) != gene_set:
            raise RuntimeError(f"{ds}: TSS coverage gene set mismatch.")
        expected_tss_genes = set(
            tss_cov.loc[
                tss_cov["has_hg38_tss"].astype(bool), "gene"
            ].map(norm_gene)
        )
        missing_tss_genes = sorted(gene_set - expected_tss_genes)

        ds_out = out / ds
        ds_out.mkdir(parents=True, exist_ok=True)

        fasta = ds_out / f"giraffe_{ds.lower()}_hg38_promoters.fa"
        promoter_meta = (
            ds_out / f"giraffe_{ds.lower()}_hg38_promoters.csv"
        )

        print(
            f"[PROMOTER] expected TSS-covered genes="
            f"{len(expected_tss_genes)}/{len(genes)}",
            flush=True,
        )
        # Exact historical BRCA helper is intentionally reused so sequence
        # retrieval and strand handling are methodologically consistent.
        meta = helper.build_promoters(
            tss,
            genes,
            fasta,
            promoter_meta,
        )

        if not isinstance(meta, pd.DataFrame):
            raise RuntimeError(
                f"{ds}: build_promoters did not return a DataFrame."
            )
        if "gene_name" not in meta.columns:
            raise RuntimeError(
                f"{ds}: promoter metadata missing gene_name; "
                f"columns={list(meta.columns)}"
            )

        fetched_genes = {
            norm_gene(x)
            for x in meta["gene_name"].dropna().tolist()
        }

        unexpected_fetched = fetched_genes - expected_tss_genes
        missing_fetch = expected_tss_genes - fetched_genes

        if unexpected_fetched:
            raise RuntimeError(
                f"{ds}: fetched promoter genes outside frozen TSS-covered "
                f"set: {sorted(unexpected_fetched)[:20]}"
            )
        if missing_fetch:
            raise RuntimeError(
                f"{ds}: UCSC/promoter retrieval incomplete for "
                f"{len(missing_fetch)} genes with known TSS. "
                f"Examples={sorted(missing_fetch)[:20]}. "
                "Treat as technical failure, not biological absence."
            )

        fimo_out = ds_out / "fimo_hits.tsv"
        print(
            f"[FIMO] TFs={len(selected)} promoter_genes={len(fetched_genes)}",
            flush=True,
        )
        helper.run_fimo(
            fimo_exe,
            Path(args.meme),
            fasta,
            selected,
            fimo_out,
        )
        hits = helper.parse_fimo(fimo_out)
        if not isinstance(hits, pd.DataFrame):
            raise RuntimeError(f"{ds}: parse_fimo did not return DataFrame.")

        needed_hit_cols = {"target_gene", "source_tf"}
        if not needed_hit_cols.issubset(hits.columns):
            raise RuntimeError(
                f"{ds}: parsed FIMO hits missing {needed_hit_cols}; "
                f"columns={list(hits.columns)}"
            )

        motif = pd.DataFrame(
            0.0,
            index=genes,
            columns=selected,
            dtype=float,
        )

        if len(hits):
            hit_pairs = (
                hits[["target_gene", "source_tf"]]
                .dropna()
                .drop_duplicates()
                .copy()
            )
            hit_pairs["target_gene"] = hit_pairs["target_gene"].map(norm_gene)
            hit_pairs["source_tf"] = hit_pairs["source_tf"].map(norm_gene)

            outside_targets = sorted(
                set(hit_pairs["target_gene"]) - gene_set
            )
            outside_tfs = sorted(
                set(hit_pairs["source_tf"]) - set(selected)
            )
            if outside_targets:
                raise RuntimeError(
                    f"{ds}: FIMO target outside canonical genes: "
                    f"{outside_targets[:20]}"
                )
            if outside_tfs:
                raise RuntimeError(
                    f"{ds}: FIMO TF outside frozen selected TFs: "
                    f"{outside_tfs[:20]}"
                )

            for r in hit_pairs.itertuples(index=False):
                motif.loc[r.target_gene, r.source_tf] = 1.0

        # Explicitly preserve missing-TSS rows as zero prior and record them.
        if missing_tss_genes:
            if np.count_nonzero(
                motif.loc[missing_tss_genes].to_numpy(float)
            ) != 0:
                raise RuntimeError(
                    f"{ds}: missing-TSS genes unexpectedly received motif support."
                )

        motif_path = (
            ds_out / f"giraffe_{ds.lower()}_motif_prior.csv"
        )
        motif.to_csv(motif_path)

        # Validate PPI from Step126C against current selected TF order.
        ppi = pd.read_csv(ppi_path, index_col=0)
        ppi.index = ppi.index.map(norm_gene)
        ppi.columns = [norm_gene(x) for x in ppi.columns]
        ppi = ppi.loc[selected, selected]
        ppi_arr = ppi.to_numpy(float)
        ppi_ok = bool(
            np.isfinite(ppi_arr).all()
            and np.allclose(ppi_arr, ppi_arr.T, atol=1e-12, rtol=0)
            and np.allclose(np.diag(ppi_arr), 1.0, atol=1e-12, rtol=0)
        )

        candidate = pd.read_csv(cand_path)
        capacity_pass = (
            int(candidate["skeleton_key"].nunique())
            >= int(policy["native_candidate_target_n"])
        )

        motif_arr = motif.to_numpy(float)
        motif_binary = bool(
            np.isin(motif_arr, [0.0, 1.0]).all()
        )
        direct_edges = int(np.count_nonzero(motif_arr))
        target_genes_with_support = int(
            (motif.sum(axis=1) > 0).sum()
        )
        source_tfs_with_support = int(
            (motif.sum(axis=0) > 0).sum()
        )

        ready = bool(
            ppi_ok
            and capacity_pass
            and motif_binary
            and direct_edges > 0
            and len(fetched_genes) == len(expected_tss_genes)
        )

        warnings = []
        if missing_tss_genes:
            warnings.append("INCOMPLETE_TSS_COVERAGE_RETAINED_AS_ZERO_PRIOR")
        if source_tfs_with_support < len(selected):
            warnings.append("SELECTED_TF_WITHOUT_SIGNIFICANT_FIMO_HIT")
        if target_genes_with_support < len(expected_tss_genes):
            warnings.append("TSS_COVERED_TARGET_WITHOUT_SIGNIFICANT_FIMO_HIT")

        ds_manifest = {
            "step": "126D_GIRAFFE_MOTIF_PRIOR_BUILD_V1_0",
            "protocol_id": POLICY_ID,
            "dataset": ds,
            "created_utc": utc_now(),
            "status": (
                "READY_FOR_GIRAFFE_RUNTIME_SMOKE"
                if ready
                else "MOTIF_PRIOR_REQUIRES_REVIEW"
            ),
            "frozen_policy": {
                "genome": "hg38",
                "promoter_window": "[-750,+250] strand-aware TSS",
                "scanner": "FIMO",
                "p_threshold": EXPECTED_FIMO_P,
                "multiple_transcripts":
                    "support if any transcript promoter has a significant hit",
                "candidate_filter": False,
            },
            "gene_count": len(genes),
            "selected_source_tf_count": len(selected),
            "expected_tss_covered_gene_count": len(expected_tss_genes),
            "missing_tss_gene_count": len(missing_tss_genes),
            "missing_tss_genes": missing_tss_genes,
            "promoter_fetched_gene_count": len(fetched_genes),
            "fimo_hit_rows": int(len(hits)),
            "direct_motif_edges": direct_edges,
            "motif_density": float(
                np.mean(motif_arr != 0)
            ),
            "target_genes_with_motif_support":
                target_genes_with_support,
            "source_tfs_with_motif_support":
                source_tfs_with_support,
            "motif_binary": motif_binary,
            "ppi_qc_pass": ppi_ok,
            "candidate_capacity_pass": bool(capacity_pass),
            "warnings": warnings,
            "missing_tss_interpretation":
                "no usable motif-prior information; not evidence of absent regulation",
            "inputs": {
                "gene_universe": {
                    "path": str(Path(row.gene_universe_path).resolve()),
                    "sha256": sha256(Path(row.gene_universe_path)),
                },
                "selected_source_tfs": {
                    "path": str(selected_path.resolve()),
                    "sha256": sha256(selected_path),
                },
                "ppi_prior": {
                    "path": str(ppi_path.resolve()),
                    "sha256": sha256(ppi_path),
                },
                "candidate_universe": {
                    "path": str(cand_path.resolve()),
                    "sha256": sha256(cand_path),
                },
                "meme": {
                    "path": str(Path(args.meme).resolve()),
                    "sha256": sha256(args.meme),
                },
                "tss": {
                    "path": str(Path(args.tss).resolve()),
                    "sha256": sha256(args.tss),
                },
                "historical_helper": {
                    "path": str(helper_path),
                    "sha256": observed_helper_sha,
                },
                "step126c_policy": {
                    "path": str(policy_path),
                    "sha256": sha256(policy_path),
                },
            },
            "outputs": {
                "promoter_fasta": {
                    "path": str(fasta),
                    "sha256": sha256(fasta),
                },
                "promoter_metadata": {
                    "path": str(promoter_meta),
                    "sha256": sha256(promoter_meta),
                },
                "fimo_hits": {
                    "path": str(fimo_out),
                    "sha256": sha256(fimo_out),
                },
                "motif_prior": {
                    "path": str(motif_path),
                    "sha256": sha256(motif_path),
                },
            },
            "network_construction_performed": False,
            "native_audit_performed": False,
            "reference_evidence_map_used": False,
        }
        ds_manifest_path = ds_out / "motif_prior_manifest.json"
        write_json(ds_manifest, ds_manifest_path)
        dataset_manifests.append(ds_manifest_path)

        qc_rows.append(
            {
                "dataset": ds,
                "gene_count": len(genes),
                "selected_source_tf_count": len(selected),
                "expected_tss_covered_gene_count":
                    len(expected_tss_genes),
                "missing_tss_gene_count": len(missing_tss_genes),
                "promoter_fetched_gene_count": len(fetched_genes),
                "fimo_hit_rows": int(len(hits)),
                "direct_motif_edges": direct_edges,
                "motif_density": float(np.mean(motif_arr != 0)),
                "target_genes_with_motif_support":
                    target_genes_with_support,
                "source_tfs_with_motif_support":
                    source_tfs_with_support,
                "motif_binary": motif_binary,
                "ppi_qc_pass": ppi_ok,
                "candidate_capacity_pass": bool(capacity_pass),
                "ready_for_runtime_smoke": ready,
                "warnings": ";".join(warnings),
            }
        )

        print(
            f"[{ds}] direct motif edges={direct_edges}; "
            f"ready={ready}",
            flush=True,
        )

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(out / "giraffe_motif_prior_qc.csv", index=False)

    all_ready = bool(qc["ready_for_runtime_smoke"].all())
    status = (
        "GIRAFFE_MOTIF_PRIORS_BUILT_READY_FOR_RUNTIME_SMOKE"
        if all_ready
        else "GIRAFFE_MOTIF_PRIOR_BUILD_REQUIRES_REVIEW"
    )

    lines = [
        "# Step126D GIRAFFE Motif Prior Build",
        "",
        f"- Status: **{status}**",
        f"- Frozen policy: `{POLICY_ID}`",
        f"- Historical promoter/FIMO helper SHA verified: **True**",
        f"- All datasets ready for runtime smoke: **{all_ready}**",
        "",
        "## QC",
        "",
        qc.to_markdown(index=False),
        "",
        "## Missing-TSS interpretation",
        "",
        "Canonical genes without a usable hg38 TSS entry were retained in the "
        "target universe. Their motif-prior rows remain zero, but that zero means "
        "no usable motif-prior information under the frozen construction policy; "
        "it must not be interpreted as evidence that the gene is biologically "
        "unregulated.",
        "",
        "## Scientific boundary",
        "",
        "This step builds static GIRAFFE motif priors only. It does not fit "
        "GIRAFFE, GRNFormer, RegDiffusion, or any other network method and does "
        "not use Benchmark/Reference Evidence Map information.",
        "",
        "## Next step",
        "",
        "Run Step126E runtime smoke on LGG first for GRNFormer, RegDiffusion and "
        "GIRAFFE using the new canonical inputs and the frozen GIRAFFE priors. "
        "Only after those three runtime paths pass should the first full LGG "
        "10-method network-construction/native-audit run start.",
    ]
    (out / "summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    manifest = {
        "step": "126D_GIRAFFE_MOTIF_PRIOR_BUILD_V1_0",
        "created_utc": utc_now(),
        "status": status,
        "policy_id": POLICY_ID,
        "datasets": qc["dataset"].tolist(),
        "all_ready_for_runtime_smoke": all_ready,
        "historical_helper_sha256": observed_helper_sha,
        "historical_helper_exact_hash_match": True,
        "fimo_executable": fimo_exe,
        "formal_motif_prior_built": True,
        "network_construction_performed": False,
        "native_audit_performed": False,
        "benchmark_performed": False,
        "fei_performed": False,
        "reference_evidence_map_used": False,
        "brca_specific_prior_rows_reused": False,
    }
    write_json(manifest, out / "run_manifest.json")

    print("=" * 90, flush=True)
    print(f"[DONE] {status}", flush=True)
    print(f"[OUTPUT] {out}", flush=True)


if __name__ == "__main__":
    main()
