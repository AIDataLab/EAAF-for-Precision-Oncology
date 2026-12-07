#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
SGT = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / "SGT_DREAM4_FULL_seed20260811"
)
OUT = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth"
    / "_expanded10_qc/02_new4_scientific_eligibility_v1_1"
)

EXPECTED_HASHES = {
    "expression_matrix.csv":
        "d225e61cd91367d9e8f729ad63a3d75bc190929c0e55edcce5ad922565e3fd9a",
    "labels.npy":
        "38fb0f4d0564d132144290394955206414857cbbd4d55d8e5d830e4880543803",
    "gene_names.npy":
        "b853e37d6f6dec75129a9284006d6615bfee2665b91fec6eb83ca0cb3152c0d9",
}

POLICY_SHA = "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_expression_matrix(path: Path, gene_names: list[str], n_labels: int) -> pd.DataFrame:
    # Historical asset hash is frozen.  Handle either headered or headerless CSV
    # without changing the original file.
    candidates = []
    for header in [0, None]:
        try:
            x = pd.read_csv(path, header=header)
            candidates.append(x)
        except Exception:
            pass

    for raw in candidates:
        x = raw.copy()

        # Drop an accidental saved pandas index column when obvious.
        if len(x.columns) > 0:
            c0 = str(x.columns[0]).lower()
            if c0.startswith("unnamed") or c0 in {"index", "sample_id"}:
                maybe = x.iloc[:, 1:].copy()
                if maybe.shape[0] == n_labels or maybe.shape[1] == n_labels:
                    x = maybe

        arr = x.to_numpy()
        if arr.shape == (n_labels, len(gene_names)):
            out = pd.DataFrame(arr, columns=gene_names)
            return out.apply(pd.to_numeric, errors="raise")
        if arr.shape == (len(gene_names), n_labels):
            out = pd.DataFrame(arr.T, columns=gene_names)
            return out.apply(pd.to_numeric, errors="raise")

    raise RuntimeError(
        f"Could not resolve expression orientation from {path}. "
        f"Expected samples={n_labels}, genes={len(gene_names)}."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--sgt-run", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    sgt = args.sgt_run.resolve() if args.sgt_run else (
        root / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
        / "SGT_DREAM4_FULL_seed20260811"
    )
    out = args.out_dir.resolve() if args.out_dir else (
        root / "runs/BRCA_results/validation/synthetic_ground_truth"
        / "_expanded10_qc/02_new4_scientific_eligibility_v1_1"
    )
    out.mkdir(parents=True, exist_ok=True)

    asset_dir = sgt / "00_data/assets/global"
    expr_p = asset_dir / "expression_matrix.csv"
    labels_p = asset_dir / "labels.npy"
    genes_p = asset_dir / "gene_names.npy"

    errors = []
    for p in [expr_p, labels_p, genes_p]:
        if not p.exists():
            errors.append(f"Missing frozen SGT asset: {p}")
    if errors:
        raise RuntimeError("\n".join(errors))

    observed_hashes = {
        expr_p.name: sha256(expr_p),
        labels_p.name: sha256(labels_p),
        genes_p.name: sha256(genes_p),
    }
    for name, expected in EXPECTED_HASHES.items():
        if observed_hashes[name] != expected:
            errors.append(
                f"{name} SHA mismatch: {observed_hashes[name]} != {expected}"
            )
    if errors:
        raise RuntimeError("\n".join(errors))

    labels = np.load(labels_p, allow_pickle=False)

    # The historical frozen `gene_names.npy` was saved as a NumPy object array.
    # NumPy therefore requires allow_pickle=True to deserialize it.  This is
    # acceptable here because:
    #   1) the file SHA256 was verified against the frozen historical asset
    #      immediately above;
    #   2) we validate that the payload is a flat 1-D sequence of scalar
    #      string-like gene identifiers before using it;
    #   3) the object-array load is restricted to this one frozen local asset.
    genes_raw = np.load(genes_p, allow_pickle=True)
    if genes_raw.ndim != 1:
        raise RuntimeError(
            f"gene_names.npy must be 1-D, got shape={genes_raw.shape}"
        )
    if any(
        isinstance(x, (list, tuple, dict, set, np.ndarray))
        for x in genes_raw.tolist()
    ):
        raise RuntimeError(
            "gene_names.npy contains non-scalar object payloads; refusing to use it."
        )
    genes = [str(x).strip() for x in genes_raw.tolist()]
    if any(not g for g in genes):
        raise RuntimeError("gene_names.npy contains empty gene names.")
    if len(set(genes)) != len(genes):
        raise RuntimeError("Duplicate synthetic gene names.")
    if len(genes) != 100:
        raise RuntimeError(f"Expected DREAM4 Size100 genes, got {len(genes)}.")
    if len(labels) != 500:
        raise RuntimeError(f"Expected 500 samples, got {len(labels)}.")

    expr = load_expression_matrix(expr_p, genes, len(labels))
    if expr.shape != (500, 100):
        raise RuntimeError(f"Prepared expression shape={expr.shape}, expected (500,100).")
    if not np.isfinite(expr.to_numpy(float)).all():
        raise RuntimeError("Synthetic expression contains non-finite values.")

    labels = np.asarray(labels).astype(int)
    counts = {int(s): int((labels == s).sum()) for s in sorted(np.unique(labels))}
    if counts != {0: 100, 1: 100, 2: 100, 3: 100, 4: 100}:
        raise RuntimeError(f"Unexpected synthetic condition counts: {counts}")

    prep = out / "prepared_inputs"
    prep.mkdir(parents=True, exist_ok=True)

    sample_ids = [f"SGT_{i:04d}" for i in range(len(expr))]
    expression_out = pd.concat(
        [pd.Series(sample_ids, name="sample_id"), expr.reset_index(drop=True)],
        axis=1,
    )
    labels_out = pd.DataFrame({"sample_id": sample_ids, "subtype": labels})

    expression_csv = prep / "expression_sample_by_gene.csv"
    labels_csv = prep / "labels.csv"
    regulators_txt = prep / "all_genes_regulators.txt"
    expression_out.to_csv(expression_csv, index=False)
    labels_out.to_csv(labels_csv, index=False)
    regulators_txt.write_text("\n".join(genes) + "\n", encoding="utf-8")

    # Source/runtime existence checks.
    dagma_adapter = root / "adapters/dagma.py"
    dagma_config = (
        root / "runs/BRCA_results_expanded_v1"
        / "01_dagma_registration_preflight_v1_0/dagma_formal_config_v1_0.json"
    )

    grn_adapter = root / "adapters/grnformer_native.py"
    grn_bridge = root / "bridge/grnformer_bridge_v1_1.py"
    grn_repo = Path("/data/WJR/gesubnet_agent/external/GRNformer")
    if not grn_repo.exists():
        grn_repo = Path("/data/WJR/gesubnet_agent/external/GRNFormer")
    grn_ckpt = grn_repo / "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt"

    reg_runner = root / "scripts/regdiffusion_native_audit.py"
    reg_repo = Path("/data/WJR/gesubnet_agent/external/RegDiffusion")

    giraffe_runner = root / "scripts/giraffe_native_audit.py"
    brca_giraffe_prior = (
        root / "runs/BRCA_results_expanded_v1"
        / "24b_giraffe_prior_firewall_gate_v1_3"
    )
    synthetic_prior_candidates = list(
        sgt.glob("**/*motif*prior*")
    ) + list(sgt.glob("**/*ppi*prior*"))

    grn_text = read_text(grn_adapter)
    reg_text = read_text(reg_runner)
    giraffe_text = read_text(giraffe_runner)

    rows = [
        {
            "method": "dagma",
            "decision": "ELIGIBLE_PRIMARY_SGT",
            "reason": (
                "Expression-only observational DAG learner; adapter accepts "
                "arbitrary expression DataFrames and has no biological prior."
            ),
            "truth_free": True,
            "needs_wrapper": True,
            "needs_smoke": True,
            "critical_assets_present": bool(dagma_adapter.exists() and dagma_config.exists()),
            "notes": "Reuse frozen DAGMA model/native thresholds; do not retune on truth.",
        },
        {
            "method": "grnformer",
            "decision": "ELIGIBLE_CONDITIONAL_SMOKE",
            "reason": (
                "Formal adapter explicitly states reuse for DREAM/synthetic-truth; "
                "pretrained model is external evidence, so synthetic namespace/checkpoint "
                "compatibility must be confirmed by a truth-blind smoke test."
            ),
            "truth_free": True,
            "needs_wrapper": False,
            "needs_smoke": True,
            "critical_assets_present": bool(
                grn_adapter.exists()
                and grn_bridge.exists()
                and grn_repo.exists()
                and grn_ckpt.exists()
            ),
            "notes": (
                "Use all 100 DREAM nodes as admissible regulators because the synthetic "
                "network has no human TF annotation. This is a preregistered synthetic "
                "domain convention, not a truth-derived TF list."
            ),
        },
        {
            "method": "regdiffusion",
            "decision": "ELIGIBLE_PRIMARY_SGT_WITH_WRAPPER",
            "reason": (
                "Method is target-expression-only, but current script 97 hard-codes "
                "BRCA shape (638,102); call its frozen helper functions through a "
                "synthetic wrapper instead of changing scientific parameters."
            ),
            "truth_free": True,
            "needs_wrapper": True,
            "needs_smoke": True,
            "critical_assets_present": bool(
                reg_runner.exists()
                and (reg_repo / "regdiffusion/trainer.py").exists()
            ),
            "notes": "Keep n_steps=1000 and frozen native thresholds.",
        },
        {
            "method": "giraffe",
            "decision": "NOT_APPLICABLE_DREAM4_NO_TRUTH_FREE_PRIOR",
            "reason": (
                "Current GIRAFFE condition requires CIS-BP motif and STRING physical "
                "PPI priors. DREAM4 synthetic genes have no corresponding independent "
                "motif/PPI prior. Constructing one from synthetic truth or synthetic "
                "external evidence would leak truth."
            ),
            "truth_free": True,
            "needs_wrapper": False,
            "needs_smoke": False,
            "critical_assets_present": bool(giraffe_runner.exists()),
            "notes": (
                "Do not use BRCA human priors and do not derive synthetic priors from "
                "truth. Keep GIRAFFE in BRCA FEI/benchmark, but mark SGT endpoint N/A."
            ),
        },
    ]

    gate = pd.DataFrame(rows)
    gate.to_csv(out / "01_new4_sgt_eligibility.csv", index=False)

    # Fail only on missing critical assets for methods that should proceed.
    proceed = gate[gate["decision"].str.startswith("ELIGIBLE")]
    bad = proceed[~proceed["critical_assets_present"].astype(bool)]
    status = "PASS" if bad.empty else "FAIL"

    protocol = {
        "status": status,
        "protocol_id": "EXPANDED10_SGT_NEW4_ELIGIBILITY_V1_1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "truth_files_read": False,
        "reference_map_read": False,
        "frozen_policy_v2_sha256": POLICY_SHA,
        "synthetic_asset_hashes": observed_hashes,
        "sample_counts": counts,
        "gene_count": len(genes),
        "prepared_inputs": {
            "expression_csv": str(expression_csv),
            "labels_csv": str(labels_csv),
            "all_genes_regulators_txt": str(regulators_txt),
            "expression_sha256": sha256(expression_csv),
            "labels_sha256": sha256(labels_csv),
            "regulators_sha256": sha256(regulators_txt),
        },
        "primary_sgt_roster": [
            "pearson", "spearman", "wgcna", "genie3", "grnboost2", "gesubnet",
            "dagma", "grnformer", "regdiffusion"
        ],
        "not_applicable_sgt": {
            "giraffe": "No independent truth-free DREAM4 motif/PPI prior."
        },
        "scientific_rule": (
            "A method is not forced into Synthetic Ground Truth when the synthetic "
            "dataset lacks a method-required exogenous input. N/A is preferable to "
            "creating a truth-leaking or semantically different surrogate."
        ),
    }
    (out / "02_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Expanded10-roster Synthetic Ground-Truth New4 Eligibility v1.1",
        "",
        f"- Status: **{status}**",
        "- Private truth read: **No**",
        "- Reference Map read: **No**",
        "- Synthetic shape: **500 samples × 100 genes**",
        "- Conditions: **5 × 100 samples**",
        "",
        "## Decisions",
        "",
        gate.to_markdown(index=False),
        "",
        "## Formal decision",
        "",
        (
            "The primary DREAM4 SGT evaluation should use the six historical methods "
            "+ DAGMA + GRNFormer + RegDiffusion. GIRAFFE is marked N/A for DREAM4 "
            "because its BRCA method condition requires external motif/PPI priors that "
            "do not exist independently for the synthetic gene namespace."
        ),
        "",
        "This is not a performance exclusion. It is an input-compatibility / truth-firewall rule.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(gate.to_string(index=False))
    print("[STATUS]", status)
    print("[OUTPUT]", out)
    if status != "PASS":
        raise RuntimeError("One or more eligible methods are missing critical runtime assets.")


if __name__ == "__main__":
    main()
