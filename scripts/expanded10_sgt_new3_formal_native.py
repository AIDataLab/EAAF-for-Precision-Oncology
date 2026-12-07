#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root, resolve_release_path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


PROTOCOL = "EXPANDED10_ROSTER_SGT_NEW3_FORMAL_NATIVE_V1_1"
DATASET = "SGT_DREAM4_FULL_seed20260811"

ROOT = project_root()
HIST_SGT_RUN = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / DATASET
)
PREPARED = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth"
    / "_expanded10_qc/02_new4_scientific_eligibility_v1_1/prepared_inputs"
)
OUT = HIST_SGT_RUN / "01_native_audit_expanded10_v1_1"

DAGMA_CONFIG = (
    ROOT / "runs/BRCA_results_expanded_v1"
    / "01_dagma_registration_preflight_v1_0/dagma_formal_config_v1_0.json"
)
DAGMA_RUNNER = ROOT / "scripts/dagma_native_audit.py"
GRNFORMER_RUNNER = ROOT / "scripts/grnformer_native_audit.py"
REGDIFF_RUNNER = ROOT / "scripts/regdiffusion_native_audit.py"

GRNFORMER_REPO_A = resolve_release_path('/data/WJR/gesubnet_agent/external/GRNformer')
GRNFORMER_REPO_B = resolve_release_path('/data/WJR/gesubnet_agent/external/GRNFormer')
REGDIFF_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/RegDiffusion')

SUBTYPES = [0, 1, 2, 3, 4]
EXPECTED_COUNTS = {0: 100, 1: 100, 2: 100, 3: 100, 4: 100}
EXPECTED_GENES = 100

PRIVATE_TRUTH_TOKENS = (
    "90_ground_truth_private",
    "truth_pair_universe",
    "ground_truth_private",
)
REFERENCE_TOKENS = (
    "reference_evidence_map",
    "biogrid",
    "reactome",
)

# Frozen historical SGT policy is NOT executed in 112D, but recording its hash
# here helps preserve the protocol chain.
FROZEN_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)


# Generic helpers

def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def assert_truth_firewall(paths: Iterable[Path]) -> None:
    for p in paths:
        s = str(p).lower()
        for tok in PRIVATE_TRUTH_TOKENS:
            if tok in s:
                raise RuntimeError(
                    f"Truth-firewall violation: path contains forbidden token "
                    f"{tok!r}: {p}"
                )


def assert_source_firewall(script_path: Path) -> None:
    """
    The source methods may contain documentation words such as 'benchmark',
    therefore we only forbid explicit private-truth / Reference-map resource
    tokens in this wrapper's INPUT paths. This check records source visibility
    but does not attempt to rewrite upstream method source.
    """
    if not script_path.exists():
        raise FileNotFoundError(script_path)


def read_prepared_inputs(prepared_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    expression_csv = prepared_dir / "expression_sample_by_gene.csv"
    labels_csv = prepared_dir / "labels.csv"
    regulators = prepared_dir / "all_genes_regulators.txt"
    assert_truth_firewall([expression_csv, labels_csv, regulators])

    for p in (expression_csv, labels_csv, regulators):
        if not p.exists():
            raise FileNotFoundError(p)

    e = pd.read_csv(expression_csv)
    l = pd.read_csv(labels_csv)

    if "sample_id" not in e.columns:
        raise ValueError("Prepared expression file lacks sample_id.")
    if {"sample_id", "subtype"} - set(l.columns):
        raise ValueError("Prepared labels file lacks sample_id/subtype.")
    if e["sample_id"].astype(str).tolist() != l["sample_id"].astype(str).tolist():
        raise ValueError("Prepared expression/label sample order mismatch.")

    X = e.drop(columns=["sample_id"]).apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(l["subtype"], errors="raise").astype(int).to_numpy()

    if X.shape != (500, EXPECTED_GENES):
        raise RuntimeError(f"Expected prepared SGT shape (500,100), got {X.shape}.")
    counts = {int(s): int(np.sum(y == s)) for s in sorted(np.unique(y))}
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected SGT condition counts: {counts}")
    if X.columns.duplicated().any():
        raise RuntimeError("Duplicate synthetic gene names.")
    if not np.isfinite(X.to_numpy(float)).all():
        raise RuntimeError("Prepared expression contains non-finite values.")

    return X, y, l


def resolve_grnformer_repo(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        repo = explicit.resolve()
    elif GRNFORMER_REPO_A.exists():
        repo = GRNFORMER_REPO_A.resolve()
    else:
        repo = GRNFORMER_REPO_B.resolve()
    if not (repo / "infer_grn.py").exists():
        raise FileNotFoundError(repo / "infer_grn.py")
    return repo



def materialize_grnformer_sgt_launcher(
    root: Path,
    out: Path,
) -> Path:
    """
    Create a tiny SGT-only launcher around the frozen formal GRNFormer runner.

    The original script-91 Native Audit logic is NOT edited.  The launcher only
    replaces its BRCA-specific input parsers:
      * removes the frozen 102-gene assertion;
      * removes the frozen 638-sample assertion.

    All ranking, candidate selection, bootstrap/deletion logic, status rules,
    adapter code, bridge code, and checkpoint remain the original formal code.
    """
    original = root / "scripts/grnformer_native_audit.py"
    if not original.exists():
        raise FileNotFoundError(original)

    launcher_dir = out / "_protocol_sources"
    launcher_dir.mkdir(parents=True, exist_ok=True)
    launcher = launcher_dir / "91S_run_grnformer_sgt_native_audit_launcher_v1_0.py"

    code = r"""#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = __EAAF_RELEASE_ROOT__
ORIGINAL = ROOT / "scripts/grnformer_native_audit.py"


def load_original():
    spec = importlib.util.spec_from_file_location(
        "grnformer_formal_runner_original_sgt",
        str(ORIGINAL),
    )
    if spec is None or spec.loader is None:
        raise ImportError(ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_expression_sgt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "sample_id" in df.columns:
        idx = df["sample_id"].astype(str)
        x = df.drop(columns=["sample_id"]).apply(
            pd.to_numeric, errors="raise"
        )
        x.index = idx
    else:
        first = df.columns[0]
        first_numeric = pd.to_numeric(df[first], errors="coerce")
        if first_numeric.isna().any():
            idx = df[first].astype(str)
            x = df.drop(columns=[first]).apply(
                pd.to_numeric, errors="raise"
            )
            x.index = idx
        else:
            x = df.apply(pd.to_numeric, errors="raise")

    if x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError(
            f"SGT expression must have >=2 samples and >=2 genes; got {x.shape}."
        )
    if x.columns.duplicated().any():
        raise ValueError("Duplicate gene names in SGT expression.")
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("SGT expression contains non-finite values.")
    return x


def read_labels_sgt(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    if "subtype" in df.columns:
        s = pd.to_numeric(df["subtype"], errors="raise").astype(int)
    else:
        s = pd.to_numeric(df.iloc[:, -1], errors="raise").astype(int)

    if len(s) < 2:
        raise ValueError(f"SGT labels contain too few rows: {len(s)}")
    return s.reset_index(drop=True)


def main() -> None:
    runner = load_original()

    # Only the two dataset-shape parsers are overridden.
    runner.read_expression = read_expression_sgt
    runner.read_labels = read_labels_sgt

    runner.main()


if __name__ == "__main__":
    main()
"""
    code = code.replace("__EAAF_RELEASE_ROOT__", f"Path({str(root.resolve())!r})")
    launcher.write_text(code, encoding="utf-8")
    compile(code, str(launcher), "exec")
    return launcher


def normalize_grnformer_sgt_metadata(
    publish_dir: Path,
    launcher: Path,
) -> None:
    """
    Correct dataset metadata after the original formal runner publishes.

    This does not alter edge scores, candidate identities, Native Audit metrics,
    or native_status.  It only prevents a legacy BRCA dataset label from
    surviving into the synthetic registry.
    """
    parquet = publish_dir / "audited_edges.parquet"
    manifest_path = publish_dir / "run_manifest.json"

    if parquet.exists():
        df = pd.read_parquet(parquet)
        if "dataset" in df.columns:
            df["dataset"] = DATASET
            df.to_parquet(parquet, index=False)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        old_dataset = manifest.get("dataset")
        if old_dataset is not None and old_dataset != DATASET:
            manifest["source_runner_dataset_label"] = old_dataset
        manifest["dataset"] = DATASET
        manifest["sgt_input_wrapper"] = {
            "launcher": str(launcher),
            "launcher_sha256": sha256_file(launcher),
            "original_runner": str(GRNFORMER_RUNNER),
            "original_runner_sha256": sha256_file(GRNFORMER_RUNNER),
            "scope": (
                "input parser only: remove BRCA-specific 102-gene and "
                "638-sample shape guards"
            ),
            "native_logic_changed": False,
            "ranking_logic_changed": False,
            "status_logic_changed": False,
            "truth_files_read": False,
        }
        write_json(manifest, manifest_path)


def three_file_complete(path: Path) -> bool:
    return all((path / f).is_file() for f in (
        "audited_edges.parquet", "summary.md", "run_manifest.json"
    ))


def archive_partial(path: Path, archive_root: Path) -> None:
    if not path.exists() or not any(path.iterdir()):
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = archive_root / f"{path.name}_{stamp}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dst))
    print(f"[ARCHIVED] {path} -> {dst}", flush=True)


def gene_cols(df: pd.DataFrame) -> Tuple[str, str]:
    for a, b in (
        ("gene_a", "gene_b"),
        ("regulator", "target"),
        ("source", "target"),
        ("base_source", "base_target"),
    ):
        if a in df.columns and b in df.columns:
            aa = df[a]
            bb = df[b]
            if not (aa.isna().all() or bb.isna().all()):
                return a, b
    if "skeleton_key" in df.columns:
        return "_from_skeleton_a", "_from_skeleton_b"
    raise KeyError(f"Cannot resolve gene endpoints from columns={list(df.columns)}")


def normalize_skeleton(a: Any, b: Any) -> str:
    a = str(a).strip().upper()
    b = str(b).strip().upper()
    return "--".join(sorted((a, b)))


def inspect_audited(method: str, df: pd.DataFrame, genes: set[str]) -> List[dict]:
    rows = []
    for subtype in SUBTYPES:
        q = df.loc[pd.to_numeric(df["subtype"], errors="coerce").eq(subtype)].copy()
        if len(q) == 0:
            rows.append({
                "method": method,
                "subtype": subtype,
                "rows": 0,
                "unique_skeletons": 0,
                "out_of_universe": None,
                "native_status_missing": None,
                "capacity_pass": False,
                "status_counts": "{}",
            })
            continue

        if {"gene_a", "gene_b"}.issubset(q.columns):
            a = q["gene_a"].astype(str).str.strip().str.upper()
            b = q["gene_b"].astype(str).str.strip().str.upper()
        elif {"regulator", "target"}.issubset(q.columns):
            a = q["regulator"].astype(str).str.strip().str.upper()
            b = q["target"].astype(str).str.strip().str.upper()
        elif {"base_source", "base_target"}.issubset(q.columns):
            # RegDiffusion also has gene_a/gene_b; this is only fallback.
            a = q["base_source"].astype(str).str.strip().str.upper()
            b = q["base_target"].astype(str).str.strip().str.upper()
        elif "skeleton_key" in q.columns:
            parts = q["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
            if parts.shape[1] != 2:
                raise RuntimeError(f"{method} subtype {subtype}: invalid skeleton_key.")
            a = parts[0].str.strip().str.upper()
            b = parts[1].str.strip().str.upper()
        else:
            raise RuntimeError(f"{method}: no usable endpoint columns.")

        sk = pd.Series(
            [normalize_skeleton(x, z) for x, z in zip(a, b)],
            index=q.index,
        )
        out_universe = int((~a.isin(genes) | ~b.isin(genes)).sum())
        native_missing = (
            int(q["native_status"].isna().sum())
            if "native_status" in q.columns else len(q)
        )
        status_counts = (
            q["native_status"].fillna("MISSING").astype(str).value_counts().to_dict()
            if "native_status" in q.columns else {"MISSING": len(q)}
        )

        unique_sk = int(sk.nunique())
        if method == "dagma":
            capacity_pass = unique_sk >= 30
        elif method == "grnformer":
            capacity_pass = unique_sk >= 300
        elif method == "regdiffusion":
            capacity_pass = unique_sk == 300
        else:
            capacity_pass = False

        rows.append({
            "method": method,
            "subtype": subtype,
            "rows": int(len(q)),
            "unique_skeletons": unique_sk,
            "out_of_universe": out_universe,
            "native_status_missing": native_missing,
            "capacity_pass": bool(capacity_pass),
            "status_counts": json.dumps(
                {str(k): int(v) for k, v in status_counts.items()},
                ensure_ascii=False, sort_keys=True,
            ),
        })
    return rows


# Preflight

def preflight(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    prepared = args.prepared_dir.resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    X, y, labels = read_prepared_inputs(prepared)
    genes = [str(g) for g in X.columns]

    required = [
        DAGMA_CONFIG,
        DAGMA_RUNNER,
        GRNFORMER_RUNNER,
        REGDIFF_RUNNER,
        prepared / "all_genes_regulators.txt",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    cfg = json.loads(DAGMA_CONFIG.read_text(encoding="utf-8"))
    if cfg.get("config_version") != "DAGMA_FORMAL_BRCA_V1_0":
        raise RuntimeError(
            f"Unexpected DAGMA frozen config version: {cfg.get('config_version')}"
        )

    grn_repo = resolve_grnformer_repo(args.grnformer_repo)
    checkpoint = (
        args.grnformer_checkpoint.resolve()
        if args.grnformer_checkpoint is not None
        else grn_repo / "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    if not (args.regdiffusion_repo.resolve() / "regdiffusion/trainer.py").exists():
        raise FileNotFoundError(
            args.regdiffusion_repo.resolve() / "regdiffusion/trainer.py"
        )

    # Script 91 is intentionally BRCA-locked at the parser layer
    # (102 genes / 638 labels).  For SGT we keep its formal Native Audit logic
    # intact and use a tiny launcher that overrides only those two shape guards.
    grn_launcher = materialize_grnformer_sgt_launcher(root, out)

    # Validate the frozen prepared data with the SGT parser contract.
    grn_expr = pd.read_csv(prepared / "expression_sample_by_gene.csv")
    if "sample_id" not in grn_expr.columns:
        raise RuntimeError("Prepared SGT expression lacks sample_id.")
    if grn_expr.shape != (500, EXPECTED_GENES + 1):
        raise RuntimeError(
            f"Prepared SGT expression table returned {grn_expr.shape}, "
            "expected (500,101) including sample_id."
        )

    grn_label_df = pd.read_csv(prepared / "labels.csv")
    if {"sample_id", "subtype"} - set(grn_label_df.columns):
        raise RuntimeError("Prepared SGT labels lack sample_id/subtype.")
    parsed_counts = {
        int(k): int(v)
        for k, v in grn_label_df["subtype"].astype(int).value_counts().sort_index().items()
    }
    if parsed_counts != EXPECTED_COUNTS:
        raise RuntimeError(
            f"Prepared SGT condition counts mismatch: {parsed_counts}"
        )

    # The TF parser itself is dataset-agnostic, so exercise the original formal
    # runner's exact parser here.
    grn_mod = load_module(GRNFORMER_RUNNER, "sgt112d_grnformer_preflight")
    tfs = grn_mod.read_tf_list(prepared / "all_genes_regulators.txt")
    tfs_norm = {str(x).strip().upper() for x in tfs}
    genes_norm = {str(x).strip().upper() for x in genes}
    if tfs_norm != genes_norm:
        raise RuntimeError(
            f"GRNFormer formal runner parsed TF universe mismatch: "
            f"TF={len(tfs_norm)} genes={len(genes_norm)} "
            f"missing={sorted(genes_norm - tfs_norm)[:10]} "
            f"extra={sorted(tfs_norm - genes_norm)[:10]}"
        )

    # Test the exact RegDiffusion helper API/constant surface.
    rd_mod = load_module(REGDIFF_RUNNER, "sgt112d_regdiff_preflight")
    needed = [
        "N_BOOT", "N_DELETE", "DELETE_FRAC", "MIN_SUCCESS_RATE",
        "SMALL_SUBTYPE_THRESHOLD", "NATIVE_K",
        "import_regdiffusion", "fit_regdiffusion",
        "summarize_rebuild", "status_for_row",
    ]
    missing = [name for name in needed if not hasattr(rd_mod, name)]
    if missing:
        raise RuntimeError(f"RegDiffusion script-97 missing helpers/constants: {missing}")

    if int(rd_mod.NATIVE_K) != 300:
        raise RuntimeError(f"RegDiffusion NATIVE_K changed: {rd_mod.NATIVE_K}")
    if int(rd_mod.N_BOOT) != 30 or int(rd_mod.N_DELETE) != 20:
        raise RuntimeError(
            f"RegDiffusion formal repeat counts changed: "
            f"N_BOOT={rd_mod.N_BOOT}, N_DELETE={rd_mod.N_DELETE}"
        )
    if abs(float(rd_mod.DELETE_FRAC) - 0.20) > 1e-12:
        raise RuntimeError(f"RegDiffusion DELETE_FRAC changed: {rd_mod.DELETE_FRAC}")

    rows = [
        {
            "method": "dagma",
            "eligible": True,
            "formal_source": str(DAGMA_RUNNER),
            "source_sha256": sha256_file(DAGMA_RUNNER),
            "candidate_rule": "all DAGMA thresholded directed edges",
            "truth_read": False,
        },
        {
            "method": "grnformer",
            "eligible": True,
            "formal_source": str(GRNFORMER_RUNNER),
            "source_sha256": sha256_file(GRNFORMER_RUNNER),
            "candidate_rule": "Top-300 skeletons incl boundary ties",
            "truth_read": False,
        },
        {
            "method": "regdiffusion",
            "eligible": True,
            "formal_source": str(REGDIFF_RUNNER),
            "source_sha256": sha256_file(REGDIFF_RUNNER),
            "candidate_rule": "Top-300 skeletons",
            "truth_read": False,
        },
        {
            "method": "giraffe",
            "eligible": False,
            "formal_source": "N/A",
            "source_sha256": None,
            "candidate_rule": "N/A",
            "truth_read": False,
        },
    ]
    pd.DataFrame(rows).to_csv(out / "00_preflight_methods.csv", index=False)

    manifest = {
        "protocol": PROTOCOL,
        "stage": "preflight",
        "status": "PASS",
        "created_at_utc": utcnow(),
        "dataset": DATASET,
        "truth_files_read": False,
        "reference_evidence_map_read": False,
        "synthetic_external_evidence_read": False,
        "frozen_policy_sha256_for_later_stage": FROZEN_POLICY_SHA256,
        "prepared_inputs": {
            "expression": str(prepared / "expression_sample_by_gene.csv"),
            "expression_sha256": sha256_file(
                prepared / "expression_sample_by_gene.csv"
            ),
            "labels": str(prepared / "labels.csv"),
            "labels_sha256": sha256_file(prepared / "labels.csv"),
            "regulators": str(prepared / "all_genes_regulators.txt"),
            "regulators_sha256": sha256_file(
                prepared / "all_genes_regulators.txt"
            ),
            "shape": [int(X.shape[0]), int(X.shape[1])],
            "condition_counts": {
                str(k): int(v) for k, v in EXPECTED_COUNTS.items()
            },
        },
        "dagma_frozen_config": {
            "path": str(DAGMA_CONFIG),
            "sha256": sha256_file(DAGMA_CONFIG),
            "config_version": cfg.get("config_version"),
        },
        "grnformer": {
            "repo": str(grn_repo),
            "checkpoint": str(checkpoint),
            "original_formal_runner": str(GRNFORMER_RUNNER),
            "original_formal_runner_sha256": sha256_file(GRNFORMER_RUNNER),
            "sgt_input_launcher": str(grn_launcher),
            "sgt_input_launcher_sha256": sha256_file(grn_launcher),
            "parser_adaptation_only": True,
            "checkpoint_sha256": sha256_file(checkpoint),
            "synthetic_regulator_policy": "all_100_DREAM_nodes",
        },
        "regdiffusion": {
            "repo": str(args.regdiffusion_repo.resolve()),
            "NATIVE_K": int(rd_mod.NATIVE_K),
            "N_BOOT": int(rd_mod.N_BOOT),
            "N_DELETE": int(rd_mod.N_DELETE),
            "DELETE_FRAC": float(rd_mod.DELETE_FRAC),
            "MIN_SUCCESS_RATE": float(rd_mod.MIN_SUCCESS_RATE),
        },
        "giraffe": {
            "status": "N/A",
            "reason": "independent truth-free DREAM4 motif/PPI prior unavailable",
        },
    }
    write_json(manifest, out / "00_preflight_manifest.json")

    summary = f"""# 112D Formal SGT New3 Native Audit — preflight

- Status: **PASS**
- Dataset: `{DATASET}`
- Prepared expression: **500 × 100**
- Five conditions: **100 samples each**
- Private truth read: **No**
- Reference Evidence Map read: **No**
- Synthetic external evidence read: **No**
- DAGMA: **eligible**
- GRNFormer: **eligible**, original formal Native Audit reused through an SGT input-parser launcher; all 100 synthetic regulators verified
- RegDiffusion: **eligible**, script-97 formal helper contract verified
- GIRAFFE: **N/A**, independent truth-free motif/PPI prior unavailable

This preflight performs no model training.
"""
    (out / "00_preflight_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


# DAGMA

def build_dagma_command(
    args: argparse.Namespace,
    frozen: dict,
    subtype: int,
    publish_dir: Path,
) -> List[str]:
    m = frozen["model"]
    a = frozen["formal_native_audit"]

    cmd = [
        sys.executable, str(DAGMA_RUNNER),
        "--root", str(args.root.resolve()),
        "--dataset", DATASET,
        "--expression_csv", str(
            args.prepared_dir.resolve() / "expression_sample_by_gene.csv"
        ),
        "--labels_csv", str(args.prepared_dir.resolve() / "labels.csv"),
        "--subtype", str(subtype),
        "--publish_dir", str(publish_dir),
        "--lambda1", str(m["lambda1"]),
        "--w_threshold", str(m["w_threshold"]),
        "--T", str(m["T"]),
        "--mu_init", str(m["mu_init"]),
        "--mu_factor", str(m["mu_factor"]),
        "--warm_iter", str(m["warm_iter"]),
        "--max_iter", str(m["max_iter"]),
        "--lr", str(m["lr"]),
        "--checkpoint", str(m["checkpoint"]),
        "--num_bootstrap", str(a["bootstrap_repeats"]),
        "--num_delete_repeats", str(a["delete_repeats"]),
        "--delete_fraction", str(a["delete_fraction"]),
        "--variance_tol", str(m["variance_tol"]),
        "--min_success_rate", str(a["min_success_rate"]),
        "--small_subtype_threshold", str(a["small_subtype_threshold"]),
        "--seed", str(a["random_seed"]),
        "--preview_rows", "30",
    ]
    return cmd


def combine_dagma_outputs(method_dir: Path) -> None:
    tables = []
    for subtype in SUBTYPES:
        p = method_dir / f"subtype_{subtype}" / "audited_edges.parquet"
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_parquet(p).copy()
        if "subtype" not in df.columns:
            df["subtype"] = subtype
        tables.append(df)
    all_df = pd.concat(tables, ignore_index=True, sort=False)
    all_df.to_parquet(method_dir / "audited_edges.parquet", index=False)

    status_table = (
        all_df.groupby(["subtype", "native_status"], dropna=False)
        .size().rename("rows").reset_index()
    )
    status_table.to_csv(method_dir / "status_counts.csv", index=False)

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utcnow(),
        "dataset": DATASET,
        "method": "dagma",
        "method_family": "causal_dag",
        "truth_files_read": False,
        "reference_evidence_map_read": False,
        "synthetic_external_evidence_read": False,
        "source_runner": str(DAGMA_RUNNER),
        "source_runner_sha256": sha256_file(DAGMA_RUNNER),
        "frozen_config": str(DAGMA_CONFIG),
        "frozen_config_sha256": sha256_file(DAGMA_CONFIG),
        "rows": int(len(all_df)),
        "subtypes": SUBTYPES,
        "source_subtype_manifests": {
            str(s): str(method_dir / f"subtype_{s}" / "run_manifest.json")
            for s in SUBTYPES
        },
    }
    write_json(manifest, method_dir / "sgt_method_manifest.json")

    lines = [
        "# DAGMA — formal DREAM4 SGT Native Audit",
        "",
        f"- Dataset: `{DATASET}`",
        "- Private truth read: **No**",
        "- Frozen Step75 DAGMA model/audit configuration reused: **Yes**",
        f"- Total audited rows: **{len(all_df)}**",
        "",
        "## Status counts",
        "",
        status_table.to_markdown(index=False),
        "",
    ]
    (method_dir / "sgt_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_dagma(args: argparse.Namespace) -> None:
    prepared = args.prepared_dir.resolve()
    out = args.out_dir.resolve()
    X, y, _ = read_prepared_inputs(prepared)

    frozen = json.loads(DAGMA_CONFIG.read_text(encoding="utf-8"))
    if frozen.get("config_version") != "DAGMA_FORMAL_BRCA_V1_0":
        raise RuntimeError("Frozen DAGMA config version mismatch.")

    method_dir = out / "dagma"
    method_dir.mkdir(parents=True, exist_ok=True)
    logs = method_dir / "_logs"
    logs.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    thread_count = str(int(args.dagma_threads))
    for key in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    ):
        env[key] = thread_count

    execution = []

    for subtype in SUBTYPES:
        subdir = method_dir / f"subtype_{subtype}"

        if args.resume and three_file_complete(subdir):
            print(f"[DAGMA SKIP] subtype={subtype} formal three-file output exists.")
            execution.append({
                "subtype": subtype, "executed": False, "returncode": 0,
                "status": "SKIPPED_COMPLETE",
            })
            continue

        if subdir.exists() and any(subdir.iterdir()):
            if args.archive_partial:
                archive_partial(subdir, method_dir / "_partial_archive")
            else:
                raise RuntimeError(
                    f"DAGMA subtype {subtype} output is non-empty but incomplete: {subdir}. "
                    "Inspect it, then rerun with --archive-partial if appropriate."
                )

        cmd = build_dagma_command(args, frozen, subtype, subdir)
        log_path = logs / f"subtype_{subtype}.log"
        print("[DAGMA CMD]", " ".join(cmd), flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("COMMAND:\n" + " ".join(cmd) + "\n\n")
            log.flush()
            cp = subprocess.run(
                cmd,
                cwd=str(args.root.resolve()),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = time.time() - t0

        execution.append({
            "subtype": subtype,
            "executed": True,
            "returncode": int(cp.returncode),
            "runtime_sec": elapsed,
            "log": str(log_path),
            "status": "PASS" if cp.returncode == 0 else "FAIL",
        })
        if cp.returncode != 0:
            pd.DataFrame(execution).to_csv(
                method_dir / "execution_status.csv", index=False
            )
            raise RuntimeError(
                f"DAGMA subtype {subtype} failed, returncode={cp.returncode}; "
                f"see {log_path}"
            )

    pd.DataFrame(execution).to_csv(
        method_dir / "execution_status.csv", index=False
    )
    combine_dagma_outputs(method_dir)
    print("[PASS] DAGMA formal SGT Native Audit complete.", flush=True)


# GRNFormer

def run_grnformer(args: argparse.Namespace) -> None:
    prepared = args.prepared_dir.resolve()
    out = args.out_dir.resolve()
    X, y, _ = read_prepared_inputs(prepared)

    method_dir = out / "grnformer"
    if args.resume and three_file_complete(method_dir):
        print("[GRNFormer SKIP] formal three-file output exists.")
        return

    repo = resolve_grnformer_repo(args.grnformer_repo)
    checkpoint = (
        args.grnformer_checkpoint.resolve()
        if args.grnformer_checkpoint is not None
        else repo / "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    tf_file = prepared / "all_genes_regulators.txt"

    # Script 91's Native Audit implementation is reused unchanged, while an
    # SGT-only launcher removes only its BRCA-specific input shape guards.
    launcher = materialize_grnformer_sgt_launcher(args.root.resolve(), out)

    mod = load_module(GRNFORMER_RUNNER, "sgt112d_grnformer_gate")
    parsed_tfs = {str(x).strip().upper() for x in mod.read_tf_list(tf_file)}
    genes = {str(x).strip().upper() for x in X.columns}
    if parsed_tfs != genes:
        raise RuntimeError(
            f"GRNFormer formal TF parser mismatch: parsed={len(parsed_tfs)}, genes={len(genes)}"
        )

    work = out / "_work" / "grnformer"
    no_step90 = out / "_work" / "grnformer_no_brca_step90"
    work.mkdir(parents=True, exist_ok=True)
    no_step90.mkdir(parents=True, exist_ok=True)
    method_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(launcher),
        "--root", str(args.root.resolve()),
        "--grnformer_repo", str(repo),
        "--grnformer_python", str(sys.executable),
        "--expression_csv", str(prepared / "expression_sample_by_gene.csv"),
        "--labels_csv", str(prepared / "labels.csv"),
        "--tf_file", str(tf_file),
        "--checkpoint", str(checkpoint),
        "--step90_dir", str(no_step90),
        "--subtypes", "0", "1", "2", "3", "4",
        "--audit_top_n", "300",
        "--benchmark_k", "30",
        "--n_bootstrap", "30",
        "--n_deletion", "20",
        "--deletion_fraction", "0.20",
        "--min_success_rate", "0.80",
        "--small_subtype_threshold", "30",
        "--base_seed", "2024",
        "--coexpression_threshold", "0.1",
        "--max_subgraph_size", "100",
        "--cuda_visible_devices", str(args.cuda_visible_devices),
        "--work_dir", str(work),
        "--publish_dir", str(method_dir),
    ]

    logs = out / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "grnformer_formal.log"
    print("[GRNFormer CMD]", " ".join(cmd), flush=True)
    t0 = time.time()
    with log_path.open("a" if args.resume else "w", encoding="utf-8") as log:
        log.write("\nCOMMAND:\n" + " ".join(cmd) + "\n\n")
        log.flush()
        cp = subprocess.run(
            cmd,
            cwd=str(args.root.resolve()),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.time() - t0
    if cp.returncode != 0:
        raise RuntimeError(
            f"GRNFormer formal run failed returncode={cp.returncode}; see {log_path}"
        )
    if not three_file_complete(method_dir):
        raise RuntimeError(
            f"GRNFormer runner returned 0 but three-file output is incomplete: {method_dir}"
        )

    # Correct only legacy dataset metadata; Native Audit numeric/status evidence
    # remains byte-for-byte derived from the original formal logic.
    normalize_grnformer_sgt_metadata(method_dir, launcher)

    # Sidecar provenance.
    sidecar = {
        "protocol": PROTOCOL,
        "created_at_utc": utcnow(),
        "dataset": DATASET,
        "method": "grnformer",
        "method_family": "pretrained_gnn_grn",
        "information_condition":
            "external_supervised_pretraining_plus_target_expression",
        "truth_files_read": False,
        "reference_evidence_map_read": False,
        "synthetic_external_evidence_read": False,
        "synthetic_regulator_policy":
            "all 100 DREAM nodes; preregistered synthetic-domain convention",
        "formal_runner": str(GRNFORMER_RUNNER),
        "formal_runner_sha256": sha256_file(GRNFORMER_RUNNER),
        "sgt_input_launcher": str(launcher),
        "sgt_input_launcher_sha256": sha256_file(launcher),
        "parser_adaptation_only": True,
        "repo": str(repo),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "runtime_sec": elapsed,
        "log": str(log_path),
    }
    write_json(sidecar, method_dir / "sgt_provenance.json")
    print("[PASS] GRNFormer formal SGT Native Audit complete.", flush=True)


# RegDiffusion

def required_attr(mod: Any, name: str) -> Any:
    if not hasattr(mod, name):
        raise AttributeError(f"{mod.__name__} lacks required attribute {name}")
    return getattr(mod, name)


def ensure_regdiff_base(
    mod: Any,
    rd: Any,
    X: np.ndarray,
    genes: np.ndarray,
    device: str,
    base_seed: int,
    subtype: int,
    subtype_work: Path,
    native_k: int,
) -> pd.DataFrame:
    full_path = subtype_work / "full_fit_skeletons.parquet"
    base_path = subtype_work / "native_candidates_top300.parquet"
    meta_path = subtype_work / "full_fit_metadata.json"

    if full_path.exists() and base_path.exists():
        full = pd.read_parquet(full_path)
        base = pd.read_parquet(base_path)
        if len(base) != native_k:
            raise RuntimeError(
                f"Cached RegDiffusion base has {len(base)} rows, expected {native_k}"
            )
        print(f"[RegDiffusion FULL REUSE] subtype={subtype}", flush=True)
        return base

    full_seed = int(base_seed + subtype * 100000)
    t0 = time.time()
    _, full = mod.fit_regdiffusion(rd, X, genes, device, full_seed)
    if len(full) < native_k:
        raise RuntimeError(
            f"RegDiffusion subtype {subtype}: only {len(full)} rankable skeletons."
        )

    full = full.copy().reset_index(drop=True)
    full.to_parquet(full_path, index=False)

    base = full.head(native_k).copy().reset_index(drop=True)
    base["candidate_rank"] = np.arange(1, len(base) + 1, dtype=int)
    if "rank" in base.columns:
        base["native_full_rank"] = pd.to_numeric(base["rank"], errors="coerce")
    else:
        base["native_full_rank"] = base["candidate_rank"].astype(float)

    if "gene_a" not in base.columns or "gene_b" not in base.columns:
        parts = base["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
        if parts.shape[1] != 2:
            raise RuntimeError("Cannot derive RegDiffusion gene_a/gene_b.")
        base["gene_a"] = parts[0]
        base["gene_b"] = parts[1]

    base.to_parquet(base_path, index=False)
    write_json({
        "subtype": subtype,
        "full_fit_seed": full_seed,
        "runtime_sec": time.time() - t0,
        "rankable_skeletons": int(len(full)),
        "native_k": native_k,
        "truth_files_read": False,
    }, meta_path)
    print(
        f"[RegDiffusion FULL DONE] subtype={subtype} "
        f"rankable={len(full)} seed={full_seed}",
        flush=True,
    )
    return base


def run_regdiff_subtype(
    args: argparse.Namespace,
    mod: Any,
    rd: Any,
    expr: pd.DataFrame,
    labels: np.ndarray,
    subtype: int,
) -> Tuple[pd.DataFrame, dict]:
    out = args.out_dir.resolve()
    method_dir = out / "regdiffusion"
    subtype_work = out / "_work" / "regdiffusion" / f"subtype_{subtype}"
    subtype_work.mkdir(parents=True, exist_ok=True)

    genes = expr.columns.to_numpy(dtype=str)
    X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
    n = len(X)

    n_boot = int(required_attr(mod, "N_BOOT"))
    n_delete = int(required_attr(mod, "N_DELETE"))
    delete_frac = float(required_attr(mod, "DELETE_FRAC"))
    min_success_rate = float(required_attr(mod, "MIN_SUCCESS_RATE"))
    small_threshold = int(required_attr(mod, "SMALL_SUBTYPE_THRESHOLD"))
    native_k = int(required_attr(mod, "NATIVE_K"))

    if native_k != 300 or n_boot != 30 or n_delete != 20:
        raise RuntimeError(
            f"RegDiffusion formal contract changed: "
            f"K={native_k}, boot={n_boot}, delete={n_delete}"
        )
    if abs(delete_frac - 0.20) > 1e-12:
        raise RuntimeError(f"RegDiffusion deletion fraction changed: {delete_frac}")

    base = ensure_regdiff_base(
        mod=mod, rd=rd, X=X, genes=genes,
        device=args.regdiffusion_device,
        base_seed=args.regdiffusion_base_seed,
        subtype=subtype, subtype_work=subtype_work,
        native_k=native_k,
    )

    replicate_records = []
    candidate_records = []
    errors = []

    boot_dir = subtype_work / "bootstrap"
    del_dir = subtype_work / "deletion"
    boot_dir.mkdir(parents=True, exist_ok=True)
    del_dir.mkdir(parents=True, exist_ok=True)

    # Exact script-97 sampling/model-seed policy.
    for r in range(n_boot):
        sample_seed = int(
            args.regdiffusion_base_seed + subtype * 100000 + 1000 + r
        )
        model_seed = int(
            args.regdiffusion_base_seed + subtype * 100000 + 11000 + r
        )
        rng = np.random.default_rng(sample_seed)
        idx = rng.integers(0, n, size=n, endpoint=False)
        Xr = X[idx]
        cache_path = boot_dir / f"b{r:03d}.parquet"

        t0 = time.time()
        try:
            if args.resume and cache_path.exists():
                sk = pd.read_parquet(cache_path)
                reused = True
            else:
                _, sk = mod.fit_regdiffusion(
                    rd, Xr, genes, args.regdiffusion_device, model_seed
                )
                sk.to_parquet(cache_path, index=False)
                reused = False

            rec, meta = mod.summarize_rebuild(
                base, sk, "bootstrap", r, model_seed
            )
            candidate_records.append(rec)
            replicate_records.append({
                **meta,
                "sample_seed": sample_seed,
                "n_input_rows": int(len(Xr)),
                "n_unique_source_samples": int(len(np.unique(idx))),
                "runtime_sec": time.time() - t0,
                "success": True,
                "cache_reused": reused,
                "error": None,
            })
            print(
                f"[RegDiffusion subtype={subtype} BOOT {r+1:02d}/{n_boot}] "
                f"OK reused={reused}", flush=True
            )
        except Exception as exc:
            replicate_records.append({
                "replicate_type": "bootstrap",
                "replicate_index": r,
                "model_seed": model_seed,
                "sample_seed": sample_seed,
                "n_input_rows": int(len(Xr)),
                "runtime_sec": time.time() - t0,
                "success": False,
                "cache_reused": False,
                "error": repr(exc),
            })
            errors.append({
                "phase": "bootstrap", "replicate_index": r,
                "error": repr(exc), "traceback": traceback.format_exc(),
            })
            print(
                f"[RegDiffusion subtype={subtype} BOOT {r+1:02d}/{n_boot}] "
                f"FAIL {exc!r}", flush=True
            )

    n_remove = max(1, int(round(n * delete_frac)))
    n_keep = n - n_remove
    if n_keep < 2:
        raise RuntimeError(
            f"RegDiffusion subtype {subtype}: too few samples after deletion."
        )

    for r in range(n_delete):
        sample_seed = int(
            args.regdiffusion_base_seed + subtype * 100000 + 21000 + r
        )
        model_seed = int(
            args.regdiffusion_base_seed + subtype * 100000 + 31000 + r
        )
        rng = np.random.default_rng(sample_seed)
        remove = np.sort(rng.choice(n, size=n_remove, replace=False))
        keep = np.ones(n, dtype=bool)
        keep[remove] = False
        Xr = X[keep]
        cache_path = del_dir / f"d{r:03d}.parquet"

        t0 = time.time()
        try:
            if args.resume and cache_path.exists():
                sk = pd.read_parquet(cache_path)
                reused = True
            else:
                _, sk = mod.fit_regdiffusion(
                    rd, Xr, genes, args.regdiffusion_device, model_seed
                )
                sk.to_parquet(cache_path, index=False)
                reused = False

            rec, meta = mod.summarize_rebuild(
                base, sk, "deletion", r, model_seed
            )
            candidate_records.append(rec)
            replicate_records.append({
                **meta,
                "sample_seed": sample_seed,
                "n_input_rows": int(len(Xr)),
                "runtime_sec": time.time() - t0,
                "success": True,
                "cache_reused": reused,
                "error": None,
            })
            print(
                f"[RegDiffusion subtype={subtype} DEL {r+1:02d}/{n_delete}] "
                f"OK reused={reused}", flush=True
            )
        except Exception as exc:
            replicate_records.append({
                "replicate_type": "deletion",
                "replicate_index": r,
                "model_seed": model_seed,
                "sample_seed": sample_seed,
                "n_input_rows": int(len(Xr)),
                "runtime_sec": time.time() - t0,
                "success": False,
                "cache_reused": False,
                "error": repr(exc),
            })
            errors.append({
                "phase": "deletion", "replicate_index": r,
                "error": repr(exc), "traceback": traceback.format_exc(),
            })
            print(
                f"[RegDiffusion subtype={subtype} DEL {r+1:02d}/{n_delete}] "
                f"FAIL {exc!r}", flush=True
            )

    reps = pd.DataFrame(replicate_records)
    reps.to_csv(subtype_work / "replicate_status.csv", index=False)
    if errors:
        write_json(errors, subtype_work / "rebuild_errors.json")

    boot_success = int(
        ((reps["replicate_type"] == "bootstrap") & reps["success"]).sum()
    )
    del_success = int(
        ((reps["replicate_type"] == "deletion") & reps["success"]).sum()
    )
    boot_success_rate = boot_success / n_boot
    del_success_rate = del_success / n_delete
    subtype_ok = (
        boot_success_rate >= min_success_rate
        and del_success_rate >= min_success_rate
    )

    long = (
        pd.concat(candidate_records, ignore_index=True)
        if candidate_records else pd.DataFrame()
    )
    if len(long):
        long.to_parquet(subtype_work / "candidate_rebuild_long.parquet", index=False)

    rows = []
    for r in base.itertuples(index=False):
        key = str(r.skeleton_key)
        q = long.loc[long["skeleton_key"] == key].copy() if len(long) else pd.DataFrame()
        qb = q.loc[q["replicate_type"] == "bootstrap"] if len(q) else pd.DataFrame()
        qd = q.loc[q["replicate_type"] == "deletion"] if len(q) else pd.DataFrame()

        boot_support = (
            float(qb["selected_top300"].mean()) if len(qb) else 0.0
        )
        deletion_support = (
            float(qd["selected_top300"].mean()) if len(qd) else 0.0
        )
        selected = q.loc[q["selected_top300"]] if len(q) else pd.DataFrame()
        direction_consistency = (
            float(selected["same_direction_as_base"].mean())
            if len(selected) else 0.0
        )

        all_ranks = (
            pd.to_numeric(q["rebuild_rank"], errors="coerce")
            if len(q) else pd.Series(dtype=float)
        )
        selected_ranks = (
            pd.to_numeric(selected["rebuild_rank"], errors="coerce")
            if len(selected) else pd.Series(dtype=float)
        )

        gene_a = (
            str(r.gene_a) if hasattr(r, "gene_a")
            else str(r.skeleton_key).split("--", 1)[0]
        )
        gene_b = (
            str(r.gene_b) if hasattr(r, "gene_b")
            else str(r.skeleton_key).split("--", 1)[1]
        )

        rows.append({
            "dataset": DATASET,
            "method": "regdiffusion",
            "method_family": "diffusion_grn",
            "subtype": subtype,
            "n_samples": n,
            "small_subtype_flag": bool(n < small_threshold),
            "skeleton_key": key,
            "gene_a": gene_a,
            "gene_b": gene_b,
            "base_source": str(r.source),
            "base_target": str(r.target),
            "base_weight": (
                float(r.weight) if hasattr(r, "weight") else np.nan
            ),
            "base_abs_weight": float(r.abs_weight),
            "candidate_rank": int(r.candidate_rank),
            "native_full_rank": (
                float(r.native_full_rank)
                if hasattr(r, "native_full_rank")
                and pd.notna(r.native_full_rank)
                else np.nan
            ),
            "bootstrap_support": boot_support,
            "deletion_support": deletion_support,
            "direction_consistency": direction_consistency,
            "rebuild_rank_median_all": (
                float(all_ranks.median()) if len(all_ranks) else np.nan
            ),
            "rebuild_rank_iqr_all": (
                float(all_ranks.quantile(0.75) - all_ranks.quantile(0.25))
                if len(all_ranks) else np.nan
            ),
            "rebuild_rank_median_when_selected": (
                float(selected_ranks.median())
                if len(selected_ranks) else np.nan
            ),
            "selected_rebuild_count": int(len(selected)),
            "successful_rebuild_count": int(len(q)),
            "bootstrap_success_rate": float(boot_success_rate),
            "deletion_success_rate": float(del_success_rate),
            "audit_success_rate": float(
                (boot_success + del_success) / (n_boot + n_delete)
            ),
            "biological_sign_interpretation": False,
            "native_status": None,
            "information_condition": "target_expression_only",
            "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
            "data_domain_flag":
                "CONDITIONAL_SYNTHETIC_EXPRESSION_ADAPTATION",
        })

    audited = pd.DataFrame(rows)
    audited["native_status"] = [
        mod.status_for_row(row, subtype_ok)
        for row in audited.itertuples(index=False)
    ]

    audited.to_parquet(
        subtype_work / "audited_edges.parquet", index=False
    )

    meta = {
        "subtype": subtype,
        "n_samples": n,
        "audited_edges": int(len(audited)),
        "bootstrap_success": boot_success,
        "bootstrap_total": n_boot,
        "bootstrap_success_rate": boot_success_rate,
        "deletion_success": del_success,
        "deletion_total": n_delete,
        "deletion_success_rate": del_success_rate,
        "subtype_audit_success_gate_pass": bool(subtype_ok),
        "status_counts": {
            str(k): int(v)
            for k, v in audited["native_status"].value_counts().items()
        },
    }
    write_json(meta, subtype_work / "subtype_summary.json")
    return audited, meta


def run_regdiffusion(args: argparse.Namespace) -> None:
    prepared = args.prepared_dir.resolve()
    out = args.out_dir.resolve()
    method_dir = out / "regdiffusion"
    method_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and three_file_complete(method_dir):
        print("[RegDiffusion SKIP] formal three-file output exists.")
        return

    X, y, _ = read_prepared_inputs(prepared)
    mod = load_module(REGDIFF_RUNNER, "sgt112d_regdiff_formal")

    for name in (
        "N_BOOT", "N_DELETE", "DELETE_FRAC", "MIN_SUCCESS_RATE",
        "SMALL_SUBTYPE_THRESHOLD", "NATIVE_K",
        "import_regdiffusion", "fit_regdiffusion",
        "summarize_rebuild", "status_for_row",
    ):
        required_attr(mod, name)

    repo = args.regdiffusion_repo.resolve()
    if not (repo / "regdiffusion/trainer.py").exists():
        raise FileNotFoundError(repo / "regdiffusion/trainer.py")
    rd = mod.import_regdiffusion(repo)

    start = time.time()
    all_parts = []
    subtype_meta = []

    for subtype in SUBTYPES:
        subtype_final = (
            out / "_work" / "regdiffusion" / f"subtype_{subtype}"
            / "audited_edges.parquet"
        )
        subtype_summary = (
            out / "_work" / "regdiffusion" / f"subtype_{subtype}"
            / "subtype_summary.json"
        )

        if args.resume and subtype_final.exists() and subtype_summary.exists():
            print(f"[RegDiffusion REUSE SUBTYPE] {subtype}", flush=True)
            part = pd.read_parquet(subtype_final)
            meta = json.loads(subtype_summary.read_text(encoding="utf-8"))
        else:
            part, meta = run_regdiff_subtype(
                args=args, mod=mod, rd=rd, expr=X, labels=y, subtype=subtype
            )
        all_parts.append(part)
        subtype_meta.append(meta)

    audited = pd.concat(all_parts, ignore_index=True, sort=False)
    audited = audited.sort_values(
        ["subtype", "candidate_rank", "skeleton_key"],
        kind="mergesort",
    ).reset_index(drop=True)

    audited.to_parquet(method_dir / "audited_edges.parquet", index=False)

    status = (
        audited.groupby(["subtype", "native_status"], dropna=False)
        .size().rename("rows").reset_index()
    )
    lines = [
        "# RegDiffusion — formal DREAM4 SGT Native Audit",
        "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Dataset: `{DATASET}`",
        "- Private truth read: **No**",
        "- Reference Evidence Map read: **No**",
        "- Base candidates: Top-300 skeletons per condition from frozen 1000-step fit helper",
        f"- Bootstrap rebuilds: **{int(mod.N_BOOT)}**",
        f"- 20% deletion rebuilds: **{int(mod.N_DELETE)}**",
        "- Native status: exact script-97 status_for_row rule",
        "",
        "## Status counts",
        "",
        status.to_markdown(index=False),
        "",
    ]
    (method_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utcnow(),
        "dataset": DATASET,
        "method": "regdiffusion",
        "method_family": "diffusion_grn",
        "information_condition": "target_expression_only",
        "data_domain_flag": "CONDITIONAL_SYNTHETIC_EXPRESSION_ADAPTATION",
        "truth_files_read": False,
        "reference_evidence_map_read": False,
        "synthetic_external_evidence_read": False,
        "source_runner": str(REGDIFF_RUNNER),
        "source_runner_sha256": sha256_file(REGDIFF_RUNNER),
        "repo": str(repo),
        "base_seed": int(args.regdiffusion_base_seed),
        "full_fit_seed_policy": "base_seed + subtype*100000",
        "rebuild_seed_policy":
            "exact script-97: sample +1000/+21000, model +11000/+31000 within subtype*100000",
        "native_audit": {
            "native_k": int(mod.NATIVE_K),
            "bootstrap_rebuilds": int(mod.N_BOOT),
            "deletion_rebuilds": int(mod.N_DELETE),
            "deletion_fraction": float(mod.DELETE_FRAC),
            "minimum_success_rate": float(mod.MIN_SUCCESS_RATE),
            "status_function": "script97.status_for_row",
        },
        "subtype_summaries": subtype_meta,
        "rows": int(len(audited)),
        "runtime_sec": time.time() - start,
    }
    write_json(manifest, method_dir / "run_manifest.json")
    print("[PASS] RegDiffusion formal SGT Native Audit complete.", flush=True)


# Validation

def validate(args: argparse.Namespace) -> None:
    prepared = args.prepared_dir.resolve()
    out = args.out_dir.resolve()
    X, y, _ = read_prepared_inputs(prepared)
    genes = {str(g).strip().upper() for g in X.columns}

    paths = {
        "dagma": out / "dagma" / "audited_edges.parquet",
        "grnformer": out / "grnformer" / "audited_edges.parquet",
        "regdiffusion": out / "regdiffusion" / "audited_edges.parquet",
    }

    errors = []
    qc_rows = []

    for method, path in paths.items():
        if not path.exists():
            errors.append(f"Missing {method} audited output: {path}")
            continue
        df = pd.read_parquet(path)
        if "subtype" not in df.columns:
            errors.append(f"{method}: subtype column missing.")
            continue
        if "native_status" not in df.columns:
            errors.append(f"{method}: native_status column missing.")
            continue
        qc_rows.extend(inspect_audited(method, df, genes))

    qc = pd.DataFrame(qc_rows)
    qc_path = out / "formal_native_qc.csv"
    qc.to_csv(qc_path, index=False)

    if len(qc):
        bad = qc.loc[
            (qc["out_of_universe"].fillna(1).astype(float) != 0)
            | (qc["native_status_missing"].fillna(1).astype(float) != 0)
            | (~qc["capacity_pass"].astype(bool))
        ]
        if len(bad):
            errors.append(
                "QC failures: " + bad[
                    ["method", "subtype", "rows", "unique_skeletons",
                     "out_of_universe", "native_status_missing", "capacity_pass"]
                ].to_json(orient="records")
            )

        expected_cells = 3 * 5
        if len(qc) != expected_cells:
            errors.append(
                f"Expected {expected_cells} method×condition QC rows, got {len(qc)}"
            )

    # Explicit method-level truth/reference firewall statement.
    giraffe_status = {
        "method": "giraffe",
        "sgt_eligibility": "N/A",
        "reason": "independent truth-free DREAM4 motif/PPI prior unavailable",
        "treated_as_failure": False,
    }
    write_json(giraffe_status, out / "giraffe_sgt_na.json")

    status = "PASS" if not errors else "FAIL"
    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": utcnow(),
        "stage": "formal_native_validation",
        "status": status,
        "dataset": DATASET,
        "eligible_new_methods": ["dagma", "grnformer", "regdiffusion"],
        "giraffe": giraffe_status,
        "truth_files_read": False,
        "reference_evidence_map_read": False,
        "synthetic_external_evidence_read": False,
        "frozen_policy_v2_applied_in_this_step": False,
        "next_stage_if_pass":
            "Build eligible 9-method SGT Native Registry from historical Base6 + New3.",
        "errors": errors,
        "input_hashes": {
            "expression": sha256_file(
                prepared / "expression_sample_by_gene.csv"
            ),
            "labels": sha256_file(prepared / "labels.csv"),
            "regulators": sha256_file(
                prepared / "all_genes_regulators.txt"
            ),
        },
        "source_hashes": {
            "dagma_runner": sha256_file(DAGMA_RUNNER),
            "dagma_config": sha256_file(DAGMA_CONFIG),
            "grnformer_runner": sha256_file(GRNFORMER_RUNNER),
            "regdiffusion_runner": sha256_file(REGDIFF_RUNNER),
        },
    }
    write_json(manifest, out / "run_manifest.json")

    lines = [
        "# Expanded10-roster Synthetic Truth — New3 Formal Native Audit v1.1",
        "",
        f"- Status: **{status}**",
        f"- Dataset: `{DATASET}`",
        "- Eligible new methods completed: `DAGMA, GRNFormer, RegDiffusion`",
        "- GIRAFFE: **N/A**, not a failed model",
        "- Private truth read: **No**",
        "- Reference Evidence Map read: **No**",
        "- Synthetic external evidence read: **No**",
        "- Frozen Policy-v2 applied here: **No** (later integration stage only)",
        "",
        "## Formal Native QC",
        "",
        qc.to_markdown(index=False) if len(qc) else "No QC rows.",
        "",
    ]
    if errors:
        lines += [
            "## Errors",
            "",
            *[f"- {e}" for e in errors],
            "",
        ]
    else:
        lines += [
            "## Next step",
            "",
            "Build the eligible 9-method SGT Native Registry by combining the "
            "historical Base6 SGT Native outputs with these three frozen New3 outputs. "
            "Private truth remains closed.",
            "",
        ]

    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    if errors:
        raise RuntimeError(
            f"Formal Native validation failed with {len(errors)} issue(s)."
        )


# CLI

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=["preflight", "dagma", "grnformer", "regdiffusion", "validate", "all"],
    )
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--prepared-dir", type=Path, default=PREPARED)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--archive-partial", action="store_true")
    ap.add_argument("--dagma-threads", type=int, default=4)

    ap.add_argument("--grnformer-repo", type=Path, default=None)
    ap.add_argument("--grnformer-checkpoint", type=Path, default=None)
    ap.add_argument("--cuda-visible-devices", default="0")

    ap.add_argument("--regdiffusion-repo", type=Path, default=REGDIFF_REPO)
    ap.add_argument("--regdiffusion-device", default="cuda:0")
    ap.add_argument("--regdiffusion-base-seed", type=int, default=2024)
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if args.dagma_threads < 1:
        raise ValueError("--dagma-threads must be >=1")

    # Validate only explicitly supplied/input paths; do not touch private truth.
    assert_truth_firewall([
        args.prepared_dir.resolve(),
        args.out_dir.resolve(),
        DAGMA_CONFIG,
        DAGMA_RUNNER,
        GRNFORMER_RUNNER,
        REGDIFF_RUNNER,
    ])

    if args.command == "preflight":
        preflight(args)
    elif args.command == "dagma":
        run_dagma(args)
    elif args.command == "grnformer":
        run_grnformer(args)
    elif args.command == "regdiffusion":
        run_regdiffusion(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "all":
        preflight(args)
        run_dagma(args)
        run_grnformer(args)
        run_regdiffusion(args)
        validate(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
