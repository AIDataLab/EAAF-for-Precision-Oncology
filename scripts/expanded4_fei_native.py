#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import resolve_release_path
from typing import Any, Dict, Optional

# The DAGMA worker must limit numerical threads before importing numpy.
if "--method" in sys.argv:
    try:
        _m = sys.argv[sys.argv.index("--method") + 1]
    except Exception:
        _m = None
else:
    _m = None
if _m == "dagma":
    _n = os.environ.get("DAGMA_FEI_THREADS", "4")
    for _k in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    ):
        os.environ[_k] = _n

import numpy as np
import pandas as pd

from fei_common_v1 import (
    ROOT, FEI_ROOT, EXPRESSION, LABELS, EXPANDED10_REGISTRY,
    METHODS4, METHOD_OFFSETS, add_metrics_payload, append_warning,
    canonical_pair, directed_pair, identity_series, load_module,
    parquet_safe, read_expression, read_json, read_labels, run_dir,
    sha256_file, shared_cache_dir, split_skeleton_key, write_json,
)

DAGMA_CONFIG = (
    ROOT / "runs/BRCA_results_expanded_v1/01_dagma_registration_preflight_v1_0/"
    "dagma_formal_config_v1_0.json"
)
GRNFORMER_STEP90 = (
    ROOT / "runs/BRCA_results_expanded_v1/11_grnformer_capacity_smoke_v1_1"
)
GRNFORMER_MANIFEST = (
    ROOT / "runs/BRCA_results_expanded_v1/12_grnformer_native_audit_v1_0/"
    "run_manifest.json"
)
REGDIFFUSION_FULLFIT = (
    ROOT / "runs/BRCA_results_expanded_v1/19_regdiffusion_formal_fullfit_v1_0"
)
GIRAFFE_PRIOR = (
    ROOT / "runs/BRCA_results_expanded_v1/24b_giraffe_prior_firewall_gate_v1_3"
)
GIRAFFE_FORMAL = (
    ROOT / "runs/BRCA_results_expanded_v1/26_giraffe_formal_fullfit_v1_0"
)

GRNFORMER_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/GRNformer')
REGDIFFUSION_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/RegDiffusion')
GIRAFFE_REPO = resolve_release_path('/data/WJR/gesubnet_agent/external/giraffe')


def output_dir(rd: Path, method: str) -> Path:
    p = rd / "01_native_audit" / method
    p.mkdir(parents=True, exist_ok=True)
    return p


def blind_table(rd: Path, method: str) -> pd.DataFrame:
    p = rd / "candidate_tables_blind" / f"{method}.parquet"
    if not p.is_file():
        raise FileNotFoundError(p)
    return pd.read_parquet(p).copy()


def labeled_table(rd: Path, method: str) -> pd.DataFrame:
    p = rd / "candidate_tables_labeled" / f"{method}.parquet"
    if not p.is_file():
        raise FileNotFoundError(p)
    return pd.read_parquet(p).copy()


def save_output(
    table: pd.DataFrame,
    *,
    rd: Path,
    method: str,
    subtype: int,
    ratio: float,
    seed: int,
    mode: str,
    manifest_extra: Optional[Dict[str, Any]] = None,
    notes: Optional[list[str]] = None,
) -> Dict[str, Any]:
    out = output_dir(rd, method)
    table = parquet_safe(table)
    audited = out / "audited_edges.parquet"
    table.to_parquet(audited, index=False)
    table.head(200).to_csv(out / "audited_edges_preview.csv", index=False)

    blind = blind_table(rd, method)
    lab = labeled_table(rd, method)
    aid = identity_series(table, method)
    bid = identity_series(blind, method)
    lid = identity_series(lab, method)

    errors = []
    if len(table) != len(blind):
        errors.append(f"audited rows={len(table)} != blind rows={len(blind)}")
    if aid.duplicated().any():
        errors.append("duplicate audited identities")
    if set(aid) != set(bid):
        errors.append(
            f"audited/blind identity mismatch missing={len(set(bid)-set(aid))} "
            f"extra={len(set(aid)-set(bid))}"
        )
    if "native_status" not in table.columns:
        errors.append("native_status missing")

    injected_set = set(
        lid[lab["is_injected"].astype(bool)].astype(str)
    ) if "is_injected" in lab.columns else set()
    captured = len(set(aid.astype(str)) & injected_set)
    if captured != len(injected_set):
        errors.append(
            f"injected capture={captured}, expected={len(injected_set)}"
        )

    validation = {
        "status": "PASSED" if not errors else "FAILED",
        "protocol_id": "EXPANDED4_FEI_NATIVE_REWRITE_V1_1",
        "method": method,
        "subtype": int(subtype),
        "ratio": float(ratio),
        "seed": int(seed),
        "mode": mode,
        "rows": int(len(table)),
        "blind_rows": int(len(blind)),
        "injected_expected": int(len(injected_set)),
        "injected_captured": int(captured),
        "native_status_distribution": (
            {str(k): int(v) for k, v in table["native_status"].value_counts(dropna=False).items()}
            if "native_status" in table.columns else {}
        ),
        "labels_visible_during_native_audit": False,
        "reference_map_read": False,
        "errors": errors,
    }
    write_json(validation, out / "validation_report.json")

    manifest = {
        "protocol_id": "EXPANDED4_FEI_NATIVE_REWRITE_V1_1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "BRCA",
        "method": method,
        "subtype": int(subtype),
        "ratio_pct": float(ratio),
        "seed": int(seed),
        "mode": mode,
        "candidate_mode": "FORCED_POST_CANDIDATE_REPLACEMENT",
        "injection_labels_hidden_during_audit": True,
        "reference_evidence_map_read": False,
        "interpretation_boundary": (
            "Injected means controlled method-admissible noncandidate perturbation, "
            "not biologically proven false."
        ),
        "audited_edges": str(audited),
        "audited_edges_sha256": sha256_file(audited),
        **(manifest_extra or {}),
    }
    write_json(manifest, out / "run_manifest.json")
    (out / "summary.md").write_text(
        f"# {method} FEI Native Audit\n\n"
        f"- Status: **{validation['status']}**\n"
        f"- Subtype: `{subtype}`\n"
        f"- Ratio: `{ratio}`\n"
        f"- Seed: `{seed}`\n"
        f"- Mode: `{mode}`\n"
        f"- Rows: `{len(table)}`\n"
        "- Injection labels visible during audit: `False`\n"
        "- Reference Map used: `False`\n\n"
        + ("\n".join(f"- {x}" for x in (notes or [])) + "\n" if notes else ""),
        encoding="utf-8",
    )
    if errors:
        raise RuntimeError(f"{method} validation failed: {errors}")
    return validation


# DAGMA

def _dagma_baseline_from_registry(
    registry_path: Path,
    subtype: int,
    genes: list[str],
) -> pd.DataFrame:
    reg = pd.read_parquet(registry_path)
    d = reg[
        reg["method"].astype(str).str.lower().eq("dagma")
        & pd.to_numeric(reg["subtype"], errors="coerce").eq(subtype)
    ].copy()
    if d.empty:
        raise RuntimeError(f"No DAGMA rows for subtype={subtype}")

    gene_set = {str(g).upper() for g in genes}

    if "edge_key" in d.columns and d["edge_key"].astype(str).str.contains("__TO__", regex=False).all():
        parts = d["edge_key"].astype(str).str.split("__TO__", n=1, expand=True)
        regulator = parts[0].str.upper()
        target = parts[1].str.upper()
    else:
        candidates = []
        for a, b in (
            ("regulator", "target"),
            ("source", "target"),
            ("base_source", "base_target"),
            ("gene_a", "gene_b"),
        ):
            if a in d.columns and b in d.columns:
                aa = d[a].astype("string").str.strip().str.upper()
                bb = d[b].astype("string").str.strip().str.upper()
                valid = aa.isin(gene_set) & bb.isin(gene_set) & aa.ne(bb)
                candidates.append((int(valid.sum()), aa, bb, a, b))
        if not candidates:
            raise RuntimeError("Cannot recover DAGMA endpoints.")
        candidates.sort(key=lambda x: x[0], reverse=True)
        n, regulator, target, a, b = candidates[0]
        if n != len(d):
            raise RuntimeError(
                f"DAGMA endpoint recovery incomplete: best={a}/{b} valid={n}/{len(d)}"
            )

    score = None
    score_source = None
    for c in ("base_edge_score", "dagma_weight", "weight", "score"):
        if c in d.columns:
            x = pd.to_numeric(d[c], errors="coerce")
            if x.notna().all():
                score = x.astype(float).to_numpy()
                score_source = c
                break
    if score is None:
        raise RuntimeError("Cannot recover frozen DAGMA baseline weights.")

    base = pd.DataFrame({
        "regulator": regulator.astype(str),
        "target": target.astype(str),
        "base_edge_score": score,
    })
    base["edge_key"] = base["regulator"] + "__TO__" + base["target"]
    base["_identity"] = base["edge_key"]
    if base["_identity"].duplicated().any():
        raise RuntimeError("Duplicate DAGMA baseline directed edge.")
    rank = pd.to_numeric(d.get("candidate_rank"), errors="coerce")
    if rank is not None and rank.notna().all() and rank.nunique() == len(rank):
        base["candidate_rank"] = rank.astype(int).to_numpy()
    else:
        base = base.sort_values(
            ["base_edge_score", "regulator", "target"],
            key=lambda s: s.abs() if s.name == "base_edge_score" else s,
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        base["candidate_rank"] = np.arange(1, len(base)+1)
    base["score_source"] = score_source
    return base.reset_index(drop=True)


def _apply_dagma_formal_config(cfg_obj, frozen: Dict[str, Any]):
    model = frozen["model"]
    audit = frozen["formal_native_audit"]
    for k in (
        "lambda1", "w_threshold", "T", "mu_init", "mu_factor",
        "warm_iter", "max_iter", "lr", "checkpoint", "variance_tol",
    ):
        if hasattr(cfg_obj, k):
            setattr(cfg_obj, k, model[k])
    for k in ("min_success_rate", "small_subtype_threshold"):
        if hasattr(cfg_obj, k):
            setattr(cfg_obj, k, audit[k])
    cfg_obj.validate()
    return cfg_obj


def _fit_cache_key(expression: pd.DataFrame, cfg) -> str:
    arr = np.ascontiguousarray(expression.to_numpy(dtype=np.float64))
    h = hashlib.sha256()
    h.update(arr.tobytes())
    h.update("\0".join(map(str, expression.columns)).encode())
    cfg_payload = {
        k: getattr(cfg, k)
        for k in (
            "lambda1", "w_threshold", "T", "mu_init", "mu_factor",
            "warm_iter", "max_iter", "lr", "checkpoint", "variance_tol",
        )
        if hasattr(cfg, k)
    }
    h.update(json.dumps(cfg_payload, sort_keys=True, default=str).encode())
    return h.hexdigest()


def run_dagma(args, rd: Path, subtype: int, ratio: float, seed: int, mode: str):
    if str(args.root) not in sys.path:
        sys.path.insert(0, str(args.root))
    import adapters.dagma as dagma_module
    from adapters.base import AuditContext, NetworkArtifact
    from adapters.dagma import DAGMANativeAuditAdapter, DAGMANativeAuditConfig

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv)
    X = expr.loc[labels.to_numpy() == subtype].reset_index(drop=True)
    genes = list(X.columns.astype(str))
    idx = {g.upper(): i for i, g in enumerate(genes)}

    base = _dagma_baseline_from_registry(args.expanded10_registry, subtype, genes)
    W = np.zeros((len(genes), len(genes)), dtype=float)
    for r in base.itertuples(index=False):
        W[idx[str(r.regulator).upper()], idx[str(r.target).upper()]] = float(r.base_edge_score)

    blind = blind_table(rd, "dagma")
    if {"regulator", "target"}.issubset(blind.columns):
        candidates = blind[["regulator", "target", "candidate_rank"]].copy()
    else:
        candidates = blind[["gene_a", "gene_b", "candidate_rank"]].rename(
            columns={"gene_a": "regulator", "gene_b": "target"}
        )

    frozen = read_json(args.dagma_config)
    cfg = _apply_dagma_formal_config(DAGMANativeAuditConfig(), frozen)
    adapter = DAGMANativeAuditAdapter(cfg)

    audit = frozen["formal_native_audit"]
    n_boot = min(2, int(audit["bootstrap_repeats"])) if mode == "smoke" else int(audit["bootstrap_repeats"])
    n_del = min(2, int(audit["delete_repeats"])) if mode == "smoke" else int(audit["delete_repeats"])
    delete_fraction = float(audit["delete_fraction"])

    cache = shared_cache_dir(args.fei_root, "dagma", seed, subtype, mode)
    cache.mkdir(parents=True, exist_ok=True)
    # adapter writes diagnostics here
    (cache / f"subtype_{subtype}" / "dagma").mkdir(parents=True, exist_ok=True)

    context = AuditContext(
        run_id=rd.name,
        dataset="BRCA",
        subtype=subtype,
        output_dir=output_dir(rd, "dagma"),
        cache_dir=cache,
        random_seed=int(seed) + subtype * 10007 + METHOD_OFFSETS["dagma"],
        bootstrap_repeats=n_boot,
        delete_repeats=n_del,
        delete_fraction=delete_fraction,
        extra_config={
            "false_edge_injection": True,
            "labels_hidden": True,
            "dagma_formal_config": str(args.dagma_config),
            "mode": mode,
        },
    )
    artifact = NetworkArtifact(
        method="dagma",
        subtype=subtype,
        candidate_edges=base,
        network_object={
            "W": W,
            "genes": genes,
            "baseline_fit_metadata": {
                "acyclicity_verified": True,
                "source": "frozen_expanded10_native_registry",
            },
        },
        metadata={"n_samples": len(X), "n_genes": len(genes)},
    )

    # Per-reconstruction deterministic cache keyed by the actual sampled matrix.
    original_fit = dagma_module._fit_dagma_matrix
    fit_dir = cache / "fit_cache"
    fit_dir.mkdir(parents=True, exist_ok=True)

    def cached_fit(expression_arg, config_arg):
        key = _fit_cache_key(expression_arg, config_arg)
        npy = fit_dir / f"{key}.npy"
        js = fit_dir / f"{key}.json"
        if npy.is_file() and js.is_file():
            return np.load(npy), read_json(js)
        t0 = time.perf_counter()
        result = original_fit(expression_arg, config_arg)
        Wrep, meta = result
        np.save(npy, np.asarray(Wrep, dtype=float))
        payload = dict(meta) if isinstance(meta, dict) else {"legacy_metadata": str(meta)}
        payload["fei_cache_runtime_sec"] = time.perf_counter() - t0
        write_json(payload, js)
        return Wrep, meta

    dagma_module._fit_dagma_matrix = cached_fit
    try:
        adapter.validate_inputs(X, labels=None, context=context)
        audited = adapter.audit_candidates(X, artifact, candidates, context)
    finally:
        dagma_module._fit_dagma_matrix = original_fit

    # Baseline-absent compatibility correction, independent of FEI labels.
    base_zero = pd.to_numeric(audited["base_edge_score"], errors="coerce").fillna(0.0).eq(0.0)
    for c in ("score_stability", "rank_stability", "sign_direction_consistency"):
        if c in audited.columns:
            audited.loc[base_zero, c] = np.nan
    if "native_score" in audited.columns:
        audited.loc[base_zero, "native_score"] = np.nan
    audited.loc[base_zero, "native_status"] = "INSUFFICIENT_EVIDENCE"
    if "warning_codes" not in audited.columns:
        audited["warning_codes"] = ""
    audited.loc[base_zero, "warning_codes"] = audited.loc[base_zero, "warning_codes"].map(
        lambda x: append_warning(x, "BASELINE_ABSENT_FORCED_CANDIDATE")
    )
    if "method_specific_metrics" in audited.columns:
        audited["method_specific_metrics"] = audited["method_specific_metrics"].map(
            lambda x: add_metrics_payload(
                x,
                {
                    "false_edge_injection_candidate_mode": "FORCED_POST_CANDIDATE_REPLACEMENT",
                    "baseline_absent_semantics": (
                        "base_weight_zero_has_no_defined_baseline_sign_or_rank; "
                        "undefined metrics set NaN and status insufficient"
                    ),
                },
            )
        )

    return save_output(
        audited, rd=rd, method="dagma", subtype=subtype, ratio=ratio,
        seed=seed, mode=mode,
        manifest_extra={
            "dagma_formal_config": str(args.dagma_config),
            "dagma_formal_config_sha256": sha256_file(args.dagma_config),
            "bootstrap_repeats": n_boot,
            "delete_repeats": n_del,
            "delete_fraction": delete_fraction,
            "fit_cache": str(fit_dir),
            "dagma_threads": os.environ.get("DAGMA_FEI_THREADS", "4"),
        },
        notes=[
            "Formal Step75 model/audit parameters reused.",
            "Per-reconstruction cache is keyed by sampled expression matrix + formal config.",
            "Baseline-absent forced edges use explicit undefined sign/rank semantics.",
        ],
    )


# GRNFormer

def _resolve_grnformer_assets(args):
    m = read_json(args.grnformer_manifest)
    inputs = m.get("inputs", {})
    repo_candidates = [
        Path(inputs["grnformer_repo"]) if inputs.get("grnformer_repo") else None,
        args.grnformer_repo,
    ]
    repo = next((p.resolve() for p in repo_candidates if p and p.is_dir()), None)
    if repo is None:
        raise FileNotFoundError("GRNFormer repo could not be resolved.")
    ckpt_candidates = [
        Path(inputs["checkpoint"]) if inputs.get("checkpoint") else None,
        repo / "Trainings/GRNFormer_epoch=26_valid_loss=0.645546.ckpt",
    ]
    ckpt = next((p.resolve() for p in ckpt_candidates if p and p.is_file()), None)
    if ckpt is None:
        raise FileNotFoundError("GRNFormer checkpoint could not be resolved.")
    tf_candidates = [
        Path(inputs["tf_file"]) if inputs.get("tf_file") else None,
        repo / "reference/human-tfs.csv",
    ]
    tf = next((p.resolve() for p in tf_candidates if p and p.is_file()), None)
    if tf is None:
        raise FileNotFoundError("GRNFormer TF file could not be resolved.")
    return repo, ckpt, tf


def run_grnformer(args, rd: Path, subtype: int, ratio: float, seed: int, mode: str):
    root = args.root.resolve()
    for p in (root, root / "adapters", root / "bridge"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import grnformer_native
    runner_path = root / "scripts/grnformer_native_audit.py"
    runner = load_module(runner_path, "fei_rewrite_grnformer_runner")

    blind = blind_table(rd, "grnformer")
    if "skeleton_key" not in blind.columns:
        blind["skeleton_key"] = [
            "--".join(sorted((str(a), str(b))))
            for a, b in zip(blind["gene_a"], blind["gene_b"])
        ]
    keys = blind["skeleton_key"].astype(str).tolist()
    slots = dict(zip(
        blind["skeleton_key"].astype(str),
        pd.to_numeric(blind["candidate_rank"], errors="raise").astype(int),
    ))

    original_extract = grnformer_native.GRNFormerAdapter.extract_candidates

    def forced_extract(self, artifact, top_n_skeletons):
        sk = artifact["skeletons"].copy()
        lookup = sk.set_index("skeleton_key", drop=False)
        missing = [k for k in keys if k not in lookup.index]
        if missing:
            # delimiter-independent fallback
            keymap = {
                canonical_pair(*split_skeleton_key(k)): k
                for k in lookup.index.astype(str)
            }
            resolved = []
            for k in keys:
                ck = canonical_pair(*split_skeleton_key(k))
                if ck not in keymap:
                    raise RuntimeError(
                        f"GRNFormer forced candidate absent from scored universe: {k}"
                    )
                resolved.append(keymap[ck])
        else:
            resolved = keys
        selected = lookup.loc[resolved].copy()
        if isinstance(selected, pd.Series):
            selected = selected.to_frame().T

        # lookup was created with set_index("skeleton_key", drop=False), so
        # skeleton_key exists both as the index level and as a normal column.
        # Reset the index before any sort/group operation to avoid pandas'
        # "both an index level and a column label" ambiguity.
        selected = selected.reset_index(drop=True)

        selected["candidate_rank"] = [
            slots[k] for k in keys
        ]
        selected["forced_candidate_slot"] = selected["candidate_rank"]
        selected["false_edge_injection_candidate_mode"] = "FORCED_POST_CANDIDATE_REPLACEMENT"
        selected = selected.sort_values(
            ["candidate_rank", "skeleton_key"], kind="mergesort"
        ).reset_index(drop=True)
        boundary = float(
            sk.sort_values(
                ["skeleton_score", "skeleton_key"],
                ascending=[False, True], kind="mergesort",
            ).iloc[int(top_n_skeletons)-1]["skeleton_score"]
        )
        selected["audit_candidate_target_n"] = int(top_n_skeletons)
        selected["audit_boundary_score"] = boundary
        selected["boundary_ties_inclusive"] = False
        return selected, boundary

    grnformer_native.GRNFormerAdapter.extract_candidates = forced_extract
    repo, ckpt, tf = _resolve_grnformer_assets(args)
    n_boot, n_del = (2, 2) if mode == "smoke" else (30, 20)

    work = shared_cache_dir(args.fei_root, "grnformer", seed, subtype, mode)
    publish = work / f"publish_ratio{ratio}"
    if publish.exists():
        shutil.rmtree(publish)
    publish.mkdir(parents=True, exist_ok=True)

    argv = [
        str(runner_path),
        "--root", str(root),
        "--grnformer_repo", str(repo),
        "--expression_csv", str(args.expression_csv),
        "--labels_csv", str(args.labels_csv),
        "--tf_file", str(tf),
        "--checkpoint", str(ckpt),
        "--step90_dir", str(args.grnformer_step90),
        "--subtypes", str(subtype),
        "--audit_top_n", "300",
        "--benchmark_k", "30",
        "--n_bootstrap", str(n_boot),
        "--n_deletion", str(n_del),
        "--base_seed", str(seed),
        "--cuda_visible_devices", str(args.cuda_index),
        "--work_dir", str(work),
        "--publish_dir", str(publish),
    ]
    old = sys.argv[:]
    try:
        sys.argv = argv
        runner.main()
    finally:
        sys.argv = old
        grnformer_native.GRNFormerAdapter.extract_candidates = original_extract

    audited_path = publish / "audited_edges.parquet"
    if not audited_path.is_file():
        raise FileNotFoundError(audited_path)
    audited = pd.read_parquet(audited_path)
    if "method_specific_metrics" in audited.columns:
        audited["method_specific_metrics"] = audited["method_specific_metrics"].map(
            lambda x: add_metrics_payload(
                x, {
                    "false_edge_injection_candidate_mode": "FORCED_POST_CANDIDATE_REPLACEMENT",
                    "injection_label_hidden_during_audit": True,
                }
            )
        )

    return save_output(
        audited, rd=rd, method="grnformer", subtype=subtype, ratio=ratio,
        seed=seed, mode=mode,
        manifest_extra={
            "formal_manifest": str(args.grnformer_manifest),
            "formal_manifest_sha256": sha256_file(args.grnformer_manifest),
            "repo": str(repo), "checkpoint": str(ckpt), "tf_file": str(tf),
            "step90_dir": str(args.grnformer_step90),
            "work_cache": str(work),
            "bootstrap_repeats": n_boot, "deletion_repeats": n_del,
        },
        notes=[
            "Formal Step90 full-fit scores are reused.",
            "Bootstrap/deletion artifacts are shared across ratios for fixed seed/subtype/mode.",
            "Forced candidates preserve the replacement slot but retain their own GRNFormer score.",
        ],
    )


# RegDiffusion

def _required(mod, name):
    if not hasattr(mod, name):
        raise AttributeError(f"{mod.__name__} missing {name}")
    return getattr(mod, name)


def run_regdiffusion(args, rd: Path, subtype: int, ratio: float, seed: int, mode: str):
    mod = load_module(
        args.root / "scripts/regdiffusion_native_audit.py",
        "fei_rewrite_regdiffusion_runner",
    )
    expr = mod.read_expression(args.expression_csv)
    labels = mod.read_labels(args.labels_csv)
    genes = expr.columns.to_numpy(dtype=str)
    X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
    n = len(X)
    base = blind_table(rd, "regdiffusion")

    formal_boot = int(_required(mod, "N_BOOT"))
    formal_del = int(_required(mod, "N_DELETE"))
    n_boot = min(2, formal_boot) if mode == "smoke" else formal_boot
    n_del = min(2, formal_del) if mode == "smoke" else formal_del
    delete_frac = float(_required(mod, "DELETE_FRAC"))
    min_success = float(_required(mod, "MIN_SUCCESS_RATE"))
    small_thr = int(_required(mod, "SMALL_SUBTYPE_THRESHOLD"))
    rdmod = mod.import_regdiffusion(args.regdiffusion_repo)

    cache = shared_cache_dir(args.fei_root, "regdiffusion", seed, subtype, mode)
    cache.mkdir(parents=True, exist_ok=True)
    recs, candidate_records, errors = [], [], []

    def one(rep_type, r, Xr, sample_seed, model_seed, cp):
        t0 = time.perf_counter()
        try:
            if cp.is_file():
                sk = pd.read_parquet(cp)
                reused = True
            else:
                _, sk = mod.fit_regdiffusion(
                    rdmod, Xr, genes, args.device, model_seed
                )
                cp.parent.mkdir(parents=True, exist_ok=True)
                sk.to_parquet(cp, index=False)
                reused = False
            rec, meta = mod.summarize_rebuild(
                base, sk, rep_type, r, model_seed
            )
            candidate_records.append(rec)
            recs.append({
                **meta, "sample_seed": sample_seed,
                "runtime_sec": time.perf_counter()-t0,
                "success": True, "cache_reused": reused, "error": None,
            })
            print(f"[RegDiffusion {rep_type}] {r+1} OK reused={reused}", flush=True)
        except Exception as exc:
            recs.append({
                "replicate_type": rep_type, "replicate_index": r,
                "model_seed": model_seed, "sample_seed": sample_seed,
                "runtime_sec": time.perf_counter()-t0,
                "success": False, "cache_reused": False, "error": repr(exc),
            })
            errors.append({
                "phase": rep_type, "replicate": r,
                "error": repr(exc), "traceback": traceback.format_exc(),
            })

    for r in range(n_boot):
        sample_seed = seed + subtype*100000 + 1000 + r
        model_seed = seed + subtype*100000 + 11000 + r
        rng = np.random.default_rng(sample_seed)
        one(
            "bootstrap", r, X[rng.integers(0, n, size=n)],
            sample_seed, model_seed, cache/"bootstrap"/f"b{r:03d}.parquet",
        )

    n_remove = max(1, int(round(n*delete_frac)))
    for r in range(n_del):
        sample_seed = seed + subtype*100000 + 21000 + r
        model_seed = seed + subtype*100000 + 31000 + r
        rng = np.random.default_rng(sample_seed)
        remove = rng.choice(n, size=n_remove, replace=False)
        keep = np.ones(n, dtype=bool); keep[remove] = False
        one(
            "deletion", r, X[keep],
            sample_seed, model_seed, cache/"deletion"/f"d{r:03d}.parquet",
        )

    reps = pd.DataFrame(recs)
    boot_success = int(((reps["replicate_type"]=="bootstrap") & reps["success"]).sum())
    del_success = int(((reps["replicate_type"]=="deletion") & reps["success"]).sum())
    boot_rate = boot_success/n_boot if n_boot else 1.0
    del_rate = del_success/n_del if n_del else 1.0
    subtype_ok = boot_rate >= min_success and del_rate >= min_success
    long = pd.concat(candidate_records, ignore_index=True) if candidate_records else pd.DataFrame()

    rows = []
    for r in base.itertuples(index=False):
        key = str(r.skeleton_key)
        q = long.loc[long["skeleton_key"] == key].copy() if not long.empty else pd.DataFrame()
        qb = q.loc[q["replicate_type"]=="bootstrap"] if not q.empty else q
        qd = q.loc[q["replicate_type"]=="deletion"] if not q.empty else q
        boot = float(qb["selected_top300"].mean()) if len(qb) else 0.0
        dele = float(qd["selected_top300"].mean()) if len(qd) else 0.0
        selected = q.loc[q["selected_top300"]] if len(q) else q
        dirc = float(selected["same_direction_as_base"].mean()) if len(selected) else 0.0
        ranks = pd.to_numeric(q["rebuild_rank"], errors="coerce") if len(q) else pd.Series(dtype=float)
        selr = pd.to_numeric(selected["rebuild_rank"], errors="coerce") if len(selected) else pd.Series(dtype=float)
        gene_a = str(getattr(r, "gene_a", split_skeleton_key(key)[0]))
        gene_b = str(getattr(r, "gene_b", split_skeleton_key(key)[1]))
        rows.append({
            "method": "regdiffusion",
            "method_family": "diffusion_grn",
            "subtype": subtype,
            "n_samples": n,
            "small_subtype_flag": bool(n < small_thr),
            "skeleton_key": key,
            "gene_a": gene_a, "gene_b": gene_b,
            "base_source": str(r.source), "base_target": str(r.target),
            "base_weight": float(r.weight) if hasattr(r, "weight") else np.nan,
            "base_abs_weight": float(r.abs_weight),
            "candidate_rank": int(r.candidate_rank),
            "native_full_rank": float(r.native_full_rank) if hasattr(r, "native_full_rank") and pd.notna(r.native_full_rank) else np.nan,
            "bootstrap_support": boot,
            "deletion_support": dele,
            "direction_consistency": dirc,
            "rebuild_rank_median_all": float(ranks.median()) if len(ranks) else np.nan,
            "rebuild_rank_iqr_all": float(ranks.quantile(.75)-ranks.quantile(.25)) if len(ranks) else np.nan,
            "rebuild_rank_median_when_selected": float(selr.median()) if len(selr) else np.nan,
            "selected_rebuild_count": int(len(selected)),
            "successful_rebuild_count": int(len(q)),
            "bootstrap_success_rate": boot_rate,
            "deletion_success_rate": del_rate,
            "audit_success_rate": (boot_success+del_success)/(n_boot+n_del),
            "biological_sign_interpretation": False,
            "native_status": None,
            "warning_codes": "",
        })
    audited = pd.DataFrame(rows)
    audited["native_status"] = [
        mod.status_for_row(r, subtype_ok)
        for r in audited.itertuples(index=False)
    ]
    return save_output(
        audited, rd=rd, method="regdiffusion", subtype=subtype, ratio=ratio,
        seed=seed, mode=mode,
        manifest_extra={
            "repo": str(args.regdiffusion_repo),
            "formal_fullfit_dir": str(args.regdiffusion_fullfit),
            "shared_rebuild_cache": str(cache),
            "bootstrap_repeats": n_boot, "deletion_repeats": n_del,
            "delete_fraction": delete_frac,
            "rebuild_errors": errors,
        },
        notes=[
            "Formal 1000-step model implementation is reused through Step97 helpers.",
            "Rebuilds are cached across ratios for fixed seed/subtype/mode.",
        ],
    )


# GIRAFFE

def run_giraffe(args, rd: Path, subtype: int, ratio: float, seed: int, mode: str):
    mod = load_module(
        args.root / "scripts/giraffe_native_audit.py",
        "fei_rewrite_giraffe_runner",
    )
    if str(args.giraffe_repo.resolve()) not in sys.path:
        sys.path.insert(0, str(args.giraffe_repo.resolve()))
    from giraffe import Giraffe

    expr = mod.read_expression(args.expression_csv)
    labels = mod.read_labels(args.labels_csv)
    motif_df = mod.read_matrix(args.giraffe_prior / "giraffe_brca102_motif_prior.csv")
    ppi_df = mod.read_matrix(args.giraffe_prior / "giraffe_brca102_ppi_prior.csv")
    genes = list(expr.columns)
    motif_df = motif_df.loc[genes]
    tfs = list(motif_df.columns)
    ppi_df = ppi_df.loc[tfs, tfs]
    motif = motif_df.to_numpy(float)
    ppi = ppi_df.to_numpy(float)
    X = expr.loc[labels == subtype, genes].to_numpy(float).T
    n = X.shape[1]

    base = mod.normalize_formal_topk_schema(blind_table(rd, "giraffe"), subtype)
    formal_boot = int(_required(mod, "BOOTSTRAP_REPEATS"))
    formal_del = int(_required(mod, "DELETE_REPEATS"))
    n_boot = min(2, formal_boot) if mode == "smoke" else formal_boot
    n_del = min(2, formal_del) if mode == "smoke" else formal_del
    delete_fraction = float(_required(mod, "DELETE_FRACTION"))
    min_success = float(_required(mod, "MIN_SUCCESS_RATE"))
    small_thr = int(_required(mod, "SMALL_SUBTYPE_THRESHOLD"))
    cache = shared_cache_dir(args.fei_root, "giraffe", seed, subtype, mode)

    boot_records, del_records = [], []
    boot_fail = del_fail = 0

    for b in range(n_boot):
        sample_seed = seed + subtype*100000 + b
        rng = np.random.default_rng(sample_seed)
        ix = rng.integers(0, n, size=n)
        model_seed = seed + 1000000 + subtype*10000 + b
        cp = cache/"bootstrap"/f"b{b:03d}.parquet"
        try:
            if cp.is_file():
                t = pd.read_parquet(cp); reused=True
            else:
                R, _ = mod.fit_giraffe(Giraffe, X[:, ix], motif.copy(), ppi.copy(), model_seed)
                t = mod.skeleton_table(R, genes, tfs, motif)
                cp.parent.mkdir(parents=True, exist_ok=True); t.to_parquet(cp, index=False); reused=False
            boot_records.append(mod.rebuild_record(t))
            print(f"[GIRAFFE BOOT] {b+1}/{n_boot} reused={reused}", flush=True)
        except Exception as exc:
            boot_fail += 1
            print(f"[GIRAFFE BOOT FAIL] {b}: {exc}", flush=True)

    keep_n = max(2, int(round(n*(1-delete_fraction))))
    for d in range(n_del):
        sample_seed = seed + 200000 + subtype*100000 + d
        rng = np.random.default_rng(sample_seed)
        ix = np.sort(rng.choice(n, size=keep_n, replace=False))
        model_seed = seed + 2000000 + subtype*10000 + d
        cp = cache/"deletion"/f"d{d:03d}.parquet"
        try:
            if cp.is_file():
                t = pd.read_parquet(cp); reused=True
            else:
                R, _ = mod.fit_giraffe(Giraffe, X[:, ix], motif.copy(), ppi.copy(), model_seed)
                t = mod.skeleton_table(R, genes, tfs, motif)
                cp.parent.mkdir(parents=True, exist_ok=True); t.to_parquet(cp, index=False); reused=False
            del_records.append(mod.rebuild_record(t))
            print(f"[GIRAFFE DEL] {d+1}/{n_del} reused={reused}", flush=True)
        except Exception as exc:
            del_fail += 1
            print(f"[GIRAFFE DEL FAIL] {d}: {exc}", flush=True)

    boot_rate = len(boot_records)/n_boot if n_boot else 1.0
    del_rate = len(del_records)/n_del if n_del else 1.0
    subtype_ok = boot_rate >= min_success and del_rate >= min_success

    rows = []
    for r in base.itertuples(index=False):
        key = str(r.skeleton_key)
        base_source, base_target = str(r.source), str(r.target)
        base_sign, base_weight = int(r.sign), float(r.weight)
        base_abs = abs(base_weight)
        direct_prior = bool(r.direct_motif_prior_support)
        boot_top, del_top, dir_same, sign_same, ratios, ranks = [], [], [], [], [], []
        for rec in boot_records + del_records:
            rr = rec.get(key)
            if rr is None:
                continue
            dir_same.append(int(rr["source"]==base_source and rr["target"]==base_target))
            sign_same.append(int(rr["sign"]==base_sign))
            if base_abs > 1e-12:
                ratios.append(rr["abs_weight"]/base_abs)
            ranks.append(rr["rank"])
        for rec in boot_records:
            rr=rec.get(key); boot_top.append(int(rr is not None and rr["in_topk"]))
        for rec in del_records:
            rr=rec.get(key); del_top.append(int(rr is not None and rr["in_topk"]))
        boot = mod.safe_mean(boot_top)
        dele = mod.safe_mean(del_top)
        dirc = mod.safe_mean(dir_same)
        signc = mod.safe_mean(sign_same)
        status = mod.classify_native(boot, dele, signc, dirc, subtype_ok)
        rows.append({
            "method": "giraffe",
            "method_family": "biologically_informed_matrix_factorization",
            "subtype": subtype, "n_samples": n,
            "small_subtype": bool(n < small_thr),
            "gene_a": str(r.gene_a), "gene_b": str(r.gene_b),
            "source": base_source, "target": base_target,
            "skeleton_key": key, "candidate_rank": int(r.candidate_rank),
            "native_full_rank": float(r.native_full_rank) if hasattr(r, "native_full_rank") and pd.notna(r.native_full_rank) else np.nan,
            "base_edge_score": base_abs, "base_weight": base_weight,
            "base_sign": base_sign, "direct_motif_prior_support": direct_prior,
            "bootstrap_support": boot, "sample_deletion_support": dele,
            "direction_consistency": dirc, "sign_consistency": signc,
            "rebuild_abs_weight_ratio_median": mod.safe_median(ratios),
            "rebuild_rank_median": mod.safe_median(ranks),
            "bootstrap_success_rate": boot_rate, "deletion_success_rate": del_rate,
            "necessity_score": np.nan, "edge_sufficiency_score": np.nan,
            "necessity_evidence_status": "NOT_APPLICABLE_METHOD_SPECIFIC",
            "native_evidence_mode": "EXTERNAL_PRIOR_CONDITIONED_SAMPLE_STABILITY",
            "native_status": status,
            "warning_codes": mod.warning_flags(boot, signc, direct_prior),
            "information_condition": "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
            "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
            "graph_context_family_vote_eligibility": "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
        })
    audited = pd.DataFrame(rows)
    return save_output(
        audited, rd=rd, method="giraffe", subtype=subtype, ratio=ratio,
        seed=seed, mode=mode,
        manifest_extra={
            "repo": str(args.giraffe_repo), "prior_dir": str(args.giraffe_prior),
            "formal_dir": str(args.giraffe_formal),
            "shared_rebuild_cache": str(cache),
            "bootstrap_repeats": n_boot, "deletion_repeats": n_del,
            "deletion_fraction": delete_fraction,
            "bootstrap_failures": boot_fail, "deletion_failures": del_fail,
        },
        notes=[
            "Formal GIRAFFE prior and model helpers are reused.",
            "GIRAFFE remains explicitly external-prior-conditioned.",
            "Rebuilds are cached across ratios for fixed seed/subtype/mode.",
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS4, required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--subtype", type=int, required=True)
    ap.add_argument("--mode", choices=["smoke", "formal"], default="formal")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    ap.add_argument("--expression-csv", type=Path, default=EXPRESSION)
    ap.add_argument("--labels-csv", type=Path, default=LABELS)
    ap.add_argument("--expanded10-registry", type=Path, default=EXPANDED10_REGISTRY)
    ap.add_argument("--dagma-config", type=Path, default=DAGMA_CONFIG)
    ap.add_argument("--grnformer-step90", type=Path, default=GRNFORMER_STEP90)
    ap.add_argument("--grnformer-manifest", type=Path, default=GRNFORMER_MANIFEST)
    ap.add_argument("--grnformer-repo", type=Path, default=GRNFORMER_REPO)
    ap.add_argument("--regdiffusion-fullfit", type=Path, default=REGDIFFUSION_FULLFIT)
    ap.add_argument("--regdiffusion-repo", type=Path, default=REGDIFFUSION_REPO)
    ap.add_argument("--giraffe-prior", type=Path, default=GIRAFFE_PRIOR)
    ap.add_argument("--giraffe-formal", type=Path, default=GIRAFFE_FORMAL)
    ap.add_argument("--giraffe-repo", type=Path, default=GIRAFFE_REPO)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cuda-index", default="0")
    args = ap.parse_args()

    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, v.resolve())

    rd = run_dir(args.fei_root, args.ratio, args.seed, args.subtype)
    if not rd.is_dir():
        raise FileNotFoundError(rd)

    print("="*100)
    print(
        f"[RUN] method={args.method} mode={args.mode} ratio={args.ratio} "
        f"seed={args.seed} subtype={args.subtype}"
    )
    print(f"[DIR] {rd}")
    print("="*100)

    if args.method == "dagma":
        run_dagma(args, rd, args.subtype, args.ratio, args.seed, args.mode)
    elif args.method == "grnformer":
        run_grnformer(args, rd, args.subtype, args.ratio, args.seed, args.mode)
    elif args.method == "regdiffusion":
        run_regdiffusion(args, rd, args.subtype, args.ratio, args.seed, args.mode)
    elif args.method == "giraffe":
        run_giraffe(args, rd, args.subtype, args.ratio, args.seed, args.mode)

if __name__ == "__main__":
    main()
