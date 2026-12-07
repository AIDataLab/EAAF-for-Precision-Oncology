#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic multi-cancer RegDiffusion Native Audit shim v1.1.

Reuses the frozen scientific functions/constants from Step97 v1.0 and removes only
BRCA-specific dataset-shape and fixed-subtype assumptions.  It preserves the
rebuild protocol, Top-300 skeleton selection, direction-consistency semantics,
and native reliability thresholds from the legacy runner.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SHIM_ID = "regdiffusion-native-generic-shim-1.1"
PROTOCOL_ID = "REGDIFFUSION_NATIVE_AUDIT_GENERIC_V1_1"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import legacy RegDiffusion runner: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Expression table is empty: {path}")
    first = str(df.columns[0])
    if first.lower() in {"sample_id", "sample", "id", "index", "unnamed: 0"}:
        df = df.set_index(df.columns[0])
    else:
        probe = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        if probe.isna().any():
            df = df.set_index(df.columns[0])
    df.columns = [str(c).strip().upper() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("Duplicate gene columns after upper-casing.")
    df = df.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Expression contains non-finite values.")
    return df


def read_labels(path: Path, n_expected: int) -> np.ndarray:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Labels table is empty: {path}")
    candidates = [c for c in df.columns if str(c).lower() in {"subtype", "label", "cluster", "class"}]
    if candidates:
        s = df[candidates[0]]
    elif df.shape[1] >= 2 and str(df.columns[0]).lower() in {"sample_id", "sample", "id", "index", "unnamed: 0"}:
        s = df.iloc[:, 1]
    else:
        s = df.iloc[:, -1]
    labels = pd.to_numeric(s, errors="raise").astype(int).to_numpy()
    if len(labels) != n_expected:
        raise ValueError(f"Expression/labels row mismatch: {n_expected} != {len(labels)}")
    return labels


def parse_subtypes(values: list[str] | None, labels: np.ndarray) -> list[int]:
    observed = sorted(np.unique(labels).astype(int).tolist())
    if not values:
        return observed
    requested = [int(x) for x in values]
    missing = sorted(set(requested) - set(observed))
    if missing:
        raise ValueError(f"Requested subtypes absent from labels: {missing}; observed={observed}")
    return requested


def req(module, name: str):
    if not hasattr(module, name):
        raise AttributeError(f"Legacy Step97 runner lacks required symbol: {name}")
    return getattr(module, name)


def main() -> None:
    ap = argparse.ArgumentParser("Generic multi-cancer RegDiffusion Native Audit; frozen Step97 protocol.")
    ap.add_argument("--legacy_runner", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--expression_csv", type=Path, required=True)
    ap.add_argument("--labels_csv", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subtypes", nargs="*", default=None)
    ap.add_argument("--fullfit_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base_seed", type=int, default=2024)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    legacy_path = args.legacy_runner.resolve()
    legacy = load_module(legacy_path, "_regdiffusion_step97_legacy")

    # Scientific functions/constants are inherited from the frozen Step97 runner.
    fit_regdiffusion = req(legacy, "fit_regdiffusion")
    load_base_candidates = req(legacy, "load_base_candidates")
    summarize_rebuild = req(legacy, "summarize_rebuild")
    status_for_row = req(legacy, "status_for_row")
    import_regdiffusion = req(legacy, "import_regdiffusion")

    N_BOOT = int(req(legacy, "N_BOOT"))
    N_DELETE = int(req(legacy, "N_DELETE"))
    DELETE_FRAC = float(req(legacy, "DELETE_FRAC"))
    MIN_SUCCESS_RATE = float(req(legacy, "MIN_SUCCESS_RATE"))
    SMALL_SUBTYPE_THRESHOLD = int(req(legacy, "SMALL_SUBTYPE_THRESHOLD"))
    NATIVE_K = int(req(legacy, "NATIVE_K"))
    HIGH_BOOT = float(req(legacy, "HIGH_BOOT"))
    HIGH_DELETE = float(req(legacy, "HIGH_DELETE"))
    HIGH_DIRECTION = float(req(legacy, "HIGH_DIRECTION"))
    INT_BOOT = float(req(legacy, "INT_BOOT"))
    INT_DELETE = float(req(legacy, "INT_DELETE"))
    INT_DIRECTION = float(req(legacy, "INT_DIRECTION"))
    if (N_BOOT, N_DELETE, round(DELETE_FRAC, 8), NATIVE_K) != (30, 20, 0.2, 300):
        raise RuntimeError(
            "Legacy RegDiffusion Step97 protocol differs from frozen expected values: "
            f"N_BOOT={N_BOOT}, N_DELETE={N_DELETE}, DELETE_FRAC={DELETE_FRAC}, NATIVE_K={NATIVE_K}"
        )

    repo = args.repo.resolve()
    if not (repo / "regdiffusion/trainer.py").exists():
        raise FileNotFoundError(repo / "regdiffusion/trainer.py")

    expr = read_expression(args.expression_csv)
    labels = read_labels(args.labels_csv, len(expr))
    subtypes = parse_subtypes(args.subtypes, labels)
    genes = expr.columns.to_numpy(dtype=str)
    skeleton_capacity = len(genes) * (len(genes) - 1) // 2
    if skeleton_capacity < NATIVE_K:
        raise RuntimeError(f"Native K={NATIVE_K} exceeds skeleton capacity={skeleton_capacity}.")

    rd = import_regdiffusion(repo)
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subtype_summaries: list[dict] = []
    all_audited: list[pd.DataFrame] = []
    all_errors: list[dict] = []

    print(f"[REGDIFFUSION GENERIC NATIVE] dataset={args.dataset} shape={expr.shape} subtypes={subtypes}", flush=True)
    print(f"[REGDIFFUSION GENERIC NATIVE] shim={SHIM_ID}; legacy={legacy_path}", flush=True)
    print(
        f"[FROZEN PROTOCOL] boot={N_BOOT} delete={N_DELETE} delete_fraction={DELETE_FRAC} "
        f"min_success_rate={MIN_SUCCESS_RATE} native_k={NATIVE_K}",
        flush=True,
    )

    for subtype in subtypes:
        subtype_dir = args.out_dir / f"subtype_{subtype}"
        subtype_dir.mkdir(parents=True, exist_ok=True)
        X = expr.loc[labels == subtype].to_numpy(dtype=np.float32)
        n = len(X)
        if n < 2:
            raise RuntimeError(f"Subtype {subtype}: fewer than 2 samples.")
        base = load_base_candidates(args.fullfit_dir, subtype)

        replicate_records: list[dict] = []
        candidate_records: list[pd.DataFrame] = []
        error_records: list[dict] = []

        print(f"\n[SUBTYPE {subtype}] bootstrap rebuilds", flush=True)
        for r in range(N_BOOT):
            sample_seed = int(args.base_seed + subtype * 100000 + 1000 + r)
            model_seed = int(args.base_seed + subtype * 100000 + 11000 + r)
            rng = np.random.default_rng(sample_seed)
            idx = rng.integers(0, n, size=n, endpoint=False)
            Xr = X[idx]
            t0 = time.perf_counter()
            try:
                _, sk = fit_regdiffusion(rd, Xr, genes, args.device, model_seed)
                rec, meta = summarize_rebuild(base, sk, "bootstrap", r, model_seed)
                candidate_records.append(rec)
                replicate_records.append({
                    **meta,
                    "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_unique_source_samples": int(len(np.unique(idx))),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": True,
                    "error": None,
                })
                print(f"  [BOOT {r+1:02d}/{N_BOOT}] OK", flush=True)
            except Exception as e:
                rec = {
                    "subtype": int(subtype), "replicate_type": "bootstrap",
                    "replicate_index": int(r), "error": repr(e),
                    "traceback": traceback.format_exc(),
                }
                error_records.append(rec); all_errors.append(rec)
                replicate_records.append({
                    "replicate_type": "bootstrap", "replicate_index": r,
                    "model_seed": model_seed, "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_unique_source_samples": int(len(np.unique(idx))),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": False, "error": repr(e),
                })
                print(f"  [BOOT {r+1:02d}/{N_BOOT}] FAIL {e!r}", flush=True)

        print(f"[SUBTYPE {subtype}] deletion rebuilds", flush=True)
        n_remove = max(1, int(round(n * DELETE_FRAC)))
        n_keep = n - n_remove
        if n_keep < 2:
            raise RuntimeError(f"Subtype {subtype}: too few samples after deletion.")
        for r in range(N_DELETE):
            sample_seed = int(args.base_seed + subtype * 100000 + 21000 + r)
            model_seed = int(args.base_seed + subtype * 100000 + 31000 + r)
            rng = np.random.default_rng(sample_seed)
            remove = np.sort(rng.choice(n, size=n_remove, replace=False))
            keep_mask = np.ones(n, dtype=bool); keep_mask[remove] = False
            Xr = X[keep_mask]
            t0 = time.perf_counter()
            try:
                _, sk = fit_regdiffusion(rd, Xr, genes, args.device, model_seed)
                rec, meta = summarize_rebuild(base, sk, "deletion", r, model_seed)
                candidate_records.append(rec)
                replicate_records.append({
                    **meta,
                    "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)),
                    "n_removed": int(n_remove),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": True,
                    "error": None,
                })
                print(f"  [DEL {r+1:02d}/{N_DELETE}] OK", flush=True)
            except Exception as e:
                rec = {
                    "subtype": int(subtype), "replicate_type": "deletion",
                    "replicate_index": int(r), "error": repr(e),
                    "traceback": traceback.format_exc(),
                }
                error_records.append(rec); all_errors.append(rec)
                replicate_records.append({
                    "replicate_type": "deletion", "replicate_index": r,
                    "model_seed": model_seed, "sample_seed": sample_seed,
                    "n_input_rows": int(len(Xr)), "n_removed": int(n_remove),
                    "runtime_sec": float(time.perf_counter() - t0),
                    "success": False, "error": repr(e),
                })
                print(f"  [DEL {r+1:02d}/{N_DELETE}] FAIL {e!r}", flush=True)

        reps = pd.DataFrame(replicate_records)
        reps.to_csv(subtype_dir / "rebuild_manifest.csv", index=False)
        if error_records:
            pd.DataFrame(error_records).to_json(
                subtype_dir / "rebuild_errors.jsonl", orient="records", lines=True, force_ascii=False
            )

        boot_success = int(((reps["replicate_type"] == "bootstrap") & reps["success"]).sum())
        del_success = int(((reps["replicate_type"] == "deletion") & reps["success"]).sum())
        boot_success_rate = boot_success / N_BOOT
        del_success_rate = del_success / N_DELETE
        subtype_success_ok = (
            boot_success_rate >= MIN_SUCCESS_RATE and del_success_rate >= MIN_SUCCESS_RATE
        )

        if candidate_records:
            long = pd.concat(candidate_records, ignore_index=True)
        else:
            long = pd.DataFrame(columns=[
                "skeleton_key", "selected_top300", "rebuild_rank", "rebuild_abs_weight",
                "rebuild_source", "rebuild_target", "same_direction_as_base",
                "replicate_type", "replicate_index", "model_seed",
            ])
        long.to_parquet(subtype_dir / "candidate_rebuild_long.parquet", index=False)

        rows = []
        for r in base.itertuples(index=False):
            key = str(r.skeleton_key)
            q = long.loc[long["skeleton_key"] == key].copy()
            qb = q.loc[q["replicate_type"] == "bootstrap"]
            qd = q.loc[q["replicate_type"] == "deletion"]
            boot_support = float(qb["selected_top300"].mean()) if len(qb) else 0.0
            del_support = float(qd["selected_top300"].mean()) if len(qd) else 0.0
            selected = q.loc[q["selected_top300"]]
            direction_consistency = float(selected["same_direction_as_base"].mean()) if len(selected) else 0.0
            all_ranks = pd.to_numeric(q["rebuild_rank"], errors="coerce")
            selected_ranks = pd.to_numeric(selected["rebuild_rank"], errors="coerce")
            gene_a = str(r.gene_low) if hasattr(r, "gene_low") else key.split("--")[0]
            gene_b = str(r.gene_high) if hasattr(r, "gene_high") else key.split("--")[1]
            rows.append({
                "method": "regdiffusion",
                "method_family": "diffusion_grn",
                "subtype": int(subtype),
                "n_samples": int(n),
                "small_subtype_flag": bool(n < SMALL_SUBTYPE_THRESHOLD),
                "skeleton_key": key,
                "gene_a": gene_a,
                "gene_b": gene_b,
                "base_source": str(r.source),
                "base_target": str(r.target),
                "base_weight": float(r.weight) if hasattr(r, "weight") else np.nan,
                "base_abs_weight": float(r.abs_weight),
                "candidate_rank": int(r.candidate_rank),
                "bootstrap_support": boot_support,
                "deletion_support": del_support,
                "direction_consistency": direction_consistency,
                "rebuild_rank_median_all": float(all_ranks.median()) if len(all_ranks) else np.nan,
                "rebuild_rank_iqr_all": float(all_ranks.quantile(0.75)-all_ranks.quantile(0.25)) if len(all_ranks) else np.nan,
                "rebuild_rank_median_when_selected": float(selected_ranks.median()) if len(selected_ranks) else np.nan,
                "selected_rebuild_count": int(len(selected)),
                "successful_rebuild_count": int(len(q)),
                "bootstrap_success_rate": float(boot_success_rate),
                "deletion_success_rate": float(del_success_rate),
                "audit_success_rate": float((boot_success + del_success) / (N_BOOT + N_DELETE)),
                "biological_sign_interpretation": False,
                "native_status": None,
            })

        audited = pd.DataFrame(rows)
        audited["native_status"] = [status_for_row(r, subtype_success_ok) for r in audited.itertuples(index=False)]
        audited.to_parquet(subtype_dir / "audited_edges.parquet", index=False)
        all_audited.append(audited)

        status_counts = {str(k): int(v) for k, v in audited["native_status"].value_counts().to_dict().items()}
        subtype_summaries.append({
            "subtype": int(subtype),
            "n_samples": int(n),
            "small_subtype_flag": bool(n < SMALL_SUBTYPE_THRESHOLD),
            "audited_edges": int(len(audited)),
            "bootstrap_success": int(boot_success),
            "bootstrap_total": int(N_BOOT),
            "bootstrap_success_rate": float(boot_success_rate),
            "deletion_success": int(del_success),
            "deletion_total": int(N_DELETE),
            "deletion_success_rate": float(del_success_rate),
            "subtype_audit_success_ok": bool(subtype_success_ok),
            "native_status_counts": status_counts,
        })
        print(f"[SUBTYPE {subtype} DONE] status_counts={status_counts}", flush=True)

    combined = pd.concat(all_audited, ignore_index=True)
    combined = combined.sort_values(["subtype", "candidate_rank", "gene_a", "gene_b"], kind="mergesort").reset_index(drop=True)
    combined.to_parquet(args.out_dir / "audited_edges.parquet", index=False)

    status_counts_all = {str(k): int(v) for k, v in combined["native_status"].value_counts().to_dict().items()}
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "generic_shim_id": SHIM_ID,
        "legacy_protocol_source": str(legacy_path),
        "legacy_protocol_source_sha256": sha256_file(legacy_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset).upper(),
        "method": "regdiffusion",
        "method_family": "diffusion_grn",
        "stage": "01_native_audit",
        "status": "COMPLETED",
        "reference_blind": True,
        "reference_evidence_map_read": False,
        "analysis_universe_gene_count": int(len(genes)),
        "subtypes": [int(s) for s in subtypes],
        "legacy_brca_shape_assertions_used": False,
        "frozen_native_protocol": {
            "native_k": int(NATIVE_K),
            "bootstrap_repeats": int(N_BOOT),
            "deletion_repeats": int(N_DELETE),
            "deletion_fraction": float(DELETE_FRAC),
            "min_success_rate": float(MIN_SUCCESS_RATE),
            "small_subtype_threshold": int(SMALL_SUBTYPE_THRESHOLD),
            "direction_consistency": "among successful rebuild selections of the base Top-300 skeleton",
            "native_status_function": "legacy Step97 status_for_row, unchanged",
            "high_thresholds": {
                "bootstrap_support": HIGH_BOOT,
                "deletion_support": HIGH_DELETE,
                "direction_consistency": HIGH_DIRECTION,
            },
            "intermediate_thresholds": {
                "bootstrap_support": INT_BOOT,
                "deletion_support": INT_DELETE,
                "direction_consistency": INT_DIRECTION,
            },
        },
        "inputs": {
            "expression_csv": str(args.expression_csv.resolve()),
            "expression_sha256": sha256_file(args.expression_csv),
            "labels_csv": str(args.labels_csv.resolve()),
            "labels_sha256": sha256_file(args.labels_csv),
            "fullfit_dir": str(args.fullfit_dir.resolve()),
        },
        "subtype_summary": subtype_summaries,
        "native_status_counts": status_counts_all,
        "rebuild_failures": int(len(all_errors)),
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_df = pd.DataFrame([{k: v for k, v in x.items() if k != "native_status_counts"} for x in subtype_summaries])
    md = [
        "# RegDiffusion Generic Native Audit v1.1", "",
        f"- Dataset: `{str(args.dataset).upper()}`",
        f"- Analysis genes: `{len(genes)}`",
        f"- Subtypes: `{subtypes}`",
        "- Scientific Native protocol: inherited from frozen Step97 v1.0, unchanged",
        f"- Bootstrap repeats: `{N_BOOT}`",
        f"- Deletion repeats: `{N_DELETE}`",
        f"- Deletion fraction: `{DELETE_FRAC}`",
        f"- Native K: `{NATIVE_K}`", "",
        "## Subtype audit summary", "", summary_df.to_markdown(index=False), "",
        "## Combined Native status", "",
    ]
    for k, v in status_counts_all.items():
        md.append(f"- `{k}`: {v}")
    md.extend(["", f"- Rebuild failures: `{len(all_errors)}`", "", "Reference Evidence Map was not used."])
    (args.out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[PASS] Generic RegDiffusion Native Audit completed: {args.out_dir}")


if __name__ == "__main__":
    main()
