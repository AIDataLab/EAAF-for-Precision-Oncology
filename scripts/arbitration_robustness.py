#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import sklearn
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
except Exception as exc:
    raise RuntimeError("Step410B requires scikit-learn.") from exc


VERSION = "1.0"
DEFAULT_PROJECT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_BASE_SCRIPT = DEFAULT_PROJECT_ROOT / "scripts/step410_run_supervised_score_arbitration_v1_0_1.py"
DEFAULT_SYNTHETIC_ROOT = DEFAULT_PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
)
DEFAULT_TRUTH_UNIVERSE = DEFAULT_PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/90_ground_truth_private/"
    "truth_pair_universe.parquet"
)
DEFAULT_STEP410_OUTPUT = DEFAULT_PROJECT_ROOT / "runs/step410_supervised_score_arbitration_v1_0"
DEFAULT_OUTPUT_ROOT = DEFAULT_PROJECT_ROOT / "runs/step410b_arbitration_robustness_v1_0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def stable_u32(*parts: object) -> int:
    text = "||".join(str(x) for x in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def fmt_mean_sd(mean: float, sd: float, percent: bool = False, suffix: str = "") -> str:
    if not np.isfinite(mean):
        return "NA"
    if percent:
        m = 100.0 * mean
        s = 100.0 * sd if np.isfinite(sd) else np.nan
        return f"{m:.2f} ± {s:.2f}%" if np.isfinite(s) else f"{m:.2f}%"
    return f"{mean:.3f} ± {sd:.3f}{suffix}" if np.isfinite(sd) else f"{mean:.3f}{suffix}"


def load_step410_module(path: Path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("step410_base_for_410b", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import Step410 module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    required = [
        "EXPECTED_METHODS",
        "RAW_RANK_FIELD_PRIORITY",
        "RAW_SCORE_FIELD_PRIORITY",
        "synthetic_seed_dirs",
        "synthetic_native_files",
        "load_frozen_candidate_universe",
        "build_feature_matrix",
        "attach_features",
        "read_truth_filtered",
        "safe_auc",
        "select_tier_endpoint",
        "deterministic_top_k",
        "synthetic_metrics",
        "recompute_rates",
        "extract_method_percentiles",
        "method_name_from_file",
        "infer_skeleton_series",
        "choose_first_existing",
        "raw_rank_candidates_for_method",
        "percentile_rank_low_good",
    ]
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        raise RuntimeError(f"Base Step410 script missing required symbols: {missing}")
    return mod


def base_paths(args):
    project = Path(args.project_root).resolve()
    def resolve_default(value: Path, old_default: Path, relative: str) -> Path:
        value = Path(value)
        if project != DEFAULT_PROJECT_ROOT and value == old_default:
            return project / relative
        return value
    base_script = resolve_default(
        args.base_step410_script, DEFAULT_BASE_SCRIPT,
        "scripts/step410_run_supervised_score_arbitration_v1_0_1.py"
    ).resolve()
    synthetic_root = resolve_default(
        args.synthetic_root, DEFAULT_SYNTHETIC_ROOT,
        "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
        "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
    ).resolve()
    truth_universe = resolve_default(
        args.truth_universe, DEFAULT_TRUTH_UNIVERSE,
        "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
        "SGT_DREAM4_FULL_seed20260811/90_ground_truth_private/"
        "truth_pair_universe.parquet"
    ).resolve()
    step410_output = resolve_default(
        args.step410_output, DEFAULT_STEP410_OUTPUT,
        "runs/step410_supervised_score_arbitration_v1_0"
    ).resolve()
    output_root = resolve_default(
        args.output_root, DEFAULT_OUTPUT_ROOT,
        "runs/step410b_arbitration_robustness_v1_0"
    ).resolve()
    return base_script, synthetic_root, truth_universe, step410_output, output_root


def truthblind_prediction_path(step410_output: Path) -> Path:
    return step410_output / "predictions/holdout_predictions_truth_blind.parquet"


def evaluated_prediction_path(step410_output: Path) -> Path:
    return step410_output / "evaluation/holdout_predictions_with_truth_for_evaluation.parquet"


def strategy_metrics_path(step410_output: Path) -> Path:
    return step410_output / "evaluation/arbitration_strategy_metrics.csv"


# Feature orientation QC

def orientation_qc_one_file(base, path: Path, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "subtype" not in df.columns:
        return pd.DataFrame([{
            "seed": seed, "path": str(path), "method": path.parent.name.lower(),
            "subtype": np.nan, "status": "FAIL", "reason": "missing subtype"
        }])

    method = base.method_name_from_file(path, df)
    work = pd.DataFrame(index=df.index)
    work["subtype"] = pd.to_numeric(df["subtype"], errors="coerce").astype("Int64")
    work["skeleton_key"] = base.infer_skeleton_series(df)

    rank_col = base.choose_first_existing(df.columns, base.raw_rank_candidates_for_method(method))
    raw_score_col = base.choose_first_existing(df.columns, base.RAW_SCORE_FIELD_PRIORITY)

    if rank_col is not None:
        work["raw_rank"] = pd.to_numeric(df[rank_col], errors="coerce")
        source = f"rank:{rank_col}"
        source_orientation = "ASSUMED_LOW_IS_GOOD_BY_FROZEN_RANK_SEMANTICS"
    elif raw_score_col is not None:
        raw_score = pd.to_numeric(df[raw_score_col], errors="coerce")
        work["raw_rank"] = raw_score.groupby(work["subtype"]).rank(method="average", ascending=False)
        source = f"fallback_score_rank:{raw_score_col}"
        source_orientation = "CONSTRUCTED_HIGH_SCORE_TO_LOW_RANK"
    else:
        work["raw_rank"] = np.nan
        source = "STRUCTURAL_NA"
        source_orientation = "NA"

    # Collapse direction/duplicates exactly as Step410 does: best (smallest) rank.
    g = (
        work.groupby(["subtype", "skeleton_key"], dropna=False, as_index=False)
        .agg(raw_rank=("raw_rank", "min"))
    )

    rows = []
    for subtype, z in g.groupby("subtype", dropna=False, sort=True):
        z = z.copy()
        z["percentile"] = base.percentile_rank_low_good(z["raw_rank"])
        finite = z["raw_rank"].notna() & z["percentile"].notna()
        zz = z.loc[finite].copy()
        n = len(z)
        nf = len(zz)
        nunique = int(zz["raw_rank"].nunique()) if nf else 0

        if nf:
            pmin = float(zz["percentile"].min())
            pmax = float(zz["percentile"].max())
            rmin = float(zz["raw_rank"].min())
            rmax = float(zz["raw_rank"].max())
            best_p = float(zz.loc[zz["raw_rank"] == rmin, "percentile"].mean())
            worst_p = float(zz.loc[zz["raw_rank"] == rmax, "percentile"].mean())
            corr = float(zz["raw_rank"].corr(zz["percentile"], method="spearman")) if nunique > 1 else np.nan
            in_range = bool((zz["percentile"] >= -1e-12).all() and (zz["percentile"] <= 1 + 1e-12).all())
            best_ge_worst = bool(best_p + 1e-12 >= worst_p)
            monotone = True if nunique <= 1 else bool(np.isfinite(corr) and corr <= -0.999999)
            status = "PASS" if in_range and best_ge_worst and monotone else "FAIL"
            reasons = []
            if not in_range:
                reasons.append("percentile outside [0,1]")
            if not best_ge_worst:
                reasons.append("best-rank percentile < worst-rank percentile")
            if not monotone:
                reasons.append(f"rank-percentile Spearman={corr}")
        else:
            pmin = pmax = rmin = rmax = best_p = worst_p = corr = np.nan
            in_range = best_ge_worst = monotone = False
            status = "STRUCTURAL_NA"
            reasons = ["no finite rank/percentile"]

        rows.append({
            "seed": int(seed),
            "method": method,
            "subtype": int(subtype) if pd.notna(subtype) else np.nan,
            "path": str(path),
            "raw_source": source,
            "source_orientation_contract": source_orientation,
            "rows_after_skeleton_collapse": int(n),
            "finite_rank_percentile_rows": int(nf),
            "unique_rank_values": int(nunique),
            "raw_rank_min": rmin,
            "raw_rank_max": rmax,
            "percentile_min": pmin,
            "percentile_max": pmax,
            "best_rank_percentile_mean": best_p,
            "worst_rank_percentile_mean": worst_p,
            "rank_percentile_spearman": corr,
            "percentile_in_unit_interval": in_range,
            "best_percentile_ge_worst": best_ge_worst,
            "monotone_low_rank_to_high_percentile": monotone,
            "status": status,
            "reason": "; ".join(reasons),
        })
    return pd.DataFrame(rows)


def run_orientation_qc(base, synthetic_root: Path) -> pd.DataFrame:
    frames = []
    for seed, seed_dir in base.synthetic_seed_dirs(synthetic_root):
        for p in base.synthetic_native_files(seed_dir):
            frames.append(orientation_qc_one_file(base, p, seed))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    formal = out[out["method"].isin(base.EXPECTED_METHODS)].copy()
    return formal.reset_index(drop=True)


def orientation_summary(qc: pd.DataFrame) -> pd.DataFrame:
    if qc.empty:
        return pd.DataFrame()
    rows = []
    for method, z in qc.groupby("method", dropna=False):
        rows.append({
            "method": method,
            "n_seed_condition_units": int(len(z)),
            "pass_units": int((z["status"] == "PASS").sum()),
            "structural_na_units": int((z["status"] == "STRUCTURAL_NA").sum()),
            "fail_units": int((z["status"] == "FAIL").sum()),
            "min_rank_percentile_spearman": float(pd.to_numeric(z["rank_percentile_spearman"], errors="coerce").min()),
            "max_rank_percentile_spearman": float(pd.to_numeric(z["rank_percentile_spearman"], errors="coerce").max()),
            "all_pass_or_structural_na": bool(z["status"].isin(["PASS", "STRUCTURAL_NA"]).all()),
        })
    return pd.DataFrame(rows)


# Preflight

def preflight(args, base, synthetic_root: Path, truth_path: Path, step410_output: Path) -> pd.DataFrame:
    rows = []

    tb = truthblind_prediction_path(step410_output)
    ev = evaluated_prediction_path(step410_output)
    sm = strategy_metrics_path(step410_output)
    mt = step410_output / "model_training_summary.csv"
    required = [tb, ev, sm, mt]

    for p in required:
        rows.append({
            "check": f"required_file:{p.name}",
            "status": "PASS" if p.exists() else "FAIL",
            "detail": str(p),
        })

    seeds = base.synthetic_seed_dirs(synthetic_root)
    expected_seeds = {int(seed) for seed, _ in seeds}
    rows.append({
        "check": "outer_seed_count",
        "status": "PASS" if len(seeds) == args.expected_seed_count else "FAIL",
        "detail": f"count={len(seeds)} seeds={[s for s,_ in seeds]}",
    })

    if truth_path.exists():
        # Development only: preflight does NOT read holdout truth.
        dev_truth = base.read_truth_filtered(truth_path, [0])
        npos = int(dev_truth["is_true"].sum())
        rows.append({
            "check": "development_truth_class_balance",
            "status": "PASS" if 0 < npos < len(dev_truth) else "FAIL",
            "detail": f"rows={len(dev_truth)} positives={npos}",
        })
    else:
        rows.append({
            "check": "truth_universe_exists",
            "status": "FAIL",
            "detail": str(truth_path),
        })

    if tb.exists():
        pred = pd.read_parquet(tb)
        forbidden = [c for c in pred.columns if c.lower() in {"is_true", "pair_type", "truth", "label", "y"}]
        seen_seeds = set(pd.to_numeric(pred["seed"], errors="raise").dropna()) if "seed" in pred else set()
        subtype_set = sorted(pd.to_numeric(pred["subtype"], errors="coerce").dropna().astype(int).unique().tolist()) if "subtype" in pred.columns else []
        rows.append({
            "check": "step410_truth_blind_prediction_schema",
            "status": "PASS" if not forbidden and seen_seeds == expected_seeds and subtype_set == [1,2,3,4] else "FAIL",
            "detail": f"rows={len(pred)} seeds={sorted(seen_seeds)} subtypes={subtype_set} forbidden_truth_columns={forbidden}",
        })

    if mt.exists():
        mtdf = pd.read_csv(mt)
        trained_seeds = set(pd.to_numeric(mtdf["seed"], errors="raise").dropna()) if "seed" in mtdf else set()
        rows.append({
            "check": "step410_model_training_seed_count",
            "status": "PASS" if trained_seeds == expected_seeds else "FAIL",
            "detail": f"rows={len(mtdf)} unique_seeds={mtdf['seed'].nunique() if 'seed' in mtdf.columns else 'NA'}",
        })

    # Exact formal nine-method contract.
    methods = list(base.EXPECTED_METHODS)
    rows.append({
        "check": "formal_method_panel",
        "status": "PASS" if len(methods) == 9 and len(set(methods)) == 9 else "FAIL",
        "detail": ",".join(methods),
    })

    return pd.DataFrame(rows)


# Ranking summaries

def ranking_condition_metrics(base, evaluated: pd.DataFrame, score_col: str, strategy: str) -> pd.DataFrame:
    rows = []
    for (seed, subtype), u in evaluated.groupby(["seed", "subtype"], sort=True):
        auc, auprc = base.safe_auc(u["is_true"], u[score_col])
        prev = float(base.as_bool_series(u["is_true"]).mean())
        rows.append({
            "seed": int(seed),
            "subtype": int(subtype),
            "strategy": strategy,
            "candidate_count": int(len(u)),
            "positive_count": int(base.as_bool_series(u["is_true"]).sum()),
            "positive_rate": prev,
            "auroc": auc,
            "auprc": auprc,
            "auprc_over_prevalence": safe_div(auprc, prev) if np.isfinite(auprc) and prev > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def ranking_seed_macro(condition_df: pd.DataFrame, extra_group_cols: Sequence[str] = ()) -> pd.DataFrame:
    group = list(extra_group_cols) + ["seed", "strategy"]
    return (
        condition_df.groupby(group, as_index=False)
        .agg(
            n_conditions=("subtype", "nunique"),
            auroc=("auroc", "mean"),
            auprc=("auprc", "mean"),
            positive_rate=("positive_rate", "mean"),
            auprc_over_prevalence=("auprc_over_prevalence", "mean"),
        )
    )


def ranking_summary(seed_df: pd.DataFrame, extra_group_cols: Sequence[str] = ()) -> pd.DataFrame:
    group = list(extra_group_cols) + ["strategy"]
    rows = []
    for keys, z in seed_df.groupby(group, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {c: v for c, v in zip(group, keys)}
        row["n_seeds"] = int(z["seed"].nunique())
        for c in ["auroc", "auprc", "positive_rate", "auprc_over_prevalence"]:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# Top-K summaries

COUNT_COLS = ["candidate_count", "selected_count", "candidate_true_count", "selected_true_count"]
RATE_COLS = ["candidate_truth_precision", "precision_at_k", "truth_enrichment", "true_edge_retention", "nontruth_selection_rate"]


def aggregate_topk_seed(metrics: pd.DataFrame, extra_group_cols: Sequence[str] = ()) -> pd.DataFrame:
    group = list(extra_group_cols) + ["seed", "endpoint", "strategy"]
    seed = metrics.groupby(group, dropna=False)[COUNT_COLS].sum().reset_index()
    seed = base_recompute_rates(seed)
    return seed


_BASE_FOR_RATES = None
def base_recompute_rates(df: pd.DataFrame) -> pd.DataFrame:
    # Kept independent from imported module state for robust CSV semantics.
    out = df.copy()
    out["candidate_truth_precision"] = out.apply(lambda r: safe_div(r["candidate_true_count"], r["candidate_count"]), axis=1)
    out["precision_at_k"] = out.apply(lambda r: safe_div(r["selected_true_count"], r["selected_count"]), axis=1)
    out["truth_enrichment"] = out.apply(
        lambda r: safe_div(r["precision_at_k"], r["candidate_truth_precision"])
        if np.isfinite(r["candidate_truth_precision"]) and r["candidate_truth_precision"] > 0 else np.nan,
        axis=1,
    )
    out["true_edge_retention"] = out.apply(lambda r: safe_div(r["selected_true_count"], r["candidate_true_count"]), axis=1)
    out["nontruth_selection_rate"] = out.apply(
        lambda r: safe_div(r["selected_count"] - r["selected_true_count"], r["candidate_count"] - r["candidate_true_count"]),
        axis=1,
    )
    return out


def topk_summary(seed_df: pd.DataFrame, extra_group_cols: Sequence[str] = ()) -> pd.DataFrame:
    group = list(extra_group_cols) + ["endpoint", "strategy"]
    rows = []
    for keys, z in seed_df.groupby(group, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {c: v for c, v in zip(group, keys)}
        row["n_seeds"] = int(z["seed"].nunique())
        for c in COUNT_COLS + RATE_COLS:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# Main robustness run

def run(args) -> None:
    base_script, synthetic_root, truth_path, step410_output, output_root = base_paths(args)
    base = load_step410_module(base_script)

    out = ensure_dir(output_root)
    pdir = ensure_dir(out / "preflight")
    odir = ensure_dir(out / "orientation")
    sdir = ensure_dir(out / "shuffle")
    cdir = ensure_dir(out / "comparison")

    pf = preflight(args, base, synthetic_root, truth_path, step410_output)
    pf.to_csv(pdir / "step410b_preflight.csv", index=False)
    if (pf["status"] == "FAIL").any():
        raise RuntimeError("Step410B preflight failed:\n" + pf[pf["status"] == "FAIL"].to_string(index=False))

    # Orientation QC never needs truth.
    orient = run_orientation_qc(base, synthetic_root)
    orient.to_csv(odir / "feature_orientation_qc.csv", index=False)
    osum = orientation_summary(orient)
    osum.to_csv(odir / "feature_orientation_summary.csv", index=False)

    hard_orientation_fail = orient[orient["status"] == "FAIL"]
    if len(hard_orientation_fail):
        raise RuntimeError(
            "Step410B orientation QC has hard failures:\n"
            + hard_orientation_fail[
                ["seed", "method", "subtype", "raw_source", "rank_percentile_spearman", "reason"]
            ].head(50).to_string(index=False)
        )

    if args.command == "preflight":
        print("=" * 100)
        print("[Step410B preflight PASS]")
        print(pf.to_string(index=False))
        print("\n[Orientation summary]")
        print(osum.to_string(index=False))
        print("[OUTPUT]", out)
        print("=" * 100)
        return

    # Phase A: development-only truth + truth-blind shuffled predictions.
    # Holdout truth is NOT read in this phase.
    dev_truth = base.read_truth_filtered(truth_path, [0])

    shuffle_prediction_frames = []
    shuffle_train_rows = []
    input_manifest = [
        {"kind": "base_step410_script", "path": str(base_script)},
        {"kind": "step410_truth_blind_predictions", "path": str(truthblind_prediction_path(step410_output))},
        {"kind": "step410_evaluated_predictions", "path": str(evaluated_prediction_path(step410_output))},
        {"kind": "step410_strategy_metrics", "path": str(strategy_metrics_path(step410_output))},
        {"kind": "private_truth_universe", "path": str(truth_path), "role": "condition0_development_then_condition1_4_evaluation"},
    ]

    for seed, seed_dir in base.synthetic_seed_dirs(synthetic_root):
        candidate = base.load_frozen_candidate_universe(seed_dir)
        features, _ = base.build_feature_matrix(seed_dir)
        dev = candidate[candidate["subtype"].astype(int) == 0].copy()
        hold = candidate[candidate["subtype"].astype(int).isin([1,2,3,4])].copy()
        dev_x, _ = base.attach_features(dev, features)
        hold_x, _ = base.attach_features(hold, features)

        train = dev_x.merge(dev_truth, on=["subtype", "skeleton_key"], how="left", validate="one_to_one")
        if train["is_true"].isna().any():
            raise RuntimeError(f"seed={seed}: development candidates missing truth")

        X_train = train[base.EXPECTED_METHODS].to_numpy(dtype=float)
        X_hold = hold_x[base.EXPECTED_METHODS].to_numpy(dtype=float)
        y_true_dev = train["is_true"].astype(bool).astype(int).to_numpy()

        scaler = StandardScaler()
        X_train_z = scaler.fit_transform(X_train)
        X_hold_z = scaler.transform(X_hold)

        for rep in range(int(args.shuffle_reps)):
            rng = np.random.default_rng(stable_u32(args.shuffle_base_seed, "step410b", seed, rep))
            y_perm = y_true_dev.copy()
            rng.shuffle(y_perm)

            clf = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42,
            )
            clf.fit(X_train_z, y_perm)

            train_prob = clf.predict_proba(X_train_z)[:, 1]
            tr_auc, tr_auprc = base.safe_auc(y_perm, train_prob)
            shuffle_train_rows.append({
                "seed": int(seed),
                "replicate": int(rep),
                "development_rows": int(len(y_perm)),
                "development_positive": int(y_perm.sum()),
                "development_positive_rate": float(y_perm.mean()),
                "shuffle_train_auroc": tr_auc,
                "shuffle_train_auprc": tr_auprc,
            })

            prob = clf.predict_proba(X_hold_z)[:, 1]
            tmp = hold_x[["subtype", "skeleton_key", "integration_tier_v2"]].copy()
            tmp["seed"] = int(seed)
            tmp["replicate"] = int(rep)
            tmp["shuffle_arbitration_probability"] = prob
            shuffle_prediction_frames.append(
                tmp[["seed", "replicate", "subtype", "skeleton_key", "integration_tier_v2", "shuffle_arbitration_probability"]]
            )

        # Input provenance for all frozen files consulted to construct features/candidate universe.
        input_manifest.append({
            "kind": "frozen_final_integration",
            "path": str(base.final_integration_path(seed_dir)),
            "seed": int(seed),
        })
        for p in base.synthetic_native_files(seed_dir):
            input_manifest.append({"kind": "frozen_native", "path": str(p), "seed": int(seed)})

    shuffle_predictions = pd.concat(shuffle_prediction_frames, ignore_index=True)
    shuffle_pred_path = sdir / "shuffle_holdout_predictions_truth_blind.parquet"
    shuffle_predictions.to_parquet(shuffle_pred_path, index=False)

    shuffle_train = pd.DataFrame(shuffle_train_rows)
    shuffle_train.to_csv(sdir / "shuffle_training_metrics.csv", index=False)

    # Summarize shuffle training over replicates within seed, then over 5 seeds.
    train_seed = (
        shuffle_train.groupby("seed", as_index=False)
        .agg(
            shuffle_train_auroc=("shuffle_train_auroc", "mean"),
            shuffle_train_auprc=("shuffle_train_auprc", "mean"),
            development_positive_rate=("development_positive_rate", "mean"),
        )
    )
    train_seed.to_csv(sdir / "shuffle_training_seed_mean.csv", index=False)

    train_summary = {
        "n_seeds": int(train_seed["seed"].nunique()),
        "shuffle_train_auroc_mean": float(train_seed["shuffle_train_auroc"].mean()),
        "shuffle_train_auroc_std": float(train_seed["shuffle_train_auroc"].std(ddof=1)),
        "shuffle_train_auprc_mean": float(train_seed["shuffle_train_auprc"].mean()),
        "shuffle_train_auprc_std": float(train_seed["shuffle_train_auprc"].std(ddof=1)),
    }
    pd.DataFrame([train_summary]).to_csv(sdir / "shuffle_training_mean_std.csv", index=False)

    # EVIDENCE FIREWALL: only now read holdout truth / evaluated Step410.
    hold_truth = base.read_truth_filtered(truth_path, [1,2,3,4])

    # True Step410 predictions, already generated truth-blind by Step410.
    true_eval = pd.read_parquet(evaluated_prediction_path(step410_output))
    if true_eval["is_true"].isna().any():
        raise RuntimeError("Step410 evaluated prediction file contains missing truth labels")
    true_eval["is_true"] = base.as_bool_series(true_eval["is_true"])

    # True ranking diagnostics.
    true_rank_parts = []
    for score_col, strategy in [
        ("arbitration_probability", "Supervised_Arbitration"),
        ("mean_ensemble_score", "Mean_Ensemble"),
    ]:
        true_rank_parts.append(ranking_condition_metrics(base, true_eval, score_col, strategy))
    true_rank_cond = pd.concat(true_rank_parts, ignore_index=True)
    true_rank_cond.to_csv(cdir / "true_ranking_by_condition.csv", index=False)
    true_rank_seed = ranking_seed_macro(true_rank_cond)
    true_rank_seed.to_csv(cdir / "true_ranking_seed_macro.csv", index=False)
    true_rank_summary = ranking_summary(true_rank_seed)
    true_rank_summary.to_csv(cdir / "true_ranking_mean_std.csv", index=False)

    # Shuffled holdout evaluation.
    shuffle_eval = shuffle_predictions.merge(
        hold_truth, on=["subtype", "skeleton_key"], how="left", validate="many_to_one"
    )
    if shuffle_eval["is_true"].isna().any():
        raise RuntimeError(
            f"Shuffled holdout predictions missing truth labels: {int(shuffle_eval['is_true'].isna().sum())}"
        )
    shuffle_eval["is_true"] = base.as_bool_series(shuffle_eval["is_true"])
    shuffle_eval.to_parquet(sdir / "shuffle_holdout_predictions_with_truth_for_evaluation.parquet", index=False)

    # Ranking metrics by condition for shuffled models.
    shuffle_rank_rows = []
    for (seed, rep, subtype), u in shuffle_eval.groupby(["seed", "replicate", "subtype"], sort=True):
        auc, auprc = base.safe_auc(u["is_true"], u["shuffle_arbitration_probability"])
        prev = float(u["is_true"].mean())
        shuffle_rank_rows.append({
            "seed": int(seed),
            "replicate": int(rep),
            "subtype": int(subtype),
            "strategy": "Label_Shuffled_Arbitration",
            "candidate_count": int(len(u)),
            "positive_count": int(u["is_true"].sum()),
            "positive_rate": prev,
            "auroc": auc,
            "auprc": auprc,
            "auprc_over_prevalence": safe_div(auprc, prev) if np.isfinite(auprc) and prev > 0 else np.nan,
        })
    shuffle_rank_cond = pd.DataFrame(shuffle_rank_rows)
    shuffle_rank_cond.to_csv(sdir / "shuffle_ranking_by_condition.csv", index=False)

    shuffle_rank_seed_rep = ranking_seed_macro(shuffle_rank_cond, extra_group_cols=["replicate"])
    shuffle_rank_seed_rep.to_csv(sdir / "shuffle_ranking_seed_rep.csv", index=False)

    # Average permutations within each outer seed first; then mean±SD across the 5 frozen seeds.
    shuffle_rank_seed = (
        shuffle_rank_seed_rep.groupby(["seed", "strategy"], as_index=False)
        .agg(
            auroc=("auroc", "mean"),
            auprc=("auprc", "mean"),
            positive_rate=("positive_rate", "mean"),
            auprc_over_prevalence=("auprc_over_prevalence", "mean"),
        )
    )
    shuffle_rank_seed.to_csv(sdir / "shuffle_ranking_seed_mean.csv", index=False)
    shuffle_rank_summary = ranking_summary(shuffle_rank_seed)
    shuffle_rank_summary.to_csv(sdir / "shuffle_ranking_mean_std.csv", index=False)

    # Null quantiles across seed×replicate summaries are descriptive only.
    null_quantile_rows = []
    for strategy, z in shuffle_rank_seed_rep.groupby("strategy"):
        row = {"strategy": strategy, "n_seed_replicates": int(len(z))}
        for c in ["auroc", "auprc", "auprc_over_prevalence"]:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_q025_descriptive"] = float(vals.quantile(0.025)) if len(vals) else np.nan
            row[f"{c}_q500_descriptive"] = float(vals.quantile(0.500)) if len(vals) else np.nan
            row[f"{c}_q975_descriptive"] = float(vals.quantile(0.975)) if len(vals) else np.nan
        null_quantile_rows.append(row)
    pd.DataFrame(null_quantile_rows).to_csv(sdir / "shuffle_ranking_null_quantiles_descriptive.csv", index=False)

    # True capacity-matched Top-K results from existing Step410 result table.
    true_topk = pd.read_csv(strategy_metrics_path(step410_output))
    true_topk = true_topk[true_topk["strategy"] == "Supervised_Arbitration"].copy()
    true_topk_seed = (
        true_topk.groupby(["seed", "endpoint", "strategy"], as_index=False)[COUNT_COLS]
        .sum()
    )
    true_topk_seed = base_recompute_rates(true_topk_seed)
    true_topk_seed.to_csv(cdir / "true_arbitration_topk_seed_weighted.csv", index=False)
    true_topk_summary = topk_summary(true_topk_seed)
    true_topk_summary.to_csv(cdir / "true_arbitration_topk_mean_std.csv", index=False)

    # Shuffled capacity-matched Top-K.
    shuffle_topk_rows = []
    for (seed, rep, subtype), u in shuffle_eval.groupby(["seed", "replicate", "subtype"], sort=True):
        unit = {"seed": int(seed), "replicate": int(rep), "subtype": int(subtype)}
        for endpoint in ["mechanism_admissible", "primary_only"]:
            full_mask = base.select_tier_endpoint(u["integration_tier_v2"], endpoint)
            k = int(full_mask.sum())
            if k <= 0:
                continue
            sel = base.deterministic_top_k(
                u,
                "shuffle_arbitration_probability",
                k,
                ["step410b", args.shuffle_base_seed, seed, rep, subtype, endpoint],
            )
            if len(sel) != k:
                raise RuntimeError(
                    f"shuffle selection mismatch seed={seed} rep={rep} subtype={subtype} "
                    f"endpoint={endpoint}: selected={len(sel)} K={k}"
                )
            shuffle_topk_rows.append(
                base.synthetic_metrics(
                    sel, u, "Label_Shuffled_Arbitration", endpoint, unit
                )
            )
    shuffle_topk_cond = pd.DataFrame(shuffle_topk_rows)
    shuffle_topk_cond.to_csv(sdir / "shuffle_topk_by_condition.csv", index=False)

    shuffle_topk_seed_rep = (
        shuffle_topk_cond.groupby(
            ["replicate", "seed", "endpoint", "strategy"], as_index=False
        )[COUNT_COLS].sum()
    )
    shuffle_topk_seed_rep = base_recompute_rates(shuffle_topk_seed_rep)
    shuffle_topk_seed_rep.to_csv(sdir / "shuffle_topk_seed_rep.csv", index=False)

    # First average permutation-level rates within each outer seed.
    shuffle_topk_seed_rows = []
    for (seed, endpoint, strategy), z in shuffle_topk_seed_rep.groupby(
        ["seed", "endpoint", "strategy"], sort=True
    ):
        row = {
            "seed": int(seed),
            "endpoint": endpoint,
            "strategy": strategy,
            "n_shuffle_reps": int(z["replicate"].nunique()),
        }
        for c in COUNT_COLS + RATE_COLS:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[c] = float(vals.mean()) if len(vals) else np.nan
        shuffle_topk_seed_rows.append(row)
    shuffle_topk_seed = pd.DataFrame(shuffle_topk_seed_rows)
    shuffle_topk_seed.to_csv(sdir / "shuffle_topk_seed_mean.csv", index=False)
    shuffle_topk_summary = topk_summary(shuffle_topk_seed)
    shuffle_topk_summary.to_csv(sdir / "shuffle_topk_mean_std.csv", index=False)

    # Comparison tables: true arbitration versus label-shuffle null.
    rank_compare_rows = []
    tr = true_rank_summary[true_rank_summary["strategy"] == "Supervised_Arbitration"]
    sh = shuffle_rank_summary[shuffle_rank_summary["strategy"] == "Label_Shuffled_Arbitration"]
    if len(tr) == 1 and len(sh) == 1:
        a, b = tr.iloc[0], sh.iloc[0]
        for metric in ["auroc", "auprc", "auprc_over_prevalence"]:
            rank_compare_rows.append({
                "metric": metric,
                "true_mean": a[f"{metric}_mean"],
                "true_sd": a[f"{metric}_std"],
                "shuffle_mean": b[f"{metric}_mean"],
                "shuffle_sd": b[f"{metric}_std"],
                "delta_true_minus_shuffle": a[f"{metric}_mean"] - b[f"{metric}_mean"],
            })
    rank_compare = pd.DataFrame(rank_compare_rows)
    rank_compare.to_csv(cdir / "true_vs_shuffle_ranking.csv", index=False)

    topk_compare_rows = []
    for endpoint in ["mechanism_admissible", "primary_only"]:
        tr = true_topk_summary[
            (true_topk_summary["endpoint"] == endpoint)
            & (true_topk_summary["strategy"] == "Supervised_Arbitration")
        ]
        sh = shuffle_topk_summary[
            (shuffle_topk_summary["endpoint"] == endpoint)
            & (shuffle_topk_summary["strategy"] == "Label_Shuffled_Arbitration")
        ]
        if len(tr) == 1 and len(sh) == 1:
            a, b = tr.iloc[0], sh.iloc[0]
            for metric in ["precision_at_k", "truth_enrichment", "true_edge_retention", "nontruth_selection_rate"]:
                topk_compare_rows.append({
                    "endpoint": endpoint,
                    "metric": metric,
                    "true_mean": a[f"{metric}_mean"],
                    "true_sd": a[f"{metric}_std"],
                    "shuffle_mean": b[f"{metric}_mean"],
                    "shuffle_sd": b[f"{metric}_std"],
                    "delta_true_minus_shuffle": a[f"{metric}_mean"] - b[f"{metric}_mean"],
                })
    topk_compare = pd.DataFrame(topk_compare_rows)
    topk_compare.to_csv(cdir / "true_vs_shuffle_topk.csv", index=False)

    # Paper-friendly compact tables.
    paper_rank_rows = []
    for _, r in pd.concat([true_rank_summary, shuffle_rank_summary], ignore_index=True).iterrows():
        paper_rank_rows.append({
            "strategy": r["strategy"],
            "AUROC": fmt_mean_sd(r["auroc_mean"], r["auroc_std"]),
            "AUPRC": fmt_mean_sd(r["auprc_mean"], r["auprc_std"]),
            "AUPRC / prevalence": fmt_mean_sd(r["auprc_over_prevalence_mean"], r["auprc_over_prevalence_std"], suffix="×"),
        })
    paper_rank = pd.DataFrame(paper_rank_rows)
    paper_rank.to_csv(cdir / "ranking_paper_mean_std.csv", index=False)

    paper_topk_rows = []
    combined_topk = pd.concat([true_topk_summary, shuffle_topk_summary], ignore_index=True)
    for _, r in combined_topk.iterrows():
        paper_topk_rows.append({
            "endpoint": r["endpoint"],
            "strategy": r["strategy"],
            "Precision@K": fmt_mean_sd(r["precision_at_k_mean"], r["precision_at_k_std"], percent=True),
            "Truth enrichment": fmt_mean_sd(r["truth_enrichment_mean"], r["truth_enrichment_std"], suffix="×"),
            "True-edge retention": fmt_mean_sd(r["true_edge_retention_mean"], r["true_edge_retention_std"], percent=True),
            "Nontruth selection": fmt_mean_sd(r["nontruth_selection_rate_mean"], r["nontruth_selection_rate_std"], percent=True),
        })
    paper_topk = pd.DataFrame(paper_topk_rows)
    paper_topk.to_csv(cdir / "topk_paper_mean_std.csv", index=False)
    paper_topk[paper_topk["endpoint"] == "primary_only"].to_csv(
        cdir / "primary_topk_paper_mean_std.csv", index=False
    )

    # Input manifest.
    manifest_df = pd.DataFrame(input_manifest).drop_duplicates(subset=["path"])
    manifest_df["exists"] = manifest_df["path"].map(lambda x: Path(x).exists())
    manifest_df["size_bytes"] = manifest_df["path"].map(
        lambda x: Path(x).stat().st_size if Path(x).exists() else np.nan
    )
    if args.hash_inputs:
        manifest_df["sha256"] = manifest_df["path"].map(
            lambda x: sha256_file(Path(x)) if Path(x).exists() else None
        )
    manifest_df.to_csv(out / "input_manifest.csv", index=False)

    run_manifest = {
        "status": "PASSED",
        "step": "Step410B",
        "version": VERSION,
        "created_at_utc": utc_now(),
        "scientific_mode": "READ_ONLY_ROBUSTNESS_CHECK_FOR_SUPERVISED_ARBITRATION",
        "base_step410_script": str(base_script),
        "base_step410_output": str(step410_output),
        "synthetic_root": str(synthetic_root),
        "truth_universe": str(truth_path),
        "output_root": str(out),
        "formal_methods": list(base.EXPECTED_METHODS),
        "split": {"development": [0], "formal_holdout": [1,2,3,4]},
        "shuffle_control": {
            "shuffle_reps_per_outer_seed": int(args.shuffle_reps),
            "shuffle_base_seed": int(args.shuffle_base_seed),
            "preserve_positive_count": True,
            "classifier": "GradientBoostingClassifier",
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "random_state": 42,
            "hyperparameter_tuning": False,
        },
        "truth_firewall": {
            "development_truth_available_to_shuffle_training": True,
            "holdout_truth_read_before_shuffle_prediction_file_written": False,
            "shuffle_truth_blind_prediction_file": str(shuffle_pred_path),
            "upstream_results_modified": False,
        },
        "orientation_qc": {
            "definition": "implementation check: low-is-good native rank -> high-is-good within-method percentile",
            "hard_fail_count": int((orient["status"] == "FAIL").sum()),
            "structural_na_count": int((orient["status"] == "STRUCTURAL_NA").sum()),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }
    (out / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Summary.
    true_training_path = step410_output / "model_training_summary.csv"
    true_training = pd.read_csv(true_training_path)
    true_train_auc = float(pd.to_numeric(true_training["development_train_auroc_descriptive_only"], errors="coerce").mean())
    true_train_auprc = float(pd.to_numeric(true_training["development_train_auprc_descriptive_only"], errors="coerce").mean())

    lines = [
        f"# Step410B Arbitration Robustness Check v{VERSION}",
        "",
        "- Status: **PASS**",
        f"- Shuffle repetitions per outer seed: **{args.shuffle_reps}**",
        "- Outer seeds: **5**",
        "- Development: condition 0",
        "- Formal holdout: conditions 1–4",
        "- Holdout truth read before shuffled predictions were persisted: **No**",
        "- Upstream audit / Policy-v2 / Step410 formal results modified: **No**",
        "",
        "## Feature orientation QC",
        "",
        f"- Hard orientation failures: **{int((orient['status']=='FAIL').sum())}**",
        f"- Structural N/A units: **{int((orient['status']=='STRUCTURAL_NA').sum())}**",
        "",
        osum.to_markdown(index=False),
        "",
        "## Development fit sanity",
        "",
        f"- True-label Step410 training AUROC (mean over 5 seeds): **{true_train_auc:.4f}**",
        f"- True-label Step410 training AUPRC (mean over 5 seeds): **{true_train_auprc:.4f}**",
        f"- Label-shuffle training AUROC: **{train_summary['shuffle_train_auroc_mean']:.4f} ± {train_summary['shuffle_train_auroc_std']:.4f}**",
        f"- Label-shuffle training AUPRC: **{train_summary['shuffle_train_auprc_mean']:.4f} ± {train_summary['shuffle_train_auprc_std']:.4f}**",
        "",
        "## Holdout ranking robustness",
        "",
        paper_rank.to_markdown(index=False),
        "",
        "## Capacity-matched Top-K robustness",
        "",
        paper_topk.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        "Step410B tests whether Step410's cross-condition failure is compatible with development overfitting / non-transfer rather than a feature-orientation bug. Label-shuffle results are a null control and are not a replacement baseline for the main manuscript table.",
        "",
        "The orientation QC proves the implemented rank-to-percentile direction is monotone. It does not independently establish that every upstream method's named rank field has a biologically meaningful common calibration.",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 100)
    print("[Step410B PASS] Arbitration robustness checks")
    print("\n[Orientation]")
    print(osum.to_string(index=False))
    print("\n[Ranking]")
    print(paper_rank.to_string(index=False))
    print("\n[Primary Top-K]")
    print(paper_topk[paper_topk["endpoint"] == "primary_only"].to_string(index=False))
    print("\n[OUTPUT]", out)
    print("=" * 100)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Step410B robustness checks for supervised score arbitration"
    )
    p.add_argument("command", choices=["preflight", "run"], nargs="?", default="run")
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--base-step410-script", type=Path, default=DEFAULT_BASE_SCRIPT)
    p.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    p.add_argument("--truth-universe", type=Path, default=DEFAULT_TRUTH_UNIVERSE)
    p.add_argument("--step410-output", type=Path, default=DEFAULT_STEP410_OUTPUT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--shuffle-reps", type=int, default=100)
    p.add_argument("--expected-seed-count", type=int, default=5, help="Require this many outer seeds")
    p.add_argument("--shuffle-base-seed", type=int, default=2024)
    p.add_argument("--hash-inputs", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.shuffle_reps < 1:
        raise ValueError("--shuffle-reps must be >= 1")
    base_script, synthetic_root, truth_path, step410_output, output_root = base_paths(args)
    base = load_step410_module(base_script)
    run(args)


if __name__ == "__main__":
    main()
