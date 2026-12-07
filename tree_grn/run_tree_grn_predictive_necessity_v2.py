#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""R5-3C: stricter Tree-GRN predictive-necessity pilot.

Key corrections relative to the first pilot:
1. Candidate rediscovery is measured from models trained only on each CV
   training fold.
2. Matched controls are near-boundary regulators ranked 4-25 in the
   training-fold model, rather than weak regulators ranked >=50 in the
   full-data network.
3. Candidates and controls use the same number of held-out permutation repeats.
4. Direction is not used here; this stage audits predictive necessity only.

This remains a post-selection audit of a fixed baseline candidate set. It does
not establish causal regulation or biological truth.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold


VALID_METHODS = {"genie3", "grnboost2"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def save_json(payload: dict[str, Any], path: Path) -> None:
    def convert(value: Any):
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        return str(value)

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=convert,
        ),
        encoding="utf-8",
    )


def load_expression(
    expression_csv: Path,
    labels_csv: Path,
    subtype: int,
    variance_tol: float,
) -> pd.DataFrame:
    expression_raw = pd.read_csv(expression_csv)
    if "sample_id" not in expression_raw.columns:
        expression_raw = expression_raw.rename(
            columns={str(expression_raw.columns[0]): "sample_id"}
        )

    labels = pd.read_csv(labels_csv)
    required = {"sample_id", "subtype"}
    missing = sorted(required.difference(labels.columns))
    if missing:
        raise ValueError(
            "Label table missing columns: " + ", ".join(missing)
        )

    expression_ids = expression_raw["sample_id"].astype(str)
    label_ids = labels["sample_id"].astype(str)
    if expression_ids.tolist() != label_ids.tolist():
        raise ValueError(
            "Expression and label sample orders differ."
        )

    labels = labels.copy()
    labels["subtype"] = pd.to_numeric(
        labels["subtype"], errors="raise"
    ).astype(int)

    mask = labels["subtype"].eq(int(subtype))
    if not mask.any():
        raise ValueError(f"Subtype {subtype} has no samples.")

    selected = expression_raw.loc[
        mask.to_numpy()
    ].reset_index(drop=True)
    sample_ids = selected["sample_id"].astype(str)

    expression = selected.drop(
        columns=["sample_id"]
    ).apply(pd.to_numeric, errors="coerce")
    expression.index = sample_ids
    expression.index.name = "sample_id"

    if expression.isna().any().any():
        raise ValueError("Expression contains NaN/non-numeric values.")
    if not np.isfinite(expression.to_numpy()).all():
        raise ValueError("Expression contains Inf values.")
    if expression.columns.duplicated().any():
        raise ValueError("Duplicate gene names.")

    variances = expression.var(axis=0, ddof=0)
    zero = variances[variances <= float(variance_tol)]
    if len(zero):
        raise ValueError(
            "Subtype-zero-variance genes remain: "
            + ", ".join(zero.index.tolist()[:30])
        )

    return expression


def load_candidates(
    baseline_dir: Path,
    method: str,
    subtype: int,
    candidate_k: int,
) -> pd.DataFrame:
    parquet = baseline_dir / "candidate_edges_per_target.parquet"
    csv = baseline_dir / "candidate_edges_per_target.csv"

    if parquet.exists():
        table = pd.read_parquet(parquet)
    elif csv.exists():
        table = pd.read_csv(csv, low_memory=False)
    else:
        raise FileNotFoundError(csv)

    required = {
        "regulator",
        "target",
        "rank_within_target",
        "importance_target_normalized",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(
            "Candidate table missing columns: "
            + ", ".join(missing)
        )

    if "method" in table.columns:
        observed = set(
            table["method"].astype(str).str.lower()
        )
        if observed != {method}:
            raise ValueError(
                f"Candidate method mismatch: {observed}"
            )

    if "subtype" in table.columns:
        observed = set(
            pd.to_numeric(
                table["subtype"], errors="raise"
            ).astype(int)
        )
        if observed != {int(subtype)}:
            raise ValueError(
                f"Candidate subtype mismatch: {observed}"
            )

    table = table[
        pd.to_numeric(
            table["rank_within_target"], errors="raise"
        ).astype(int)
        <= int(candidate_k)
    ].copy()

    table["regulator"] = table["regulator"].astype(str)
    table["target"] = table["target"].astype(str)
    table["edge_key"] = (
        table["regulator"] + "__TO__" + table["target"]
    )

    if table.duplicated(["regulator", "target"]).any():
        raise ValueError("Duplicate candidate directed edges.")

    expected = int(table["target"].nunique()) * int(candidate_k)
    if len(table) != expected:
        raise ValueError(
            f"Candidate count={len(table)}, expected={expected}."
        )

    return table.sort_values(
        ["target", "rank_within_target", "regulator"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_model(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    early_stop_window_length: int,
):
    from arboreto.core import (
        RF_KWARGS,
        SGBM_KWARGS,
        fit_model,
    )

    if method == "genie3":
        return fit_model(
            regressor_type="RF",
            regressor_kwargs=dict(RF_KWARGS),
            tf_matrix=X_train,
            target_gene_expression=y_train,
            seed=int(seed),
        )

    if method == "grnboost2":
        return fit_model(
            regressor_type="GBM",
            regressor_kwargs=dict(SGBM_KWARGS),
            tf_matrix=X_train,
            target_gene_expression=y_train,
            early_stop_window_length=int(
                early_stop_window_length
            ),
            seed=int(seed),
        )

    raise ValueError(method)


def feature_ranking(
    model,
    feature_names: list[str],
) -> pd.DataFrame:
    importances = np.asarray(
        model.feature_importances_,
        dtype=float,
    )
    if len(importances) != len(feature_names):
        raise ValueError(
            "Feature importance length differs from feature names."
        )

    ranking = pd.DataFrame({
        "regulator": feature_names,
        "training_importance": importances,
    })
    ranking = ranking.sort_values(
        ["training_importance", "regulator"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking["training_rank"] = np.arange(
        1,
        len(ranking) + 1,
        dtype=int,
    )
    return ranking


def permutation_effect(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_index: int,
    baseline_mse: float,
    target_variance: float,
    repeats: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(int(seed))
    raw_effects = []
    normalized_effects = []

    for _ in range(int(repeats)):
        perturbed = X_test.copy()
        perturbed[:, feature_index] = rng.permutation(
            perturbed[:, feature_index]
        )
        prediction = model.predict(perturbed)
        permuted_mse = float(
            mean_squared_error(y_test, prediction)
        )
        effect = permuted_mse - float(baseline_mse)
        raw_effects.append(effect)
        normalized_effects.append(
            effect / max(float(target_variance), 1e-15)
        )

    return {
        "mse_increase_mean": float(
            np.mean(raw_effects)
        ),
        "mse_increase_std": float(
            np.std(raw_effects, ddof=0)
        ),
        "normalized_effect_mean": float(
            np.mean(normalized_effects)
        ),
        "normalized_effect_std": float(
            np.std(normalized_effects, ddof=0)
        ),
        "positive_permutation_rate": float(
            np.mean(np.asarray(raw_effects) > 0)
        ),
    }


def audit_target(
    target: str,
    expression: pd.DataFrame,
    target_candidates: pd.DataFrame,
    method: str,
    subtype: int,
    base_seed: int,
    cv_splits: int,
    permutation_repeats: int,
    control_rank_start: int,
    control_rank_end: int,
    rediscovery_k: int,
    early_stop_window_length: int,
) -> dict[str, list[dict[str, Any]]]:
    genes = list(expression.columns)
    feature_names = [
        gene for gene in genes if gene != target
    ]
    feature_to_index = {
        gene: index
        for index, gene in enumerate(feature_names)
    }

    X = expression[feature_names].to_numpy(dtype=float)
    y = expression[target].to_numpy(dtype=float)

    candidate_regulators = (
        target_candidates["regulator"]
        .astype(str)
        .tolist()
    )
    candidate_set = set(candidate_regulators)

    kfold = KFold(
        n_splits=int(cv_splits),
        shuffle=True,
        random_state=int(
            base_seed + subtype * 1009 + genes.index(target)
        ),
    )

    target_rows = []
    candidate_rows = []
    control_rows = []

    for fold, (train_idx, test_idx) in enumerate(
        kfold.split(X)
    ):
        model_seed = (
            int(base_seed)
            + int(subtype) * 100_003
            + genes.index(target) * 1009
            + fold * 97
        )
        model = build_model(
            method=method,
            X_train=X[train_idx],
            y_train=y[train_idx],
            seed=model_seed,
            early_stop_window_length=(
                early_stop_window_length
            ),
        )

        ranking = feature_ranking(
            model,
            feature_names,
        )
        rank_lookup = dict(
            zip(
                ranking["regulator"],
                ranking["training_rank"],
            )
        )
        importance_lookup = dict(
            zip(
                ranking["regulator"],
                ranking["training_importance"],
            )
        )

        control_pool = ranking[
            ranking["training_rank"].between(
                int(control_rank_start),
                int(control_rank_end),
                inclusive="both",
            )
            & ~ranking["regulator"].isin(candidate_set)
        ]["regulator"].astype(str).tolist()

        if len(control_pool) < 10:
            raise ValueError(
                f"Target {target}, fold {fold}: only "
                f"{len(control_pool)} near-boundary controls."
            )

        baseline_prediction = model.predict(X[test_idx])
        baseline_mse = float(
            mean_squared_error(
                y[test_idx],
                baseline_prediction,
            )
        )
        baseline_r2 = float(
            r2_score(
                y[test_idx],
                baseline_prediction,
            )
        )
        target_variance = float(
            np.var(y[test_idx], ddof=0)
        )

        target_rows.append({
            "method": method,
            "subtype": int(subtype),
            "target": target,
            "fold": int(fold),
            "baseline_mse": baseline_mse,
            "baseline_r2": baseline_r2,
            "target_variance": target_variance,
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "model_seed": int(model_seed),
            "trained_estimators": int(
                len(model.estimators_)
            ),
            "control_pool_size": int(len(control_pool)),
        })

        control_effect_lookup = {}
        for control_position, control in enumerate(
            control_pool
        ):
            effect = permutation_effect(
                model=model,
                X_test=X[test_idx],
                y_test=y[test_idx],
                feature_index=feature_to_index[control],
                baseline_mse=baseline_mse,
                target_variance=target_variance,
                repeats=permutation_repeats,
                seed=(
                    model_seed
                    + 2_000_003
                    + control_position * 1009
                ),
            )
            control_effect_lookup[control] = effect[
                "normalized_effect_mean"
            ]
            control_rows.append({
                "method": method,
                "subtype": int(subtype),
                "target": target,
                "fold": int(fold),
                "control_regulator": control,
                "control_training_rank": int(
                    rank_lookup[control]
                ),
                "control_training_importance": float(
                    importance_lookup[control]
                ),
                **effect,
            })

        control_effects = np.asarray(
            list(control_effect_lookup.values()),
            dtype=float,
        )
        control_q90 = float(
            np.quantile(control_effects, 0.90)
        )
        control_mean = float(np.mean(control_effects))
        control_median = float(np.median(control_effects))
        control_std = float(
            np.std(control_effects, ddof=0)
        )

        for candidate_position, row in enumerate(
            target_candidates.itertuples(index=False)
        ):
            regulator = str(row.regulator)
            effect = permutation_effect(
                model=model,
                X_test=X[test_idx],
                y_test=y[test_idx],
                feature_index=feature_to_index[regulator],
                baseline_mse=baseline_mse,
                target_variance=target_variance,
                repeats=permutation_repeats,
                seed=(
                    model_seed
                    + 1_000_003
                    + candidate_position * 1009
                ),
            )
            candidate_effect = float(
                effect["normalized_effect_mean"]
            )
            empirical_p = float(
                (
                    1
                    + np.sum(
                        control_effects >= candidate_effect
                    )
                )
                / (1 + len(control_effects))
            )

            candidate_rows.append({
                "method": method,
                "subtype": int(subtype),
                "target": target,
                "regulator": regulator,
                "edge_key": (
                    f"{regulator}__TO__{target}"
                ),
                "fold": int(fold),
                "baseline_candidate_rank": int(
                    row.rank_within_target
                ),
                "training_fold_rank": int(
                    rank_lookup[regulator]
                ),
                "training_fold_importance": float(
                    importance_lookup[regulator]
                ),
                "rediscovered_top_k": bool(
                    rank_lookup[regulator]
                    <= int(rediscovery_k)
                ),
                "control_count": int(len(control_effects)),
                "control_effect_mean": control_mean,
                "control_effect_median": control_median,
                "control_effect_std": control_std,
                "control_effect_q90": control_q90,
                "effect_above_control_mean": (
                    candidate_effect - control_mean
                ),
                "effect_above_control_q90": (
                    candidate_effect - control_q90
                ),
                "candidate_above_control_q90": bool(
                    candidate_effect > control_q90
                ),
                "fold_empirical_p": empirical_p,
                **effect,
            })

    return {
        "target_rows": target_rows,
        "candidate_rows": candidate_rows,
        "control_rows": control_rows,
    }


def assign_status(
    row: pd.Series,
) -> tuple[str, list[str]]:
    warnings: list[str] = []

    if row["baseline_cv_r2_mean"] <= 0:
        warnings.append(
            "TARGET_PREDICTION_NOT_GENERALIZABLE"
        )
        return (
            "INSUFFICIENT_PREDICTIVE_EVIDENCE_V2",
            warnings,
        )

    if row["training_fold_rediscovery_rate"] < 0.60:
        warnings.append(
            "TRAINING_FOLD_REDISCOVERY_LOW"
        )
    if row["candidate_positive_fold_rate"] < 0.80:
        warnings.append(
            "FOLD_EFFECT_INCONSISTENT"
        )
    if row["candidate_above_control_q90_fold_rate"] < 0.60:
        warnings.append(
            "NOT_ABOVE_NEAR_BOUNDARY_CONTROLS"
        )
    if row["pooled_empirical_p"] > 0.05:
        warnings.append(
            "MATCHED_CONTROL_NOT_SIGNIFICANT"
        )
    if row["normalized_effect_mean"] <= 0:
        warnings.append(
            "CANDIDATE_EFFECT_NONPOSITIVE"
        )

    strong = (
        row["training_fold_rediscovery_rate"] >= 0.60
        and row["candidate_positive_fold_rate"] >= 0.80
        and row[
            "candidate_above_control_q90_fold_rate"
        ] >= 0.60
        and row["pooled_empirical_p"] <= 0.05
        and row["normalized_effect_mean"] > 0
    )
    moderate = (
        row["training_fold_rediscovery_rate"] >= 0.40
        and row["candidate_positive_fold_rate"] >= 0.60
        and row[
            "candidate_above_control_q90_fold_rate"
        ] >= 0.40
        and row["pooled_empirical_p"] <= 0.10
        and row["normalized_effect_mean"] > 0
    )

    if strong:
        return "STRONG_PREDICTIVE_NECESSITY_V2", warnings
    if moderate:
        return "MODERATE_PREDICTIVE_NECESSITY_V2", warnings
    return "WEAK_PREDICTIVE_NECESSITY_V2", warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=sorted(VALID_METHODS),
        required=True,
    )
    parser.add_argument("--subtype", type=int, default=0)
    parser.add_argument(
        "--expression_csv",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--baseline_dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--metrics_v2_csv",
        type=Path,
        default=None,
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--candidate_k", type=int, default=3)
    parser.add_argument("--rediscovery_k", type=int, default=5)
    parser.add_argument("--base_seed", type=int, default=2024)
    parser.add_argument("--cv_splits", type=int, default=5)
    parser.add_argument(
        "--permutation_repeats",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--control_rank_start",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--control_rank_end",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--early_stop_window_length",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--variance_tol",
        type=float,
        default=1e-12,
    )
    parser.add_argument("--n_jobs", type=int, default=4)
    args = parser.parse_args()

    if args.cv_splits < 3:
        raise ValueError("Use at least 3 CV folds.")
    if args.control_rank_start <= args.candidate_k:
        raise ValueError(
            "Controls must begin below the baseline candidate range."
        )
    if args.control_rank_end <= args.control_rank_start:
        raise ValueError(
            "control_rank_end must exceed control_rank_start."
        )

    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    baseline_dir = args.baseline_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    expression = load_expression(
        expression_csv,
        labels_csv,
        args.subtype,
        args.variance_tol,
    )
    candidates = load_candidates(
        baseline_dir,
        args.method,
        args.subtype,
        args.candidate_k,
    )

    targets = sorted(
        candidates["target"].unique().tolist()
    )
    started = time.time()

    results = Parallel(
        n_jobs=int(args.n_jobs),
        backend="loky",
        verbose=10,
    )(
        delayed(audit_target)(
            target=target,
            expression=expression,
            target_candidates=candidates[
                candidates["target"].eq(target)
            ].copy(),
            method=args.method,
            subtype=args.subtype,
            base_seed=args.base_seed,
            cv_splits=args.cv_splits,
            permutation_repeats=args.permutation_repeats,
            control_rank_start=args.control_rank_start,
            control_rank_end=args.control_rank_end,
            rediscovery_k=args.rediscovery_k,
            early_stop_window_length=(
                args.early_stop_window_length
            ),
        )
        for target in targets
    )

    target_folds = pd.DataFrame([
        row
        for result in results
        for row in result["target_rows"]
    ])
    candidate_folds = pd.DataFrame([
        row
        for result in results
        for row in result["candidate_rows"]
    ])
    control_folds = pd.DataFrame([
        row
        for result in results
        for row in result["control_rows"]
    ])

    target_folds.to_csv(
        out_dir / "target_cv_metrics_v2.csv",
        index=False,
    )
    candidate_folds.to_csv(
        out_dir / "candidate_fold_metrics_v2.csv",
        index=False,
    )
    control_folds.to_parquet(
        out_dir / "near_boundary_control_metrics_v2.parquet",
        index=False,
    )
    control_folds.head(5000).to_csv(
        out_dir / "near_boundary_control_metrics_v2_preview.csv",
        index=False,
    )

    target_summary = (
        target_folds.groupby("target", sort=False)
        .agg(
            baseline_cv_r2_mean=("baseline_r2", "mean"),
            baseline_cv_r2_std=("baseline_r2", "std"),
            baseline_cv_mse_mean=("baseline_mse", "mean"),
            trained_estimators_mean=(
                "trained_estimators", "mean"
            ),
        )
        .reset_index()
    )
    target_summary["baseline_cv_r2_std"] = (
        target_summary["baseline_cv_r2_std"]
        .fillna(0.0)
    )

    candidate_summary = (
        candidate_folds.groupby(
            ["regulator", "target", "edge_key"],
            sort=False,
        )
        .agg(
            baseline_candidate_rank=(
                "baseline_candidate_rank", "first"
            ),
            training_fold_rank_mean=(
                "training_fold_rank", "mean"
            ),
            training_fold_rank_std=(
                "training_fold_rank", "std"
            ),
            training_fold_rediscovery_rate=(
                "rediscovered_top_k", "mean"
            ),
            normalized_effect_mean=(
                "normalized_effect_mean", "mean"
            ),
            normalized_effect_std_across_folds=(
                "normalized_effect_mean", "std"
            ),
            candidate_positive_fold_rate=(
                "normalized_effect_mean",
                lambda values: float(
                    np.mean(np.asarray(values) > 0)
                ),
            ),
            candidate_above_control_q90_fold_rate=(
                "candidate_above_control_q90", "mean"
            ),
            effect_above_control_mean=(
                "effect_above_control_mean", "mean"
            ),
            effect_above_control_q90_mean=(
                "effect_above_control_q90", "mean"
            ),
            mean_fold_empirical_p=(
                "fold_empirical_p", "mean"
            ),
        )
        .reset_index()
    )

    for column in [
        "training_fold_rank_std",
        "normalized_effect_std_across_folds",
    ]:
        candidate_summary[column] = (
            candidate_summary[column].fillna(0.0)
        )

    pooled_rows = []
    for edge_key, candidate_group in candidate_folds.groupby(
        "edge_key",
        sort=False,
    ):
        target = str(candidate_group["target"].iloc[0])
        candidate_effects = candidate_group[
            "normalized_effect_mean"
        ].to_numpy(dtype=float)
        controls = control_folds[
            control_folds["target"].eq(target)
        ]["normalized_effect_mean"].to_numpy(dtype=float)
        candidate_effect = float(
            np.mean(candidate_effects)
        )
        pooled_p = float(
            (
                1
                + np.sum(controls >= candidate_effect)
            )
            / (1 + len(controls))
        )
        pooled_rows.append({
            "edge_key": edge_key,
            "pooled_control_observations": int(
                len(controls)
            ),
            "pooled_control_effect_mean": float(
                np.mean(controls)
            ),
            "pooled_control_effect_median": float(
                np.median(controls)
            ),
            "pooled_control_effect_q90": float(
                np.quantile(controls, 0.90)
            ),
            "pooled_empirical_p": pooled_p,
            "candidate_effect_percentile_vs_controls": float(
                np.mean(controls < candidate_effect)
            ),
        })
    pooled_summary = pd.DataFrame(pooled_rows)

    audited = (
        candidate_summary
        .merge(
            target_summary,
            on="target",
            how="left",
            validate="many_to_one",
        )
        .merge(
            pooled_summary,
            on="edge_key",
            how="left",
            validate="one_to_one",
        )
    )

    statuses = []
    warnings = []
    for _, row in audited.iterrows():
        status, warning_codes = assign_status(row)
        statuses.append(status)
        warnings.append(";".join(warning_codes))

    audited.insert(0, "dataset", "BRCA")
    audited.insert(1, "subtype", int(args.subtype))
    audited.insert(2, "method", args.method)
    audited["predictive_necessity_status_v2_provisional"] = (
        statuses
    )
    audited["warning_codes_v2"] = warnings
    audited["causal_interpretation_allowed"] = False
    audited["control_design"] = (
        f"TRAINING_FOLD_RANK_{args.control_rank_start}_"
        f"TO_{args.control_rank_end}"
    )

    if args.metrics_v2_csv is not None:
        metrics_path = args.metrics_v2_csv.resolve()
        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)
        stability = pd.read_csv(
            metrics_path,
            low_memory=False,
        )
        required = {
            "edge_key",
            "stability_tier_v2_provisional",
        }
        missing = sorted(
            required.difference(stability.columns)
        )
        if missing:
            raise ValueError(
                "Stability V2 table missing columns: "
                + ", ".join(missing)
            )

        audited = audited.merge(
            stability[
                [
                    "edge_key",
                    "stability_tier_v2_provisional",
                    "warning_codes_v2",
                ]
            ].rename(columns={
                "warning_codes_v2": (
                    "stability_warning_codes_v2"
                ),
            }),
            on="edge_key",
            how="left",
            validate="one_to_one",
        )

        combined = []
        for row in audited.itertuples(index=False):
            stability_tier = str(
                row.stability_tier_v2_provisional
            )
            necessity = str(
                row.predictive_necessity_status_v2_provisional
            )

            if necessity == (
                "INSUFFICIENT_PREDICTIVE_EVIDENCE_V2"
            ):
                status = (
                    "INSUFFICIENT_EVIDENCE_PREVIEW_V2"
                )
            elif (
                stability_tier
                == "HIGH_STABILITY_V2_PROVISIONAL"
                and necessity
                == "STRONG_PREDICTIVE_NECESSITY_V2"
            ):
                status = (
                    "HIGH_NATIVE_RELIABILITY_PREVIEW_V2"
                )
            elif (
                stability_tier
                in {
                    "HIGH_STABILITY_V2_PROVISIONAL",
                    "INTERMEDIATE_STABILITY_V2_PROVISIONAL",
                }
                and necessity
                in {
                    "STRONG_PREDICTIVE_NECESSITY_V2",
                    "MODERATE_PREDICTIVE_NECESSITY_V2",
                }
            ):
                status = (
                    "INTERMEDIATE_NATIVE_RELIABILITY_PREVIEW_V2"
                )
            else:
                status = (
                    "LOW_NATIVE_RELIABILITY_PREVIEW_V2"
                )
            combined.append(status)

        audited["combined_native_status_preview_v2"] = combined
        audited["combined_status_calibrated"] = False

    audited.to_parquet(
        out_dir / "predictive_necessity_audited_edges_v2.parquet",
        index=False,
    )
    audited.to_csv(
        out_dir / "predictive_necessity_audited_edges_v2.csv",
        index=False,
    )

    necessity_counts = (
        audited[
            "predictive_necessity_status_v2_provisional"
        ]
        .value_counts()
        .rename_axis("necessity_status_v2")
        .reset_index(name="edge_count")
    )

    combined_counts = None
    if "combined_native_status_preview_v2" in audited.columns:
        combined_counts = (
            audited[
                "combined_native_status_preview_v2"
            ]
            .value_counts()
            .rename_axis("combined_status_preview_v2")
            .reset_index(name="edge_count")
        )

    elapsed = time.time() - started
    diagnostics = {
        "status": "COMPLETED",
        "dataset": "BRCA",
        "method": args.method,
        "subtype": int(args.subtype),
        "n_samples": int(expression.shape[0]),
        "n_genes": int(expression.shape[1]),
        "targets": int(len(targets)),
        "candidate_edges": int(len(audited)),
        "cv_splits": int(args.cv_splits),
        "permutation_repeats": int(
            args.permutation_repeats
        ),
        "control_rank_start": int(
            args.control_rank_start
        ),
        "control_rank_end": int(
            args.control_rank_end
        ),
        "rediscovery_k": int(args.rediscovery_k),
        "elapsed_seconds": float(elapsed),
        "target_cv_r2_positive_count": int(
            target_summary["baseline_cv_r2_mean"]
            .gt(0)
            .sum()
        ),
        "target_cv_r2_nonpositive_count": int(
            target_summary["baseline_cv_r2_mean"]
            .le(0)
            .sum()
        ),
        "necessity_status_distribution_v2": {
            str(row.necessity_status_v2): int(
                row.edge_count
            )
            for row in necessity_counts.itertuples(index=False)
        },
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "arboreto": package_version("arboreto"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "scikit_learn": package_version("scikit-learn"),
            "joblib": package_version("joblib"),
        },
        "inputs": {
            "expression_csv": str(expression_csv),
            "expression_sha256": sha256_file(
                expression_csv
            ),
            "labels_csv": str(labels_csv),
            "labels_sha256": sha256_file(labels_csv),
            "baseline_dir": str(baseline_dir),
        },
    }
    save_json(
        diagnostics,
        out_dir / "predictive_necessity_diagnostics_v2.json",
    )

    report = [
        "# Tree-GRN Predictive-Necessity Pilot V2",
        "",
        f"- Dataset: `BRCA`",
        f"- Method: `{args.method}`",
        f"- Subtype: `{args.subtype}`",
        f"- Samples: `{expression.shape[0]}`",
        f"- Genes: `{expression.shape[1]}`",
        f"- Candidate edges: `{len(audited)}`",
        f"- CV folds: `{args.cv_splits}`",
        f"- Permutation repeats: `{args.permutation_repeats}`",
        (
            f"- Matched control training ranks: "
            f"`{args.control_rank_start}-{args.control_rank_end}`"
        ),
        (
            f"- Candidate rediscovery threshold: "
            f"`Top-{args.rediscovery_k}`"
        ),
        (
            f"- Targets with mean held-out R2 > 0: "
            f"`{diagnostics['target_cv_r2_positive_count']}`"
        ),
        (
            f"- Targets with mean held-out R2 <= 0: "
            f"`{diagnostics['target_cv_r2_nonpositive_count']}`"
        ),
        f"- Runtime seconds: `{elapsed:.3f}`",
        "",
        "## Predictive-necessity V2 distribution",
        "",
        necessity_counts.to_markdown(index=False),
        "",
    ]

    if combined_counts is not None:
        report.extend([
            "## Stability + necessity V2 preview",
            "",
            combined_counts.to_markdown(index=False),
            "",
        ])

    report.extend([
        "## Corrections relative to V1",
        "",
        (
            "- Candidate rediscovery is calculated from each "
            "training-fold model."
        ),
        (
            "- Controls are near-boundary training-fold regulators "
            f"ranked {args.control_rank_start}-{args.control_rank_end}, "
            "not weak regulators from the bottom half."
        ),
        (
            "- Candidate and control features use the same number of "
            "held-out permutation repeats."
        ),
        "",
        "## Important boundaries",
        "",
        (
            "- This remains a post-selection audit of fixed baseline "
            "candidate edges."
        ),
        (
            "- Predictive necessity does not establish causal "
            "regulation or activation/repression sign."
        ),
        (
            "- Statuses remain provisional until injected-false-edge "
            "and synthetic-truth calibration."
        ),
        "",
    ])

    (
        out_dir / "predictive_necessity_summary_v2.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] Predictive-necessity V2 completed.")
    print(f"[OK] Method: {args.method}")
    print(necessity_counts.to_string(index=False))
    if combined_counts is not None:
        print(combined_counts.to_string(index=False))
    print(
        "[OUTPUT] "
        + str(out_dir / "predictive_necessity_summary_v2.md")
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
