#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
)


PROTOCOL = "MULTICANCER_INDEPENDENT_COHORT_TRANSFER_PREFLIGHT_V1_0"

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

STEP355_DIR0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "355_reactome_hallmark_corroboration_v1_1"
)

OUT0 = (
    ROOT0
    / "runs"
    / "fourcancer_mechanism"
    / "370_independent_cohort_transfer_preflight_v1_0"
)

DATASETS = ["GBM", "LGG", "OV"]

EXPECTED_SUBTYPES = {
    "GBM": [0, 1, 2, 3, 4],
    "LGG": [0, 1, 2],
    "OV": [0, 1, 2, 3],
}

EXPECTED_SAMPLE_COUNTS = {
    "GBM": 416,
    "LGG": 451,
    "OV": 291,
}

EXPECTED_FORMAL_GENE_COUNTS = {
    "GBM": 71,
    "LGG": 66,
    "OV": 50,
}

EXPECTED_CANDIDATE_COUNTS = {
    "GBM": 5,
    "LGG": 4,
    "OV": 3,
}

BASE_SEED = 2024
CV_SPLITS = 5
CV_REPEATS = 10
N_PERMUTATIONS = 200


EXTERNAL_COHORTS = [
    {
        "dataset": "GBM",
        "priority": 1,
        "cohort_name": "REMBRANDT",
        "accession": "GSE108474",
        "repository": "NCBI GEO",
        "platform": "Affymetrix HG-U133 Plus 2.0",
        "discovery_independence": "NON_TCGA",
        "planned_sample_filter": "GBM disease state / compatible primary-tumor samples",
        "expression_asset": "GSE108474_REMBRANDT_GeneExpression.txt.gz",
        "metadata_assets": (
            "GSE108474_REMBRANDT_clinical.data.txt.gz|"
            "GSE108474_REMBRANDT_biospecimen_mapping_GEO.txt.gz"
        ),
        "validation_mode": "PREDICT_INTERNAL_SUBTYPE_THEN_TEST_FROZEN_MODULE",
        "notes": (
            "Large independent brain-cancer cohort; processed expression and "
            "clinical/biospecimen supplementary files are available."
        ),
    },
    {
        "dataset": "LGG",
        "priority": 1,
        "cohort_name": "Gravendeel glioma cohort",
        "accession": "GSE16011",
        "repository": "NCBI GEO",
        "platform": "Affymetrix U133 Plus 2.0; custom Entrez-gene CDF",
        "discovery_independence": "NON_TCGA",
        "planned_sample_filter": "WHO lower-grade glioma / grade II-III tumor samples",
        "expression_asset": "GSE16011 series matrix / processed sample tables",
        "metadata_assets": "GSE16011 GEO sample metadata",
        "validation_mode": "PREDICT_INTERNAL_SUBTYPE_THEN_TEST_FROZEN_MODULE",
        "notes": (
            "Independent glioma cohort spanning histologies/grades; explicit "
            "grade/histology filtering is required before LGG validation."
        ),
    },
    {
        "dataset": "OV",
        "priority": 1,
        "cohort_name": "AOCS / Tothill ovarian cohort",
        "accession": "GSE9891",
        "repository": "NCBI GEO",
        "platform": "Affymetrix HG-U133 Plus 2.0",
        "discovery_independence": "NON_TCGA",
        "planned_sample_filter": "ovarian tumor samples with usable expression/metadata",
        "expression_asset": "GSE9891 series matrix / processed sample tables",
        "metadata_assets": "GSE9891_clinical_anns.csv",
        "validation_mode": "PREDICT_INTERNAL_SUBTYPE_THEN_TEST_FROZEN_MODULE",
        "notes": (
            "Independent AOCS cohort profiled to identify ovarian molecular "
            "subtypes; candidate validation will use transferred INTERNAL labels, "
            "not force a mapping to Tothill subtype names."
        ),
    },
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def archive_existing(outdir: Path) -> Path | None:
    if not outdir.exists() or not any(outdir.iterdir()):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dst = (
        outdir.parent
        / "_370_previous_outputs"
        / f"{outdir.name}_{stamp}"
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(outdir), str(dst))
    return dst


def split_genes(x: Any) -> set[str]:
    if x is None:
        return set()
    if isinstance(x, float) and math.isnan(x):
        return set()
    return {
        str(g).strip().upper()
        for g in str(x).split("|")
        if str(g).strip()
    }


def formal_paths(root: Path, ds: str) -> dict[str, Path]:
    base = root / "network_inputs" / ds / "expression_supported_v1"
    return {
        "expression": base / f"{ds}_expression_sample_by_gene.csv",
        "labels": base / f"{ds}_sample_labels.csv",
        "gene_universe": base / f"{ds}_gene_universe.txt",
    }


def read_gene_universe(path: Path, expected: int) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    genes = [
        str(x).strip().upper()
        for x in path.read_text(encoding="utf-8").splitlines()
        if str(x).strip()
    ]
    if len(genes) != expected:
        raise RuntimeError(
            f"{path}: expected {expected} genes, observed={len(genes)}"
        )
    if len(set(genes)) != len(genes):
        raise RuntimeError(f"{path}: duplicate genes")
    return genes


def detect_sample_id_column(
    df: pd.DataFrame,
    gene_cols: set[str] | None = None,
) -> str:
    preferred = [
        "sample_id",
        "sample",
        "barcode",
        "patient_id",
        "id",
    ]
    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }
    for x in preferred:
        if x in lower_map:
            return lower_map[x]

    if gene_cols is not None:
        non_gene = [
            c for c in df.columns
            if str(c).strip().upper() not in gene_cols
        ]
        if len(non_gene) == 1:
            return non_gene[0]

    # Last conservative fallback: first mostly nonnumeric unique column.
    for c in df.columns:
        if df[c].nunique(dropna=False) != len(df):
            continue
        numeric_fraction = (
            pd.to_numeric(df[c], errors="coerce").notna().mean()
        )
        if numeric_fraction < 0.2:
            return c

    raise RuntimeError(
        "Cannot identify sample-id column safely"
    )


def detect_subtype_column(
    labels: pd.DataFrame,
    sample_id_col: str,
) -> str:
    lower_map = {
        str(c).strip().lower(): c
        for c in labels.columns
    }
    for x in ["subtype", "label", "class", "group"]:
        if x in lower_map and lower_map[x] != sample_id_col:
            return lower_map[x]

    others = [
        c for c in labels.columns
        if c != sample_id_col
    ]
    if len(others) == 1:
        return others[0]

    raise RuntimeError(
        "Cannot identify subtype column safely"
    )


def load_expression_and_labels(
    expression_path: Path,
    labels_path: Path,
    genes: list[str],
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    if not expression_path.is_file():
        raise FileNotFoundError(expression_path)
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)

    expr = pd.read_csv(expression_path)
    lab = pd.read_csv(labels_path)

    gene_set = set(genes)
    expr_gene_map = {
        str(c).strip().upper(): c
        for c in expr.columns
        if str(c).strip().upper() in gene_set
    }

    if set(expr_gene_map) != gene_set:
        missing = sorted(gene_set - set(expr_gene_map))
        raise RuntimeError(
            f"Expression missing formal genes: {missing}"
        )

    expr_id = detect_sample_id_column(
        expr,
        gene_cols=gene_set,
    )
    lab_id = detect_sample_id_column(
        lab,
        gene_cols=None,
    )
    subtype_col = detect_subtype_column(
        lab,
        lab_id,
    )

    expr_ids = expr[expr_id].astype(str)
    lab_ids = lab[lab_id].astype(str)

    if expr_ids.duplicated().any():
        raise RuntimeError(
            f"Duplicate expression sample IDs: {expression_path}"
        )
    if lab_ids.duplicated().any():
        raise RuntimeError(
            f"Duplicate label sample IDs: {labels_path}"
        )

    expr2 = pd.DataFrame(
        {
            g: pd.to_numeric(
                expr[
                    expr_gene_map[g]
                ],
                errors="coerce",
            )
            for g in genes
        }
    )
    expr2.insert(
        0,
        "_sample_id",
        expr_ids.values,
    )

    lab2 = pd.DataFrame({
        "_sample_id": lab_ids.values,
        "_subtype": pd.to_numeric(
            lab[subtype_col],
            errors="raise",
        ).astype(int).values,
    })

    merged = expr2.merge(
        lab2,
        on="_sample_id",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(expr2) or len(merged) != len(lab2):
        raise RuntimeError(
            "Expression-label sample alignment is not exact"
        )

    X = merged[genes].copy()
    y = merged["_subtype"].copy()
    X.index = merged["_sample_id"].astype(str)
    y.index = X.index

    if X.isna().any().any():
        raise RuntimeError(
            "NaN detected in formal expression matrix"
        )

    diag = {
        "expression_rows": int(len(expr)),
        "label_rows": int(len(lab)),
        "aligned_rows": int(len(merged)),
        "sample_id_expression": str(expr_id),
        "sample_id_labels": str(lab_id),
        "subtype_column": str(subtype_col),
        "formal_gene_count": int(len(genes)),
    }

    return X, y, diag


def samplewise_rank_normalize(
    X: np.ndarray,
) -> np.ndarray:
    """
    Convert each sample's predictor-gene expression vector to standardized ranks.

    This removes absolute platform scale and uses only within-sample relative
    ordering across NON-CANDIDATE genes.
    """
    X = np.asarray(X, dtype=float)
    out = np.empty_like(X, dtype=float)

    for i in range(X.shape[0]):
        r = rankdata(
            X[i, :],
            method="average",
        )
        mu = float(r.mean())
        sd = float(r.std(ddof=0))
        if sd <= 0:
            out[i, :] = 0.0
        else:
            out[i, :] = (
                r - mu
            ) / sd

    return out


def fit_centroids(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[int],
) -> dict[int, np.ndarray]:
    out = {}
    for c in classes:
        q = X[y == c]
        if len(q) == 0:
            raise RuntimeError(
                f"No training samples for subtype {c}"
            )
        out[c] = q.mean(axis=0)
    return out


def predict_nearest_centroid(
    X: np.ndarray,
    centroids: dict[int, np.ndarray],
    classes: list[int],
) -> np.ndarray:
    C = np.stack(
        [centroids[c] for c in classes],
        axis=0,
    )

    # Euclidean distance in sample-wise rank-normalized feature space.
    # No learned scale/hyperparameter.
    d = (
        (
            X[:, None, :]
            - C[None, :, :]
        ) ** 2
    ).sum(axis=2)

    ix = np.argmin(
        d,
        axis=1,
    )
    return np.asarray(
        [classes[i] for i in ix],
        dtype=int,
    )


def single_cv_predictions(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[int],
    seed: int,
) -> np.ndarray:
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=seed,
    )
    pred = np.full(
        len(y),
        -1,
        dtype=int,
    )

    for train_idx, test_idx in cv.split(X, y):
        centroids = fit_centroids(
            X[train_idx],
            y[train_idx],
            classes,
        )
        pred[test_idx] = predict_nearest_centroid(
            X[test_idx],
            centroids,
            classes,
        )

    if (pred < 0).any():
        raise RuntimeError(
            "OOF predictions incomplete"
        )
    return pred


def repeated_cv(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cv = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,
        n_repeats=CV_REPEATS,
        random_state=BASE_SEED,
    )

    metric_rows = []
    confusion_sum = np.zeros(
        (len(classes), len(classes)),
        dtype=int,
    )

    for fold_i, (train_idx, test_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        centroids = fit_centroids(
            X[train_idx],
            y[train_idx],
            classes,
        )
        pred = predict_nearest_centroid(
            X[test_idx],
            centroids,
            classes,
        )

        metric_rows.append({
            "fold_index": fold_i,
            "macro_f1": float(
                f1_score(
                    y[test_idx],
                    pred,
                    labels=classes,
                    average="macro",
                    zero_division=0,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y[test_idx],
                    pred,
                )
            ),
        })

        confusion_sum += confusion_matrix(
            y[test_idx],
            pred,
            labels=classes,
        )

    metrics = pd.DataFrame(
        metric_rows
    )

    confusion_rows = []
    for i, true_c in enumerate(classes):
        row_total = int(
            confusion_sum[i, :].sum()
        )
        for j, pred_c in enumerate(classes):
            n = int(
                confusion_sum[i, j]
            )
            confusion_rows.append({
                "true_subtype": true_c,
                "predicted_subtype": pred_c,
                "count_across_repeated_cv": n,
                "row_fraction": (
                    n / row_total
                    if row_total
                    else np.nan
                ),
            })

    return metrics, pd.DataFrame(
        confusion_rows
    )


def permutation_test_macro_f1(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[int],
) -> dict[str, Any]:
    obs_pred = single_cv_predictions(
        X,
        y,
        classes,
        seed=BASE_SEED,
    )
    obs = float(
        f1_score(
            y,
            obs_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )

    rng = np.random.default_rng(
        BASE_SEED
    )
    null = []

    for i in range(
        N_PERMUTATIONS
    ):
        yp = rng.permutation(
            y
        )
        pred = single_cv_predictions(
            X,
            yp,
            classes,
            seed=BASE_SEED + i + 1,
        )
        null.append(
            float(
                f1_score(
                    yp,
                    pred,
                    labels=classes,
                    average="macro",
                    zero_division=0,
                )
            )
        )

    null_arr = np.asarray(
        null,
        dtype=float,
    )

    empirical_p = float(
        (
            1
            + np.sum(
                null_arr >= obs
            )
        )
        / (
            1
            + len(
                null_arr
            )
        )
    )

    return {
        "observed_5fold_macro_f1":
            obs,
        "null_macro_f1_mean":
            float(
                null_arr.mean()
            ),
        "null_macro_f1_sd":
            float(
                null_arr.std(
                    ddof=1
                )
            ),
        "null_macro_f1_q95":
            float(
                np.quantile(
                    null_arr,
                    0.95,
                )
            ),
        "empirical_p":
            empirical_p,
        "permutation_count":
            int(
                len(
                    null_arr
                )
            ),
        "signal_detectable_p_le_0_05":
            bool(
                empirical_p <= 0.05
            ),
        "oof_prediction":
            obs_pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT0,
    )
    ap.add_argument(
        "--step355-dir",
        type=Path,
        default=STEP355_DIR0,
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=OUT0,
    )
    ap.add_argument(
        "--archive-incompatible",
        action="store_true",
    )

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    step355_dir = (
        args.step355_dir
        .expanduser()
        .resolve()
    )
    outdir = (
        args.output_dir
        .expanduser()
        .resolve()
    )

    if outdir.exists() and any(
        outdir.iterdir()
    ):
        if not args.archive_incompatible:
            raise RuntimeError(
                f"Output directory is non-empty: {outdir}. "
                "Use --archive-incompatible."
            )
        print(
            "[ARCHIVE]",
            archive_existing(
                outdir
            ),
        )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    step355_manifest_path = (
        step355_dir
        / "run_manifest.json"
    )
    step355_profile_path = (
        step355_dir
        / "04_fourcancer_reactome_hallmark_profile.csv"
    )

    if not step355_manifest_path.is_file():
        raise FileNotFoundError(
            step355_manifest_path
        )
    if not step355_profile_path.is_file():
        raise FileNotFoundError(
            step355_profile_path
        )

    step355_manifest = json.loads(
        step355_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if step355_manifest.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "Step355 is not PASS"
        )

    candidates_all = pd.read_csv(
        step355_profile_path
    )
    candidates = candidates_all[
        candidates_all[
            "dataset"
        ].astype(str).isin(
            DATASETS
        )
    ].copy()

    if len(candidates) != 12:
        raise RuntimeError(
            f"Expected 12 GBM/LGG/OV candidates, observed={len(candidates)}"
        )

    preflight_rows = []
    exclusion_rows = []
    cv_summary_rows = []
    confusion_frames = []
    oof_frames = []
    validation_plan_rows = []
    input_hashes = {}

    for ds in DATASETS:
        p = formal_paths(
            root,
            ds,
        )

        for path in p.values():
            if not path.is_file():
                raise FileNotFoundError(
                    path
                )

        genes = read_gene_universe(
            p["gene_universe"],
            EXPECTED_FORMAL_GENE_COUNTS[
                ds
            ],
        )

        ds_candidates = candidates[
            candidates[
                "dataset"
            ].astype(str).eq(
                ds
            )
        ].copy()

        if len(
            ds_candidates
        ) != EXPECTED_CANDIDATE_COUNTS[
            ds
        ]:
            raise RuntimeError(
                f"{ds}: candidate-count drift "
                f"{len(ds_candidates)} != "
                f"{EXPECTED_CANDIDATE_COUNTS[ds]}"
            )

        candidate_union = set()
        for x in ds_candidates[
            "genes"
        ]:
            candidate_union |= split_genes(
                x
            )

        formal_set = set(
            genes
        )
        outside = sorted(
            candidate_union
            - formal_set
        )
        if outside:
            raise RuntimeError(
                f"{ds}: frozen candidate genes outside "
                f"expression_supported_v1: {outside}"
            )

        predictors = [
            g for g in genes
            if g not in candidate_union
        ]

        if len(predictors) < 10:
            raise RuntimeError(
                f"{ds}: only {len(predictors)} non-candidate predictors remain; "
                "subtype transfer is structurally underdetermined."
            )

        Xdf, yser, load_diag = (
            load_expression_and_labels(
                p["expression"],
                p["labels"],
                genes,
            )
        )

        if len(
            Xdf
        ) != EXPECTED_SAMPLE_COUNTS[
            ds
        ]:
            raise RuntimeError(
                f"{ds}: sample-count drift "
                f"{len(Xdf)} != {EXPECTED_SAMPLE_COUNTS[ds]}"
            )

        classes = sorted(
            yser.astype(int)
            .unique()
            .tolist()
        )

        if classes != EXPECTED_SUBTYPES[
            ds
        ]:
            raise RuntimeError(
                f"{ds}: subtype roster drift: {classes}"
            )

        class_counts = (
            yser.value_counts()
            .sort_index()
            .to_dict()
        )

        Xpred = Xdf[
            predictors
        ].to_numpy(
            dtype=float
        )
        y = yser.to_numpy(
            dtype=int
        )

        Xrank = samplewise_rank_normalize(
            Xpred
        )

        rep_metrics, conf = repeated_cv(
            Xrank,
            y,
            classes,
        )

        perm = permutation_test_macro_f1(
            Xrank,
            y,
            classes,
        )

        repeated_macro_mean = float(
            rep_metrics[
                "macro_f1"
            ].mean()
        )
        repeated_macro_sd = float(
            rep_metrics[
                "macro_f1"
            ].std(
                ddof=1
            )
        )
        repeated_bal_mean = float(
            rep_metrics[
                "balanced_accuracy"
            ].mean()
        )
        repeated_bal_sd = float(
            rep_metrics[
                "balanced_accuracy"
            ].std(
                ddof=1
            )
        )

        transfer_signal = (
            "TRANSFER_SIGNAL_DETECTABLE"
            if perm[
                "signal_detectable_p_le_0_05"
            ]
            else "TRANSFER_SIGNAL_NOT_DETECTABLE"
        )

        cv_summary_rows.append({
            "dataset":
                ds,
            "sample_count":
                int(
                    len(
                        Xdf
                    )
                ),
            "subtype_count":
                int(
                    len(
                        classes
                    )
                ),
            "subtype_sample_counts":
                "|".join(
                    f"{k}:{class_counts[k]}"
                    for k in classes
                ),
            "formal_gene_count":
                int(
                    len(
                        genes
                    )
                ),
            "frozen_candidate_count":
                int(
                    len(
                        ds_candidates
                    )
                ),
            "candidate_union_gene_count":
                int(
                    len(
                        candidate_union
                    )
                ),
            "candidate_excluded_predictor_gene_count":
                int(
                    len(
                        predictors
                    )
                ),
            "repeated_cv_macro_f1_mean":
                repeated_macro_mean,
            "repeated_cv_macro_f1_sd":
                repeated_macro_sd,
            "repeated_cv_balanced_accuracy_mean":
                repeated_bal_mean,
            "repeated_cv_balanced_accuracy_sd":
                repeated_bal_sd,
            "observed_5fold_macro_f1":
                perm[
                    "observed_5fold_macro_f1"
                ],
            "permutation_null_macro_f1_mean":
                perm[
                    "null_macro_f1_mean"
                ],
            "permutation_null_macro_f1_sd":
                perm[
                    "null_macro_f1_sd"
                ],
            "permutation_null_macro_f1_q95":
                perm[
                    "null_macro_f1_q95"
                ],
            "permutation_empirical_p":
                perm[
                    "empirical_p"
                ],
            "transfer_signal_status":
                transfer_signal,
            "external_validation_claim_boundary":
                (
                    "Predicted external numeric subtype is a transferred label, "
                    "not ground-truth subtype identity."
                ),
        })

        conf.insert(
            0,
            "dataset",
            ds,
        )
        confusion_frames.append(
            conf
        )

        oof_frames.append(
            pd.DataFrame({
                "dataset":
                    ds,
                "sample_id":
                    Xdf.index.astype(str),
                "true_internal_subtype":
                    y,
                "oof_predicted_internal_subtype":
                    perm[
                        "oof_prediction"
                    ],
                "prediction_correct":
                    (
                        y
                        == perm[
                            "oof_prediction"
                        ]
                    ),
            })
        )

        exclusion_rows.append({
            "dataset":
                ds,
            "formal_gene_count":
                int(
                    len(
                        genes
                    )
                ),
            "candidate_union_gene_count":
                int(
                    len(
                        candidate_union
                    )
                ),
            "candidate_union_genes":
                "|".join(
                    sorted(
                        candidate_union
                    )
                ),
            "predictor_gene_count":
                int(
                    len(
                        predictors
                    )
                ),
            "predictor_genes":
                "|".join(
                    predictors
                ),
            "candidate_gene_leakage":
                False,
        })

        preflight_rows.append({
            "dataset":
                ds,
            "discovery_source":
                "TCGA_DERIVED_GESUBNET_DATASET",
            "discovery_sample_count":
                int(
                    len(
                        Xdf
                    )
                ),
            "formal_gene_count":
                int(
                    len(
                        genes
                    )
                ),
            "candidate_count":
                int(
                    len(
                        ds_candidates
                    )
                ),
            "candidate_gene_exclusion_applied":
                True,
            "predictor_gene_count":
                int(
                    len(
                        predictors
                    )
                ),
            "internal_numeric_subtype_named_mapping_available":
                False,
            "candidate_gene_excluded_transfer_model_estimable":
                True,
            "transfer_signal_status":
                transfer_signal,
            "status":
                "PASS_READY_FOR_EXTERNAL_COHORT_ACQUISITION",
        })

        for r in ds_candidates.itertuples(
            index=False
        ):
            validation_plan_rows.append({
                "dataset":
                    ds,
                "subtype":
                    int(
                        r.subtype
                    ),
                "module_instance_id":
                    str(
                        r.module_instance_id
                    ),
                "frozen_mechanism_class":
                    str(
                        r.frozen_mechanism_class
                    ),
                "effect_direction":
                    str(
                        r.effect_direction
                    ),
                "gene_count":
                    int(
                        r.gene_count
                    ),
                "genes":
                    str(
                        r.genes
                    ),
                "external_subtype_assignment":
                    "CANDIDATE_GENE_EXCLUDED_RANK_NEAREST_CENTROID",
                "external_module_score":
                    "GENEWISE_ZSCORE_THEN_MEAN_FROZEN_MODULE_GENES",
                "replication_metrics":
                    (
                        "COHEN_D_TARGET_VS_REST|AUC_SEPARABILITY|"
                        "MANNWHITNEY_TWO_SIDED"
                    ),
                "matched_random_control":
                    "SAME_SIZE_1000_WITHIN_EXTERNAL_MEASURED_FORMAL_UNIVERSE",
                "claim_if_direction_replicates_only":
                    "DIRECTIONAL_REPRODUCIBILITY",
                "claim_if_random_specificity_also_passes":
                    "EXTERNAL_MODULE_SPECIFICITY_SUPPORTED",
                "causal_claim_allowed":
                    False,
            })

        input_hashes[ds] = {
            "expression": {
                "path":
                    str(
                        p[
                            "expression"
                        ].resolve()
                    ),
                "sha256":
                    sha256(
                        p[
                            "expression"
                        ]
                    ),
            },
            "labels": {
                "path":
                    str(
                        p[
                            "labels"
                        ].resolve()
                    ),
                "sha256":
                    sha256(
                        p[
                            "labels"
                        ]
                    ),
            },
            "gene_universe": {
                "path":
                    str(
                        p[
                            "gene_universe"
                        ].resolve()
                    ),
                "sha256":
                    sha256(
                        p[
                            "gene_universe"
                        ]
                    ),
            },
            "load_diagnostics":
                load_diag,
        }

        print(
            f"[PASS] {ds} "
            f"samples={len(Xdf)} "
            f"formal_genes={len(genes)} "
            f"candidate_union={len(candidate_union)} "
            f"predictors={len(predictors)} "
            f"macroF1={repeated_macro_mean:.4f} "
            f"perm_p={perm['empirical_p']:.6g} "
            f"{transfer_signal}"
        )

    preflight = pd.DataFrame(
        preflight_rows
    )
    exclusion = pd.DataFrame(
        exclusion_rows
    )
    cv_summary = pd.DataFrame(
        cv_summary_rows
    )
    confusion = pd.concat(
        confusion_frames,
        ignore_index=True,
    )
    oof = pd.concat(
        oof_frames,
        ignore_index=True,
    )
    external_plan = pd.DataFrame(
        EXTERNAL_COHORTS
    )
    validation_plan = pd.DataFrame(
        validation_plan_rows
    )

    preflight.to_csv(
        outdir
        / "00_preflight.csv",
        index=False,
    )
    exclusion.to_csv(
        outdir
        / "01_candidate_gene_exclusion.csv",
        index=False,
    )
    cv_summary.to_csv(
        outdir
        / "02_subtype_transfer_cv_summary.csv",
        index=False,
    )
    confusion.to_csv(
        outdir
        / "03_subtype_transfer_confusion.csv",
        index=False,
    )
    oof.to_csv(
        outdir
        / "04_oof_predictions.csv",
        index=False,
    )
    external_plan.to_csv(
        outdir
        / "05_external_cohort_plan.csv",
        index=False,
    )
    validation_plan.to_csv(
        outdir
        / "06_candidate_external_validation_plan.csv",
        index=False,
    )

    detectable_n = int(
        cv_summary[
            "transfer_signal_status"
        ].eq(
            "TRANSFER_SIGNAL_DETECTABLE"
        ).sum()
    )

    summary_lines = [
        "# Step370 GBM/LGG/OV Independent-Cohort Transfer Preflight v1.0",
        "",
        "- Status: **PASS_READY_FOR_EXTERNAL_COHORT_ACQUISITION**",
        "- Discovery source: **TCGA-derived GeSubNet cohorts**",
        "- New-cancer candidates frozen: **12**",
        "- Candidate genes excluded from subtype-transfer predictors: **True**",
        "- Internal numeric subtypes mapped to named public subtypes: **False**",
        f"- Datasets with detectable non-candidate subtype-transfer signal: **{detectable_n}/3**",
        "- External cohorts downloaded in this step: **False**",
        "- Frozen mechanism classes modified: **False**",
        "",
        "## Internal candidate-gene-excluded transfer feasibility",
        "",
        cv_summary.to_markdown(
            index=False
        ),
        "",
        "## Planned primary external cohorts",
        "",
        external_plan[
            [
                "dataset",
                "cohort_name",
                "accession",
                "platform",
                "discovery_independence",
                "planned_sample_filter",
            ]
        ].to_markdown(
            index=False
        ),
        "",
        "## Scientific interpretation",
        "",
        (
            "The purpose of the transfer classifier is only to locate the frozen "
            "INTERNAL numeric subtype in an independent cohort without using the "
            "candidate genes being validated. Predicted subtype labels are not "
            "treated as biological ground truth and are not renamed as public "
            "molecular subtypes. External validation must separately report "
            "direction replication and matched-random module specificity."
        ),
        "",
        "## Next step",
        "",
        (
            "Acquire and preprocess GSE108474 (GBM), GSE16011 (LGG), and "
            "GSE9891 (OV), map them to HGNC symbols, audit predictor/candidate "
            "gene coverage, and run the frozen subtype-transfer plus module "
            "replication protocol."
        ),
        "",
    ]

    (
        outdir
        / "summary.md"
    ).write_text(
        "\n".join(
            summary_lines
        ),
        encoding="utf-8",
    )

    manifest = {
        "protocol":
            PROTOCOL,
        "created_at_utc":
            utc_now(),
        "status":
            "PASS_READY_FOR_EXTERNAL_COHORT_ACQUISITION",
        "discovery_provenance": {
            "GBM":
                "TCGA_DERIVED_GESUBNET",
            "LGG":
                "TCGA_DERIVED_GESUBNET",
            "OV":
                "TCGA_DERIVED_GESUBNET",
        },
        "step355": {
            "path":
                str(
                    step355_dir
                ),
            "manifest_sha256":
                sha256(
                    step355_manifest_path
                ),
            "profile_sha256":
                sha256(
                    step355_profile_path
                ),
        },
        "transfer_protocol": {
            "predictor_universe":
                "EXPRESSION_SUPPORTED_V1_MINUS_UNION_OF_ALL_FROZEN_CANDIDATE_GENES_PER_DATASET",
            "candidate_gene_leakage":
                False,
            "feature_transform":
                "SAMPLEWISE_STANDARDIZED_RANKS",
            "classifier":
                "NEAREST_CENTROID_EUCLIDEAN",
            "repeated_cv":
                f"{CV_SPLITS}FOLD_X{CV_REPEATS}_REPEATS",
            "permutation_test":
                {
                    "metric":
                        "MACRO_F1",
                    "permutations":
                        N_PERMUTATIONS,
                    "empirical_p_threshold":
                        0.05,
                },
            "named_subtype_mapping_required":
                False,
            "external_label_semantics":
                "TRANSFERRED_INTERNAL_NUMERIC_SUBTYPE_NOT_GROUND_TRUTH",
        },
        "external_cohort_plan":
            EXTERNAL_COHORTS,
        "external_validation_protocol": {
            "module_score":
                "GENEWISE_ZSCORE_DD0_THEN_MEAN",
            "target_definition":
                "TRANSFERRED_INTERNAL_NUMERIC_SUBTYPE_VS_REST",
            "metrics": [
                "COHEN_D",
                "AUC_SEPARABILITY",
                "MANNWHITNEY_TWO_SIDED",
            ],
            "same_size_random_controls":
                1000,
            "random_control_background":
                "EXTERNAL_MEASURED_FORMAL_GENE_UNIVERSE",
            "direction_replication_and_random_specificity_separate":
                True,
        },
        "input_hashes":
            input_hashes,
        "scientific_firewall": {
            "candidate_genes_used_for_subtype_transfer":
                False,
            "frozen_mechanism_class_modified":
                False,
            "reactome_or_hallmark_used_for_external_subtype_assignment":
                False,
            "literature_used_for_external_subtype_assignment":
                False,
            "predicted_external_subtype_is_ground_truth":
                False,
            "named_subtype_mapping_invented":
                False,
            "causal_claim_allowed":
                False,
        },
        "next_step":
            "STEP371_EXTERNAL_COHORT_ACQUISITION_AND_HARMONIZATION",
    }

    write_json(
        manifest,
        outdir
        / "run_manifest.json",
    )

    print("=" * 110)
    print(
        "[STEP370] PASS_READY_FOR_EXTERNAL_COHORT_ACQUISITION"
    )
    print(
        f"[TRANSFER SIGNAL DETECTABLE] {detectable_n}/3"
    )
    print(
        "[PLANNED COHORTS] "
        "GBM=GSE108474 | LGG=GSE16011 | OV=GSE9891"
    )
    print(
        f"[OUTPUT] {outdir}"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
