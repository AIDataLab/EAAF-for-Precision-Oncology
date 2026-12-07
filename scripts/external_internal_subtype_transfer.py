#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold


ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP355_DIR0 = ROOT0 / "runs/fourcancer_mechanism/355_reactome_hallmark_corroboration_v1_1"
STEP370_DIR0 = ROOT0 / "runs/fourcancer_mechanism/370_independent_cohort_transfer_preflight_v1_0"
STEP371_DIR0 = ROOT0 / "runs/fourcancer_mechanism/371_external_cohort_acquisition_harmonization_v1_0"
STEP371B_DIR0 = ROOT0 / "runs/fourcancer_mechanism/371B_corrected_external_sample_eligibility_v1_0"
OUT0 = ROOT0 / "runs/fourcancer_mechanism/372_external_internal_subtype_transfer_v1_1"

DATASETS = ["GBM", "LGG", "OV"]
EXPECTED_DISCOVERY_SAMPLES = {"GBM": 416, "LGG": 451, "OV": 291}
EXPECTED_EXTERNAL_ELIGIBLE = {"GBM": 228, "LGG": 109, "OV": 285}
EXPECTED_SUBTYPES = {"GBM": [0,1,2,3,4], "LGG": [0,1,2], "OV": [0,1,2,3]}

BASE_SEED = 2024
CV_SPLITS = 5
CV_REPEATS = 10
N_PERM = 200


def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def write_json(obj: Any, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")

def samplewise_rank(X: np.ndarray) -> np.ndarray:
    """
    Sample-wise standardized ranks with explicit missing-value support.

    Discovery matrices are expected to be complete.
    External matrices may contain sparse missing probe-derived values.
    Missing values remain NaN; they are NOT imputed.
    """
    X = np.asarray(X, dtype=float)
    out = np.full_like(X, np.nan, dtype=float)

    for i in range(X.shape[0]):
        finite = np.isfinite(X[i])
        if finite.sum() == 0:
            continue

        r = rankdata(
            X[i, finite],
            method="average",
        )
        sd = r.std(ddof=0)

        if sd <= 0:
            out[i, finite] = 0.0
        else:
            out[i, finite] = (
                r - r.mean()
            ) / sd

    return out

def fit_centroids(X, y, classes):
    return {c: X[y==c].mean(axis=0) for c in classes}

def predict_with_distances(X, centroids, classes):
    """
    Nearest-centroid prediction using mean squared distance across the
    dimensions observed in each sample.

    For complete discovery data this is equivalent, for argmin prediction,
    to the original summed squared Euclidean distance up to a constant factor.

    For external samples with sparse missing values, only observed dimensions
    are used.  Missing values are NOT imputed.
    """
    X = np.asarray(X, dtype=float)
    C = np.stack([centroids[c] for c in classes])

    d = np.full(
        (X.shape[0], len(classes)),
        np.nan,
        dtype=float,
    )

    observed_counts = np.isfinite(X).sum(axis=1)

    for i in range(X.shape[0]):
        mask = np.isfinite(X[i])
        if mask.sum() < 2:
            continue

        diff = (
            X[i, mask][None, :]
            - C[:, mask]
        )
        d[i, :] = (
            diff ** 2
        ).mean(axis=1)

    valid = np.isfinite(d).all(axis=1)
    pred = np.full(
        X.shape[0],
        -1,
        dtype=int,
    )
    best = np.full(
        X.shape[0],
        np.nan,
        dtype=float,
    )
    second = np.full(
        X.shape[0],
        np.nan,
        dtype=float,
    )
    margin = np.full(
        X.shape[0],
        np.nan,
        dtype=float,
    )
    rel_margin = np.full(
        X.shape[0],
        np.nan,
        dtype=float,
    )

    if valid.any():
        order = np.argsort(
            d[valid],
            axis=1,
        )
        valid_idx = np.where(valid)[0]

        pred[valid_idx] = np.asarray(
            [classes[j] for j in order[:, 0]],
            dtype=int,
        )

        b = d[
            valid_idx,
            order[:, 0],
        ]
        s = d[
            valid_idx,
            order[:, 1],
        ]

        best[valid_idx] = b
        second[valid_idx] = s
        margin[valid_idx] = s - b
        rel_margin[valid_idx] = (
            (s - b)
            / (s + 1e-12)
        )

    return (
        pred,
        best,
        second,
        margin,
        rel_margin,
        d,
        observed_counts,
    )

def detect_id_col(df, formal_genes=None):
    prefs = ["sample_id","sample","barcode","patient_id","id"]
    lower = {str(c).strip().lower(): c for c in df.columns}
    for x in prefs:
        if x in lower:
            return lower[x]
    if formal_genes is not None:
        non_gene = [c for c in df.columns if str(c).strip().upper() not in set(formal_genes)]
        if len(non_gene)==1:
            return non_gene[0]
    for c in df.columns:
        if df[c].nunique(dropna=False)==len(df):
            frac=pd.to_numeric(df[c],errors="coerce").notna().mean()
            if frac<0.2:
                return c
    raise RuntimeError("Cannot identify sample ID column")

def detect_subtype_col(df, idcol):
    lower={str(c).strip().lower(): c for c in df.columns}
    for x in ["subtype","label","class","group"]:
        if x in lower and lower[x]!=idcol:
            return lower[x]
    others=[c for c in df.columns if c!=idcol]
    if len(others)==1:
        return others[0]
    raise RuntimeError("Cannot identify subtype column")

def load_discovery(root: Path, ds: str, genes: list[str]):
    base=root/"network_inputs"/ds/"expression_supported_v1"
    ep=base/f"{ds}_expression_sample_by_gene.csv"
    lp=base/f"{ds}_sample_labels.csv"
    if not ep.is_file() or not lp.is_file():
        raise FileNotFoundError(f"{ds} discovery files missing")

    e=pd.read_csv(ep)
    l=pd.read_csv(lp)
    emap={str(c).strip().upper():c for c in e.columns if str(c).strip().upper() in set(genes)}
    missing=set(genes)-set(emap)
    if missing:
        raise RuntimeError(f"{ds}: discovery missing predictors: {sorted(missing)}")

    eid=detect_id_col(e, genes)
    lid=detect_id_col(l)
    scol=detect_subtype_col(l,lid)

    ex=pd.DataFrame({"sample_id":e[eid].astype(str)})
    for g in genes:
        ex[g]=pd.to_numeric(e[emap[g]], errors="raise")
    lab=pd.DataFrame({
        "sample_id": l[lid].astype(str),
        "subtype": pd.to_numeric(l[scol],errors="raise").astype(int)
    })
    m=ex.merge(lab,on="sample_id",how="inner",validate="one_to_one")
    if len(m)!=len(ex) or len(m)!=len(lab):
        raise RuntimeError(f"{ds}: discovery alignment mismatch")
    return m

def cv_oof(X,y,classes,seed):
    skf=StratifiedKFold(n_splits=CV_SPLITS,shuffle=True,random_state=seed)
    pred=np.full(len(y),-1,dtype=int)
    for tr,te in skf.split(X,y):
        c=fit_centroids(X[tr],y[tr],classes)
        p,*_=predict_with_distances(X[te],c,classes)
        pred[te]=p
    return pred

def repeated_cv(X,y,classes):
    rkf=RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,n_repeats=CV_REPEATS,random_state=BASE_SEED
    )
    metrics=[]
    cm=np.zeros((len(classes),len(classes)),dtype=int)
    for i,(tr,te) in enumerate(rkf.split(X,y),1):
        c=fit_centroids(X[tr],y[tr],classes)
        p,*_=predict_with_distances(X[te],c,classes)
        metrics.append({
            "fold_index":i,
            "macro_f1":f1_score(y[te],p,labels=classes,average="macro",zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(y[te],p),
        })
        cm += confusion_matrix(y[te],p,labels=classes)
    m=pd.DataFrame(metrics)
    rows=[]
    for i,t in enumerate(classes):
        denom=cm[i].sum()
        for j,p in enumerate(classes):
            rows.append({
                "true_subtype":t,
                "predicted_subtype":p,
                "count_across_repeated_cv":int(cm[i,j]),
                "row_fraction": float(cm[i,j]/denom) if denom else np.nan,
            })
    return m,pd.DataFrame(rows)

def permutation(X,y,classes):
    obs_pred=cv_oof(X,y,classes,BASE_SEED)
    obs=f1_score(y,obs_pred,labels=classes,average="macro",zero_division=0)
    rng=np.random.default_rng(BASE_SEED)
    null=[]
    for i in range(N_PERM):
        yp=rng.permutation(y)
        pp=cv_oof(X,yp,classes,BASE_SEED+i+1)
        null.append(f1_score(yp,pp,labels=classes,average="macro",zero_division=0))
    a=np.asarray(null)
    p=(1+np.sum(a>=obs))/(1+len(a))
    return obs,float(a.mean()),float(a.std(ddof=1)),float(np.quantile(a,.95)),float(p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=ROOT0)
    ap.add_argument("--step355-dir",type=Path,default=STEP355_DIR0)
    ap.add_argument("--step370-dir",type=Path,default=STEP370_DIR0)
    ap.add_argument("--step371-dir",type=Path,default=STEP371_DIR0)
    ap.add_argument("--step371b-dir",type=Path,default=STEP371B_DIR0)
    ap.add_argument("--output-dir",type=Path,default=OUT0)
    args=ap.parse_args()

    root=args.root.expanduser().resolve()
    s355=args.step355_dir.expanduser().resolve()
    s370=args.step370_dir.expanduser().resolve()
    s371=args.step371_dir.expanduser().resolve()
    s371b=args.step371b_dir.expanduser().resolve()
    outdir=args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True,exist_ok=True)

    profile_path=s355/"04_fourcancer_reactome_hallmark_profile.csv"
    exclusion_path=s370/"01_candidate_gene_exclusion.csv"
    expr_path=s371/"06_external_expression_harmonized.parquet"
    elig_path=s371b/"01_corrected_sample_eligibility.csv"
    for p in [profile_path,exclusion_path,expr_path,elig_path]:
        if not p.is_file():
            raise FileNotFoundError(p)

    profile=pd.read_csv(profile_path)
    exclusion=pd.read_csv(exclusion_path)
    ext=pd.read_parquet(expr_path)
    elig=pd.read_csv(elig_path)

    pre=[]
    predictor_rows=[]
    cv_rows=[]
    conf_frames=[]
    pred_frames=[]
    dist_rows=[]
    dist_sample_rows=[]

    for ds in DATASETS:
        exrow=exclusion[exclusion["dataset"].astype(str).eq(ds)]
        if len(exrow)!=1:
            raise RuntimeError(f"{ds}: Step370 exclusion row missing/duplicate")
        step370_predictors=[
            x for x in str(exrow.iloc[0]["predictor_genes"]).split("|") if x
        ]

        e=elig[
            elig["dataset"].astype(str).eq(ds)
            & elig["corrected_eligibility"].astype(bool)
        ].copy()
        if len(e)!=EXPECTED_EXTERNAL_ELIGIBLE[ds]:
            raise RuntimeError(
                f"{ds}: external eligible count drift {len(e)} != {EXPECTED_EXTERNAL_ELIGIBLE[ds]}"
            )

        xext=ext[ext["dataset"].astype(str).eq(ds)].copy()
        xext["geo_accession"]=xext["geo_accession"].astype(str)
        xext=xext.merge(
            e[["geo_accession"]],
            on="geo_accession",
            how="inner",
            validate="one_to_one",
        )
        if len(xext)!=len(e):
            raise RuntimeError(f"{ds}: eligible external expression alignment mismatch")

        # Normalize symbol names before intersecting.  Step372 v1.0 used
        # `notna().all()` here, which incorrectly required every predictor gene
        # to be observed in every eligible external sample.  A single sparse
        # missing value made a gene disappear from the transfer feature set.
        # v1.1 distinguishes:
        #   mapped predictor = gene column exists and has >=1 finite external value
        #   complete predictor = finite in every eligible external sample
        # All mapped predictors are retained. Sparse external missing values are
        # handled without imputation by masked nearest-centroid distances.
        ext_gene_map = {
            str(c).strip().upper(): c
            for c in xext.columns
            if str(c).strip().lower()
            not in {
                "dataset",
                "cohort",
                "geo_accession",
            }
        }

        step370_predictors = [
            str(g).strip().upper()
            for g in step370_predictors
            if str(g).strip()
        ]

        measured=[]
        complete=[]
        missing=[]
        predictor_nonmissing_fraction={}

        for g in step370_predictors:
            if g not in ext_gene_map:
                missing.append(g)
                predictor_nonmissing_fraction[g]=0.0
                continue

            col = ext_gene_map[g]
            numeric = pd.to_numeric(
                xext[col],
                errors="coerce",
            )
            frac = float(
                numeric.notna().mean()
            )
            predictor_nonmissing_fraction[g]=frac

            if numeric.notna().any():
                measured.append(g)
                if numeric.notna().all():
                    complete.append(g)
            else:
                missing.append(g)

        if len(measured)<2:
            preview_cols = "|".join(
                list(ext_gene_map.keys())[:30]
            )
            raise RuntimeError(
                f"{ds}: only {len(measured)} mapped transfer predictors remain. "
                f"Step370 predictors={step370_predictors[:15]}; "
                f"external gene columns preview={preview_cols}"
            )

        # Confirm no frozen candidate gene leaked into predictors.
        ds_cands=profile[profile["dataset"].astype(str).eq(ds)]
        candidate_union=set()
        for s in ds_cands["genes"]:
            candidate_union |= {
                str(x).strip().upper()
                for x in str(s).split("|")
                if str(x).strip()
            }
        leak=sorted(set(measured)&candidate_union)
        if leak:
            raise RuntimeError(f"{ds}: candidate-gene leakage: {leak}")

        disc=load_discovery(root,ds,measured)
        if len(disc)!=EXPECTED_DISCOVERY_SAMPLES[ds]:
            raise RuntimeError(f"{ds}: discovery sample count drift")

        y=disc["subtype"].to_numpy(dtype=int)
        classes=sorted(np.unique(y).tolist())
        if classes!=EXPECTED_SUBTYPES[ds]:
            raise RuntimeError(f"{ds}: discovery subtype roster drift {classes}")

        Xd=samplewise_rank(
            disc[measured].to_numpy(dtype=float)
        )

        external_numeric = pd.DataFrame(
            {
                g: pd.to_numeric(
                    xext[ext_gene_map[g]],
                    errors="coerce",
                )
                for g in measured
            }
        )

        Xe=samplewise_rank(
            external_numeric[
                measured
            ].to_numpy(dtype=float)
        )

        met,conf=repeated_cv(Xd,y,classes)
        obs,null_mean,null_sd,null_q95,perm_p=permutation(Xd,y,classes)

        cv_rows.append({
            "dataset":ds,
            "discovery_sample_count":len(disc),
            "external_eligible_sample_count":len(xext),
            "step370_predictor_count":len(step370_predictors),
            "exact_external_measured_predictor_count":len(measured),
            "missing_external_predictor_count":len(missing),
            "repeated_cv_macro_f1_mean":float(met["macro_f1"].mean()),
            "repeated_cv_macro_f1_sd":float(met["macro_f1"].std(ddof=1)),
            "repeated_cv_balanced_accuracy_mean":float(met["balanced_accuracy"].mean()),
            "repeated_cv_balanced_accuracy_sd":float(met["balanced_accuracy"].std(ddof=1)),
            "observed_5fold_macro_f1":obs,
            "permutation_null_macro_f1_mean":null_mean,
            "permutation_null_macro_f1_sd":null_sd,
            "permutation_null_macro_f1_q95":null_q95,
            "permutation_empirical_p":perm_p,
            "transfer_signal_status": (
                "TRANSFER_SIGNAL_DETECTABLE" if perm_p<=0.05
                else "TRANSFER_SIGNAL_NOT_DETECTABLE"
            ),
        })
        conf.insert(0,"dataset",ds)
        conf_frames.append(conf)

        centroids=fit_centroids(Xd,y,classes)
        (
            pred,
            best,
            second,
            margin,
            rel,
            dmat,
            observed_counts,
        )=predict_with_distances(
            Xe,
            centroids,
            classes,
        )

        transfer_available = (
            pred >= 0
        )

        ptab=pd.DataFrame({
            "dataset":ds,
            "geo_accession":xext["geo_accession"].astype(str).values,
            "transfer_available":transfer_available,
            "observed_predictor_count":observed_counts,
            "observed_predictor_fraction":(
                observed_counts
                / len(measured)
            ),
            "transferred_internal_subtype":np.where(
                transfer_available,
                pred,
                np.nan,
            ),
            "best_centroid_mean_squared_distance":best,
            "second_centroid_mean_squared_distance":second,
            "distance_margin":margin,
            "relative_distance_margin":rel,
        })
        for j,c in enumerate(classes):
            ptab[f"mean_squared_distance_to_subtype_{c}"]=dmat[:,j]
        pred_frames.append(ptab)

        available_pred = pred[
            transfer_available
        ]
        counts=pd.Series(
            available_pred
        ).value_counts().sort_index()
        discovery_counts=pd.Series(y).value_counts().sort_index()

        for c in classes:
            dist_rows.append({
                "dataset":ds,
                "internal_subtype":c,
                "external_eligible_count":int(len(pred)),
                "external_transfer_available_count":int(
                    transfer_available.sum()
                ),
                "external_transfer_unavailable_count":int(
                    (~transfer_available).sum()
                ),
                "external_predicted_count":int(counts.get(c,0)),
                "external_predicted_fraction_among_available":float(
                    counts.get(c,0)
                    / transfer_available.sum()
                )
                if transfer_available.sum()
                else np.nan,
                "discovery_count":int(discovery_counts.get(c,0)),
                "discovery_fraction":float(discovery_counts.get(c,0)/len(y)),
            })

        rel_valid = rel[
            transfer_available
        ]
        best_valid = best[
            transfer_available
        ]
        observed_valid = observed_counts[
            transfer_available
        ]

        dist_sample_rows.append({
            "dataset":ds,
            "external_eligible_n":len(pred),
            "external_transfer_available_n":int(
                transfer_available.sum()
            ),
            "external_transfer_unavailable_n":int(
                (~transfer_available).sum()
            ),
            "mapped_predictor_count":len(measured),
            "complete_predictor_count":len(complete),
            "min_observed_predictors_per_available_sample":int(
                observed_valid.min()
            )
            if len(observed_valid)
            else 0,
            "median_observed_predictors_per_available_sample":float(
                np.median(
                    observed_valid
                )
            )
            if len(observed_valid)
            else np.nan,
            "relative_margin_median":float(np.median(rel_valid))
            if len(rel_valid)
            else np.nan,
            "relative_margin_q10":float(np.quantile(rel_valid,.10))
            if len(rel_valid)
            else np.nan,
            "relative_margin_q25":float(np.quantile(rel_valid,.25))
            if len(rel_valid)
            else np.nan,
            "relative_margin_q75":float(np.quantile(rel_valid,.75))
            if len(rel_valid)
            else np.nan,
            "relative_margin_q90":float(np.quantile(rel_valid,.90))
            if len(rel_valid)
            else np.nan,
            "best_mean_squared_distance_median":float(np.median(best_valid))
            if len(best_valid)
            else np.nan,
            "missing_value_imputation_used":False,
            "no_external_confidence_threshold_applied":True,
        })

        predictor_rows.append({
            "dataset":ds,
            "step370_predictor_count":len(step370_predictors),
            "mapped_external_predictor_count":len(measured),
            "complete_external_predictor_count":len(complete),
            "mapped_transfer_predictors":"|".join(measured),
            "complete_transfer_predictors":"|".join(complete),
            "unmapped_or_all_missing_external_predictors":"|".join(missing),
            "predictor_nonmissing_fraction_json":json.dumps(
                predictor_nonmissing_fraction,
                sort_keys=True,
            ),
            "candidate_gene_leakage":False,
            "missing_value_imputation_used":False,
        })

        pre.append({
            "dataset":ds,
            "eligible_external_samples":len(xext),
            "mapped_transfer_predictors":len(measured),
            "complete_transfer_predictors":len(complete),
            "external_transfer_available_samples":int(
                transfer_available.sum()
            ),
            "external_transfer_unavailable_samples":int(
                (~transfer_available).sum()
            ),
            "candidate_gene_leakage":False,
            "missing_value_imputation_used":False,
            "numeric_subtype_is_transferred_not_ground_truth":True,
            "named_public_subtype_mapping_performed":False,
            "status":"PASS",
        })

        print(
            f"[PASS] {ds} external_n={len(xext)} "
            f"mapped_predictors={len(measured)} "
            f"complete_predictors={len(complete)} "
            f"transfer_available={int(transfer_available.sum())}/{len(xext)} "
            f"macroF1={met['macro_f1'].mean():.4f} "
            f"perm_p={perm_p:.6g} "
            f"pred_counts={counts.to_dict()}"
        )

    preflight=pd.DataFrame(pre)
    predictors=pd.DataFrame(predictor_rows)
    cv=pd.DataFrame(cv_rows)
    confusion=pd.concat(conf_frames,ignore_index=True)
    predictions=pd.concat(pred_frames,ignore_index=True)
    distribution=pd.DataFrame(dist_rows)
    distance_summary=pd.DataFrame(dist_sample_rows)

    if not cv["transfer_signal_status"].eq("TRANSFER_SIGNAL_DETECTABLE").all():
        overall="PASS_WITH_TRANSFER_SIGNAL_LIMITATION"
    else:
        overall="PASS_READY_FOR_FROZEN_MODULE_EXTERNAL_REPLICATION"

    preflight.to_csv(outdir/"00_preflight.csv",index=False)
    predictors.to_csv(outdir/"01_exact_transfer_predictors.csv",index=False)
    cv.to_csv(outdir/"02_internal_cv_exact_feature_summary.csv",index=False)
    confusion.to_csv(outdir/"03_internal_cv_confusion.csv",index=False)
    predictions.to_csv(outdir/"04_external_subtype_predictions.csv",index=False)
    distribution.to_csv(outdir/"05_external_subtype_distribution.csv",index=False)
    distance_summary.to_csv(outdir/"06_external_transfer_distance_summary.csv",index=False)

    md=[
        "# Step372 External Internal-Subtype Transfer v1.1",
        "",
        f"- Status: **{overall}**",
        "- Candidate genes used for transfer prediction: **False**",
        "- Named public subtype mapping performed: **False**",
        "- External transferred labels treated as ground truth: **False**",
        "- External confidence threshold applied: **False**",
        "- Missing external predictor values imputed: **False**",
        "- Sparse external missingness handled by masked distance: **True**",
        "",
        "## Exact-feature internal transfer feasibility",
        "",
        cv.to_markdown(index=False),
        "",
        "## External transferred subtype distribution",
        "",
        distribution.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "The external labels are predictions of the frozen internal numeric subtype "
            "definition using only non-candidate genes. They are not renamed public "
            "molecular subtypes and are not biological ground truth. Step373 must report "
            "module direction replication and matched-random specificity separately."
        ),
        "",
        "## Next step",
        "",
        "Run Step373 frozen-module external replication on these transferred labels.",
        "",
    ]
    (outdir/"summary.md").write_text("\n".join(md),encoding="utf-8")

    write_json({
        "protocol":"EXTERNAL_INTERNAL_SUBTYPE_TRANSFER_V1_1",
        "created_at_utc":utc_now(),
        "status":overall,
        "upstream":{
            "step355_profile_sha256":sha256(profile_path),
            "step370_exclusion_sha256":sha256(exclusion_path),
            "step371_expression_sha256":sha256(expr_path),
            "step371b_eligibility_sha256":sha256(elig_path),
        },
        "transfer":{
            "transform":"SAMPLEWISE_STANDARDIZED_RANKS",
            "classifier":"NEAREST_CENTROID_EUCLIDEAN",
            "external_predictor_intersection":"MAPPED_GENE_COLUMNS_WITH_AT_LEAST_ONE_FINITE_VALUE",
            "sparse_missing_value_policy":"NO_IMPUTATION_MASKED_MEAN_SQUARED_CENTROID_DISTANCE",
            "candidate_gene_leakage":False,
            "cv":"5FOLD_X10_REPEATS",
            "permutations":N_PERM,
            "confidence_threshold":None,
        },
        "v1_1_fix":(
            "Step372 v1.0 incorrectly used notna().all() to define an external "
            "predictor, so one missing value could discard an otherwise mapped gene. "
            "v1.1 separates mapping coverage from per-sample missingness and uses "
            "masked mean-squared nearest-centroid distance without imputation."
        ),
        "scientific_firewall":{
            "candidate_modules_modified":False,
            "candidate_genes_used_for_transfer":False,
            "external_missing_predictor_imputation_used":False,
            "named_public_subtype_mapping_performed":False,
            "external_predictions_are_ground_truth":False,
            "module_replication_executed":False,
        },
        "next_step":"STEP373_FROZEN_MODULE_EXTERNAL_REPLICATION",
    },outdir/"run_manifest.json")

    print("[STEP372]",overall)
    print("[OUTPUT]",outdir)

if __name__=="__main__":
    main()
