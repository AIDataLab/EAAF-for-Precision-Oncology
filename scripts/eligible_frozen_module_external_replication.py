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
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT0 = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP355_DIR0 = ROOT0 / "runs/fourcancer_mechanism/355_reactome_hallmark_corroboration_v1_1"
STEP371_DIR0 = ROOT0 / "runs/fourcancer_mechanism/371_external_cohort_acquisition_harmonization_v1_0"
STEP371B_DIR0 = ROOT0 / "runs/fourcancer_mechanism/371B_corrected_external_sample_eligibility_v1_0"
STEP372_DIR0 = ROOT0 / "runs/fourcancer_mechanism/372_external_internal_subtype_transfer_v1_1"
STEP372B_DIR0 = ROOT0 / "runs/fourcancer_mechanism/372B_external_replication_eligibility_gate_v1_0"
OUT0 = ROOT0 / "runs/fourcancer_mechanism/373_eligible_frozen_module_external_replication_v1_0"

DATASETS = ["GBM","LGG","OV"]
RANDOM_N = 1000
BOOTSTRAP_N = 1000
BASE_SEED = 2024
FROZEN_P_THRESHOLD = 0.05

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def write_json(obj: Any, path: Path):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")

def parse_genes(x):
    if x is None or (isinstance(x,float) and math.isnan(x)):
        return []
    return [g.strip().upper() for g in str(x).split("|") if g.strip()]

def cohen_d(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    n1=len(a); n2=len(b)
    if n1<2 or n2<2:
        return np.nan
    s1=np.var(a,ddof=1); s2=np.var(b,ddof=1)
    pooled=((n1-1)*s1+(n2-1)*s2)/(n1+n2-2)
    if pooled<=0:
        return 0.0
    return float((np.mean(a)-np.mean(b))/np.sqrt(pooled))

def module_score(expr: pd.DataFrame, genes: list[str]) -> np.ndarray:
    X=expr[genes].to_numpy(dtype=float)
    mu=np.nanmean(X,axis=0)
    sd=np.nanstd(X,axis=0,ddof=0)
    if np.any(~np.isfinite(sd)) or np.any(sd<=0):
        raise RuntimeError(f"Zero/nonfinite SD in module genes: {genes}")
    Z=(X-mu)/sd
    return np.nanmean(Z,axis=1)

def metrics(scores: np.ndarray, target: np.ndarray):
    target=np.asarray(target,dtype=bool)
    a=scores[target]; b=scores[~target]
    if len(a)<2 or len(b)<2:
        return {
            "cohen_d":np.nan, "auc_raw":np.nan, "auc_separability":np.nan,
            "mannwhitney_u":np.nan, "mannwhitney_p":np.nan,
            "target_mean":np.nan, "rest_mean":np.nan,
        }
    d=cohen_d(a,b)
    auc=float(roc_auc_score(target.astype(int),scores))
    sep=max(auc,1.0-auc)
    mw=mannwhitneyu(a,b,alternative="two-sided")
    return {
        "cohen_d":d,
        "auc_raw":auc,
        "auc_separability":float(sep),
        "mannwhitney_u":float(mw.statistic),
        "mannwhitney_p":float(mw.pvalue),
        "target_mean":float(np.mean(a)),
        "rest_mean":float(np.mean(b)),
    }

def expected_direction_match(d, expected):
    if not np.isfinite(d):
        return False
    if expected=="HIGHER_IN_TARGET_SUBTYPE":
        return bool(d>0)
    if expected=="LOWER_IN_TARGET_SUBTYPE":
        return bool(d<0)
    return False

def read_formal_universe(root: Path, ds: str):
    p=root/"network_inputs"/ds/"expression_supported_v1"/f"{ds}_gene_universe.txt"
    if not p.is_file():
        raise FileNotFoundError(p)
    return [x.strip().upper() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=ROOT0)
    ap.add_argument("--step355-dir",type=Path,default=STEP355_DIR0)
    ap.add_argument("--step371-dir",type=Path,default=STEP371_DIR0)
    ap.add_argument("--step371b-dir",type=Path,default=STEP371B_DIR0)
    ap.add_argument("--step372-dir",type=Path,default=STEP372_DIR0)
    ap.add_argument("--step372b-dir",type=Path,default=STEP372B_DIR0)
    ap.add_argument("--output-dir",type=Path,default=OUT0)
    args=ap.parse_args()

    root=args.root.expanduser().resolve()
    s355=args.step355_dir.expanduser().resolve()
    s371=args.step371_dir.expanduser().resolve()
    s371b=args.step371b_dir.expanduser().resolve()
    s372=args.step372_dir.expanduser().resolve()
    s372b=args.step372b_dir.expanduser().resolve()
    outdir=args.output_dir.expanduser().resolve()
    outdir.mkdir(parents=True,exist_ok=True)

    profile_path=s355/"04_fourcancer_reactome_hallmark_profile.csv"
    expr_path=s371/"06_external_expression_harmonized.parquet"
    elig_path=s371b/"01_corrected_sample_eligibility.csv"
    pred_path=s372/"04_external_subtype_predictions.csv"
    gate_path=s372b/"02_candidate_external_replication_eligibility.csv"

    for p in [profile_path,expr_path,elig_path,pred_path,gate_path]:
        if not p.is_file(): raise FileNotFoundError(p)

    profile=pd.read_csv(profile_path)
    profile=profile[profile["dataset"].astype(str).isin(DATASETS)].copy()
    ext=pd.read_parquet(expr_path)
    eligibility=pd.read_csv(elig_path)
    pred=pd.read_csv(pred_path)
    gate=pd.read_csv(gate_path)

    # Eligible external sample labels.
    pred=pred[pred["transfer_available"].astype(bool)].copy()
    pred["transferred_internal_subtype"]=pd.to_numeric(
        pred["transferred_internal_subtype"],errors="raise"
    ).astype(int)

    results=[]
    random_rows=[]
    boot_rows=[]
    pre_rows=[]

    profile_lookup=profile.set_index("module_instance_id")

    for _, g in gate.iterrows():
        ds=str(g["dataset"])
        mid=str(g["module_instance_id"])
        if mid not in profile_lookup.index:
            raise RuntimeError(f"Profile missing candidate {mid}")
        r=profile_lookup.loc[mid]

        eligible=bool(g["external_replication_eligible"])
        if not eligible:
            results.append({
                "dataset":ds,
                "subtype":int(g["subtype"]),
                "module_instance_id":mid,
                "frozen_mechanism_class":str(r["frozen_mechanism_class"]),
                "effect_direction":str(r["effect_direction"]),
                "external_replication_availability":"STRUCTURAL_NA_TRANSFER_SAMPLE_SUPPORT",
                "external_target_n":int(g["external_target_n"]),
                "external_rest_n":int(g["external_rest_n"]),
                "expected_direction_match":np.nan,
                "replication_status":"NOT_RUN_STRUCTURAL_NA",
                "cohort_replication_scope":"UNAVAILABLE_TRANSFER_COLLAPSE",
            })
            continue

        # Align only corrected-eligible + transfer-available samples.
        elig_ids=set(
            eligibility.loc[
                eligibility["dataset"].astype(str).eq(ds)
                & eligibility["corrected_eligibility"].astype(bool),
                "geo_accession"
            ].astype(str)
        )
        labels=pred[
            pred["dataset"].astype(str).eq(ds)
            & pred["geo_accession"].astype(str).isin(elig_ids)
        ][["geo_accession","transferred_internal_subtype"]].copy()

        ex=ext[ext["dataset"].astype(str).eq(ds)].copy()
        ex["geo_accession"]=ex["geo_accession"].astype(str)
        data=labels.merge(ex,on="geo_accession",how="inner",validate="one_to_one")

        subtype=int(g["subtype"])
        target=(data["transferred_internal_subtype"].to_numpy(dtype=int)==subtype)

        genes=parse_genes(r["genes"])
        gene_map={str(c).strip().upper():c for c in data.columns}
        missing=[x for x in genes if x not in gene_map]
        if missing:
            raise RuntimeError(f"{mid}: external expression missing module genes {missing}")

        # Require complete candidate expression for analyzed samples; no imputation.
        actual_cols=[gene_map[x] for x in genes]
        finite_mask=np.isfinite(
            data[actual_cols].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float)
        ).all(axis=1)
        data2=data.loc[finite_mask].reset_index(drop=True)
        target2=(data2["transferred_internal_subtype"].to_numpy(dtype=int)==subtype)

        target_n=int(target2.sum()); rest_n=int((~target2).sum())
        if target_n<30 or rest_n<30:
            # This should not happen after gate unless candidate expression removes too many samples.
            results.append({
                "dataset":ds,
                "subtype":subtype,
                "module_instance_id":mid,
                "frozen_mechanism_class":str(r["frozen_mechanism_class"]),
                "effect_direction":str(r["effect_direction"]),
                "external_replication_availability":"STRUCTURAL_NA_POST_EXPRESSION_FINITE_QC",
                "external_target_n":target_n,
                "external_rest_n":rest_n,
                "expected_direction_match":np.nan,
                "replication_status":"NOT_RUN_STRUCTURAL_NA",
                "cohort_replication_scope":"UNAVAILABLE_AFTER_FINITE_QC",
            })
            continue

        # Rename formal gene columns to uppercase symbols for uniform scoring.
        formal=read_formal_universe(root,ds)
        measured=[]
        rename={}
        for gene in formal:
            if gene in gene_map:
                col=gene_map[gene]
                vals=pd.to_numeric(data2[col],errors="coerce")
                if vals.notna().all():
                    measured.append(gene)
                    rename[col]=gene

        if not set(genes).issubset(set(measured)):
            raise RuntimeError(f"{mid}: candidate genes not complete after finite QC")

        expr=data2[list(rename.keys())].copy().rename(columns=rename)
        scores=module_score(expr,genes)
        obs=metrics(scores,target2)
        direction_match=expected_direction_match(obs["cohen_d"],str(r["effect_direction"]))

        # Bootstrap Cohen's d, stratified target/rest.
        rng_boot=np.random.default_rng(BASE_SEED + subtype + 10000)
        a=scores[target2]; b=scores[~target2]
        boot_ds=[]
        for bi in range(BOOTSTRAP_N):
            aa=rng_boot.choice(a,size=len(a),replace=True)
            bb=rng_boot.choice(b,size=len(b),replace=True)
            bd=cohen_d(aa,bb)
            boot_ds.append(bd)
            boot_rows.append({
                "dataset":ds,
                "module_instance_id":mid,
                "bootstrap_index":bi+1,
                "cohen_d":bd,
            })
        ci_low=float(np.quantile(boot_ds,0.025))
        ci_high=float(np.quantile(boot_ds,0.975))

        # Same-size matched random gene controls.
        rng=np.random.default_rng(BASE_SEED + subtype)
        background=sorted(measured)
        if len(background)<len(genes):
            raise RuntimeError(f"{mid}: random background smaller than module")

        rand_absd=[]
        rand_auc=[]
        for ri in range(RANDOM_N):
            rg=sorted(rng.choice(background,size=len(genes),replace=False).tolist())
            rs=module_score(expr,rg)
            rm=metrics(rs,target2)
            rand_absd.append(abs(rm["cohen_d"]))
            rand_auc.append(rm["auc_separability"])
            random_rows.append({
                "dataset":ds,
                "subtype":subtype,
                "module_instance_id":mid,
                "random_index":ri+1,
                "random_genes":"|".join(rg),
                "abs_cohen_d":abs(rm["cohen_d"]),
                "auc_separability":rm["auc_separability"],
            })

        p_d=float((1+np.sum(np.asarray(rand_absd)>=abs(obs["cohen_d"])))/(RANDOM_N+1))
        p_auc=float((1+np.sum(np.asarray(rand_auc)>=obs["auc_separability"]))/(RANDOM_N+1))
        d_support=p_d<=FROZEN_P_THRESHOLD
        auc_support=p_auc<=FROZEN_P_THRESHOLD

        if direction_match and d_support and auc_support:
            status="DIRECTION_REPLICATED_RANDOM_CONTROL_SUPPORTED"
            scope="DIRECTION_AND_MATCHED_RANDOM_SPECIFICITY"
        elif direction_match and (d_support or auc_support):
            status="DIRECTION_REPLICATED_ONE_RANDOM_CONTROL_SUPPORTED"
            scope="DIRECTION_WITH_PARTIAL_MATCHED_RANDOM_SPECIFICITY"
        elif direction_match:
            status="DIRECTION_REPLICATED_RANDOM_CONTROL_NOT_SUPPORTED"
            scope="DIRECTION_ONLY"
        elif d_support and auc_support:
            status="DIRECTION_NOT_REPLICATED_BUT_RANDOM_SPECIFICITY_SUPPORTED"
            scope="OPPOSITE_DIRECTION_WITH_STRONG_SEPARABILITY"
        else:
            status="DIRECTION_NOT_REPLICATED"
            scope="NO_DIRECTIONAL_REPLICATION"

        results.append({
            "dataset":ds,
            "subtype":subtype,
            "module_instance_id":mid,
            "frozen_mechanism_class":str(r["frozen_mechanism_class"]),
            "effect_direction":str(r["effect_direction"]),
            "external_replication_availability":"AVAILABLE",
            "external_target_n":target_n,
            "external_rest_n":rest_n,
            "module_gene_count":len(genes),
            "module_genes":"|".join(genes),
            "external_measured_random_background_gene_count":len(background),
            "replication_target_mean_module_score":obs["target_mean"],
            "replication_rest_mean_module_score":obs["rest_mean"],
            "replication_cohen_d":obs["cohen_d"],
            "replication_cohen_d_ci95_low":ci_low,
            "replication_cohen_d_ci95_high":ci_high,
            "replication_auc_raw":obs["auc_raw"],
            "replication_auc_separability":obs["auc_separability"],
            "replication_mannwhitney_u":obs["mannwhitney_u"],
            "replication_mannwhitney_p":obs["mannwhitney_p"],
            "replication_empirical_p_abs_cohen_d":p_d,
            "replication_empirical_p_auc_separability":p_auc,
            "random_control_abs_cohen_d_supported":d_support,
            "random_control_auc_supported":auc_support,
            "expected_direction_match":direction_match,
            "replication_status":status,
            "cohort_replication_scope":scope,
            "causal_claim_allowed":False,
        })

    res=pd.DataFrame(results)
    rand=pd.DataFrame(random_rows)
    boot=pd.DataFrame(boot_rows)

    pre=pd.DataFrame([{
        "step355_profile":str(profile_path),
        "step355_profile_sha256":sha256(profile_path),
        "step371_expression":str(expr_path),
        "step371_expression_sha256":sha256(expr_path),
        "step371b_eligibility":str(elig_path),
        "step371b_eligibility_sha256":sha256(elig_path),
        "step372_predictions":str(pred_path),
        "step372_predictions_sha256":sha256(pred_path),
        "step372b_gate":str(gate_path),
        "step372b_gate_sha256":sha256(gate_path),
        "random_controls_per_eligible_candidate":RANDOM_N,
        "bootstrap_repetitions_per_eligible_candidate":BOOTSTRAP_N,
        "base_seed":BASE_SEED,
        "status":"PASS",
    }])

    summary_rows=[]
    for ds in DATASETS:
        q=res[res["dataset"].astype(str).eq(ds)]
        avail=q["external_replication_availability"].eq("AVAILABLE")
        summary_rows.append({
            "dataset":ds,
            "frozen_candidate_count":len(q),
            "replication_available_count":int(avail.sum()),
            "structural_na_count":int((~avail).sum()),
            "same_direction_replication_count":int(
                q.loc[avail,"expected_direction_match"].fillna(False).astype(bool).sum()
            ) if avail.any() else 0,
            "both_random_controls_supported_count":int(
                (
                    q.loc[avail,"random_control_abs_cohen_d_supported"].fillna(False).astype(bool)
                    & q.loc[avail,"random_control_auc_supported"].fillna(False).astype(bool)
                ).sum()
            ) if avail.any() else 0,
        })
    ds_summary=pd.DataFrame(summary_rows)

    pre.to_csv(outdir/"00_preflight.csv",index=False)
    res.to_csv(outdir/"01_external_replication_results.csv",index=False)
    rand.to_csv(outdir/"02_random_control_rows.csv",index=False)
    boot.to_csv(outdir/"03_bootstrap_cohen_d.csv",index=False)
    ds_summary.to_csv(outdir/"04_dataset_summary.csv",index=False)

    md=[
        "# Step373 Eligible Frozen-Module External Replication v1.0",
        "",
        "- Status: **PASS**",
        f"- Frozen new-cancer candidates: **{len(res)}**",
        f"- Replication available: **{int(res['external_replication_availability'].eq('AVAILABLE').sum())}**",
        f"- Structural N/A from external transfer sample support: **{int((~res['external_replication_availability'].eq('AVAILABLE')).sum())}**",
        "- Random controls per available candidate: **1000**",
        "- Bootstrap repetitions per available candidate: **1000**",
        "- Missing candidate genes imputed: **False**",
        "- Blocked candidates counted as biological failures: **False**",
        "",
        "## Dataset summary",
        "",
        ds_summary.to_markdown(index=False),
        "",
        "## Candidate results",
        "",
        res[
            [
                "dataset","subtype","module_instance_id","external_replication_availability",
                "external_target_n","external_rest_n","replication_cohen_d",
                "replication_auc_separability","replication_empirical_p_abs_cohen_d",
                "replication_empirical_p_auc_separability","expected_direction_match",
                "replication_status","cohort_replication_scope"
            ]
        ].to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        (
            "External transfer collapse is treated as structural unavailability, not "
            "biological non-replication. For available candidates, directional replication "
            "and same-size random-gene specificity are reported separately, consistent "
            "with the frozen BRCA/METABRIC interpretation."
        ),
        "",
    ]
    (outdir/"summary.md").write_text("\n".join(md),encoding="utf-8")

    write_json({
        "protocol":"ELIGIBLE_FROZEN_MODULE_EXTERNAL_REPLICATION_V1_0",
        "created_at_utc":utc_now(),
        "status":"PASS",
        "random_controls":RANDOM_N,
        "bootstrap_repetitions":BOOTSTRAP_N,
        "base_seed":BASE_SEED,
        "frozen_empirical_p_threshold":FROZEN_P_THRESHOLD,
        "dataset_summary":ds_summary.to_dict(orient="records"),
        "scientific_firewall":{
            "blocked_transfer_candidates_treated_as_biological_failure":False,
            "frozen_mechanism_class_modified":False,
            "missing_gene_imputation_used":False,
            "direction_and_random_specificity_separate":True,
            "causal_claim_allowed":False,
        },
        "next_step":"STEP380_N1_N1CF_POSTHOC_OR_FINAL_SYNTHESIS",
    },outdir/"run_manifest.json")

    print("[STEP373] PASS")
    print(ds_summary.to_string(index=False))
    print()
    print(res[
        ["dataset","subtype","module_instance_id","external_replication_availability",
         "external_target_n","external_rest_n","replication_status"]
    ].to_string(index=False))
    print("[OUTPUT]",outdir)

if __name__=="__main__":
    main()
