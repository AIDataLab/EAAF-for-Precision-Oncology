#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr


VERSION="1.0-policy-v2"; SEED=2024; PRIMARY_K=50; K_VALUES=(30,50,100)
PRIMARY_SUBTYPES=(0,1,2,3); SENSITIVITY_SUBTYPES=(4,); BALANCED_REPS=200

ROOT=Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_TOPK=ROOT/"runs/BRCA_biological_case_study_v1/420B_subtype_edge_relevance_policy_v2_v2_0/00_frozen_expression_eligible_topk_sets.csv"
DEFAULT_TCGA_EXPR=ROOT/"network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"
DEFAULT_TCGA_LABELS=ROOT/"network_inputs/BRCA/tree_grn/BRCA_sample_labels.csv"
DEFAULT_MET_EXPR=Path("/data/WJR/gesubnet_agent/external_validation/METABRIC/brca_metabric/data_mrna_illumina_microarray.txt")
DEFAULT_MET_CLIN=Path("/data/WJR/gesubnet_agent/external_validation/METABRIC/brca_metabric/data_clinical_patient.txt")
DEFAULT_OUT=ROOT/"runs/BRCA_biological_case_study_v1/420D_independent_transportability_policy_v2_v1_0"

SUBTYPE_NAMES={0:"Basal-like",1:"HER2-enriched",2:"Luminal A",3:"Luminal B",4:"Normal-like"}
PALETTE={0:"#466F87",1:"#78B6C8",2:"#F2D98E",3:"#E48578",4:"#98AF1E","raw":"#858585","audit":"#2F6F8E"}

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1024*1024),b""): h.update(c)
    return h.hexdigest()

def write_json(obj,p):
    Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+"\n",encoding="utf-8")


def dataframe_markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def split_key(k):
    s=str(k)
    if "__PAIR__" not in s: raise ValueError(f"Unexpected skeleton key: {k}")
    return tuple(s.split("__PAIR__",1))

def safe_atanh(r):
    if not np.isfinite(r): return np.nan
    return float(np.arctanh(np.clip(float(r),-0.999999,0.999999)))

def safe_spearman(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y)
    if m.sum()<4 or np.nanstd(x[m])==0 or np.nanstd(y[m])==0: return np.nan
    return float(spearmanr(x[m],y[m]).statistic)

def safe_corr(x,y,kind="spearman"):
    x=np.asarray(x,float); y=np.asarray(y,float); m=np.isfinite(x)&np.isfinite(y)
    if m.sum()<3 or np.nanstd(x[m])==0 or np.nanstd(y[m])==0: return np.nan
    return float((spearmanr if kind=="spearman" else pearsonr)(x[m],y[m]).statistic)

def sign_nonzero(x):
    return np.nan if (not np.isfinite(x) or x==0) else float(np.sign(x))

def find_first(cols,cands):
    lower={str(c).lower():c for c in cols}
    for c in cands:
        if c in cols:return c
        if c.lower() in lower:return lower[c.lower()]
    return None

def normalize_metabric_id(x):
    return str(x).replace("\ufeff","").replace("\xa0"," ").strip().strip('"').strip("'").strip().upper()

def normalize_metabric_subtype(x):
    raw=str(x).replace("\xa0"," ").strip().strip('"').strip("'").strip()
    key=raw.lower().replace(" ","").replace("-","").replace("_","").replace("/","")
    aliases={"basal":"Basal-like","basallike":"Basal-like","her2":"HER2-enriched","her2enriched":"HER2-enriched",
             "luma":"Luminal A","luminala":"Luminal A","lumb":"Luminal B","luminalb":"Luminal B",
             "normal":"Normal-like","normallike":"Normal-like"}
    return aliases.get(key,raw)


def load_tcga(expr_path,labels_path):
    expr=pd.read_csv(expr_path); lab=pd.read_csv(labels_path)
    if "sample_id" not in expr or "sample_id" not in lab or "subtype" not in lab:
        raise KeyError("TCGA files require sample_id and subtype.")
    expr["sample_id"]=expr["sample_id"].astype(str); lab["sample_id"]=lab["sample_id"].astype(str)
    x=lab[["sample_id","subtype"]].merge(expr,on="sample_id",how="inner",validate="one_to_one")
    if len(x)!=638: raise RuntimeError(f"Expected 638 TCGA samples, observed {len(x)}")
    labels=x["subtype"].astype(int).map(SUBTYPE_NAMES)
    genes=[c for c in x.columns if c not in {"sample_id","subtype"}]
    if len(genes)!=102: raise RuntimeError(f"Expected 102 genes, observed {len(genes)}")
    exp={"Basal-like":119,"HER2-enriched":54,"Luminal A":320,"Luminal B":124,"Normal-like":21}
    if labels.value_counts().to_dict()!=exp: raise RuntimeError(f"TCGA subtype mismatch: {labels.value_counts().to_dict()}")
    return x[genes].apply(pd.to_numeric,errors="coerce").reset_index(drop=True),labels.reset_index(drop=True)

def load_metabric(expr_path,clin_path):
    clin=pd.read_csv(clin_path,sep="\t",comment="#",dtype=str,low_memory=False)
    id_col=find_first(clin.columns,["PATIENT_ID","SAMPLE_ID"]); subtype_col=find_first(clin.columns,["CLAUDIN_SUBTYPE"])
    if id_col is None or subtype_col is None: raise KeyError("METABRIC clinical requires PATIENT_ID/SAMPLE_ID and CLAUDIN_SUBTYPE.")
    meta=clin[[id_col,subtype_col]].copy()
    meta["_id_norm"]=meta[id_col].map(normalize_metabric_id)
    meta["_subtype_norm"]=meta[subtype_col].map(normalize_metabric_subtype)
    if meta["_id_norm"].duplicated().any():
        dup=meta.groupby("_id_norm")["_subtype_norm"].nunique(dropna=False)
        bad=dup[dup>1].index.tolist()
        if bad: raise RuntimeError("Conflicting duplicated METABRIC IDs: "+",".join(bad[:10]))
        meta=meta.drop_duplicates("_id_norm")

    expr=pd.read_csv(expr_path,sep="\t",comment="#",low_memory=False)
    sym=find_first(expr.columns,["Hugo_Symbol","HUGO_SYMBOL","Gene Symbol","gene_symbol","SYMBOL"])
    if sym is None: raise KeyError("Cannot identify METABRIC gene-symbol column.")
    clinical_ids=set(meta["_id_norm"]); mapping=[]; seen=set()
    for c in expr.columns:
        if c==sym: continue
        n=normalize_metabric_id(c)
        if n in clinical_ids:
            if n in seen: raise RuntimeError(f"Duplicate expression sample ID after normalization: {n}")
            seen.add(n); mapping.append((c,n))
    if len(mapping)!=1980: raise RuntimeError(f"METABRIC ID contract failed: {len(mapping)} != 1980")

    sample_cols=[c for c,_ in mapping]; cmap=dict(mapping)
    num=expr[sample_cols].apply(pd.to_numeric,errors="coerce")
    num.insert(0,"gene_symbol",expr[sym].astype(str).str.replace("\xa0"," ",regex=False).str.strip())
    num=num[num["gene_symbol"].notna()&num["gene_symbol"].ne("")&num["gene_symbol"].ne("nan")]
    collapsed=num.groupby("gene_symbol",as_index=True).mean(numeric_only=True)
    sbg=collapsed.T.copy(); sbg["_id_norm"]=[cmap[str(i)] for i in sbg.index]
    meta_rec=meta[meta["_subtype_norm"].isin(set(SUBTYPE_NAMES.values()))][["_id_norm","_subtype_norm"]]
    merged=sbg.reset_index(drop=True).merge(meta_rec,on="_id_norm",how="inner",validate="one_to_one")
    exp={"Basal-like":209,"HER2-enriched":224,"Luminal A":700,"Luminal B":475,"Normal-like":148}
    counts=merged["_subtype_norm"].value_counts().to_dict()
    if len(merged)!=1756 or counts!=exp: raise RuntimeError(f"METABRIC five-class contract failed: n={len(merged)}, counts={counts}")
    labels=merged["_subtype_norm"].reset_index(drop=True)
    expr_out=merged.drop(columns=["_id_norm","_subtype_norm"]).reset_index(drop=True)
    qc={"id_column":str(id_col),"subtype_column":str(subtype_col),"gene_symbol_column":str(sym),
        "expression_sample_overlap":1980,"recognized_five_class_samples":1756,"class_counts":counts,
        "historical_contract_reproduced":True}
    return expr_out,labels,qc

def validate_420b_policy_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"420B Policy-v2 manifest not found: {path}. "
            "The Top-K source must come from 420B_subtype_edge_relevance_policy_v2_v2_0."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "protocol": "BRCA_BIOLOGICAL_CASE_STUDY_420B_POLICY_V2_V2_0",
        "status": "PASS",
        "policy_v2_frozen_sha256": "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49",
        "audit_source_mode": "pure_step36_reclassified_with_frozen_v2",
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(
                f"420B Policy-v2 manifest mismatch for {key}: "
                f"observed={manifest.get(key)!r}, expected={value!r}"
            )
    if int(manifest.get("main_k", -1)) != PRIMARY_K:
        raise RuntimeError("420B Policy-v2 manifest main_k is not 50.")
    if list(manifest.get("primary_subtypes", [])) != [0, 1, 2, 3]:
        raise RuntimeError("420B Policy-v2 primary subtype contract is not [0,1,2,3].")
    return manifest


def prepare_topk(path):
    x = pd.read_csv(path)
    req = {"subtype", "subtype_name", "K", "strategy", "skeleton_key"}
    miss = req - set(x.columns)
    if miss:
        raise KeyError(f"Frozen Policy-v2 Top-K missing fields: {sorted(miss)}")

    x["subtype"] = pd.to_numeric(x["subtype"], errors="raise").astype(int)
    x["K"] = pd.to_numeric(x["K"], errors="raise").astype(int)
    x["skeleton_key"] = x["skeleton_key"].astype(str)

    # 420B v2.0 retains the historical source token FULL_AUDIT_STEP36.
    # It is mapped to EAAF_POLICY_V2 only after the manifest has been validated.
    source_strategy = x["strategy"].astype(str)
    strategy_map = {
        "RAW": "RAW",
        "FULL_AUDIT_STEP36": "EAAF_POLICY_V2",
        "EAAF_POLICY_V2": "EAAF_POLICY_V2",
    }
    unknown = sorted(set(source_strategy) - set(strategy_map))
    if unknown:
        raise RuntimeError(f"Unexpected strategy labels in frozen Top-K: {unknown}")
    x["strategy_source"] = source_strategy
    x["strategy"] = source_strategy.map(strategy_map)

    keep = x[
        x["K"].isin(K_VALUES)
        & x["subtype"].isin(list(PRIMARY_SUBTYPES) + list(SENSITIVITY_SUBTYPES))
        & x["strategy"].isin(["RAW", "EAAF_POLICY_V2"])
    ].copy()

    expected_names = {k: v for k, v in SUBTYPE_NAMES.items()}
    for subtype, K, strategy in [
        (st, k, s)
        for st in list(PRIMARY_SUBTYPES) + list(SENSITIVITY_SUBTYPES)
        for k in K_VALUES
        for s in ("RAW", "EAAF_POLICY_V2")
    ]:
        z = keep[
            keep["subtype"].eq(subtype)
            & keep["K"].eq(K)
            & keep["strategy"].eq(strategy)
        ]
        if len(z) != K or z["skeleton_key"].nunique() != K:
            raise RuntimeError(
                f"Frozen Top-{K} capacity contract failed for "
                f"{SUBTYPE_NAMES[subtype]}/{strategy}: rows={len(z)}, "
                f"unique={z['skeleton_key'].nunique()}, expected={K}"
            )
        if set(z["subtype_name"].astype(str)) != {expected_names[subtype]}:
            raise RuntimeError(
                f"Subtype label mismatch in Top-K for subtype={subtype}: "
                f"{sorted(set(z['subtype_name'].astype(str)))}"
            )

    if keep.duplicated(["subtype", "K", "strategy", "skeleton_key"]).any():
        raise RuntimeError("Duplicate edge records found within a frozen Top-K set.")

    if "gene_a" not in keep.columns or "gene_b" not in keep.columns:
        ep = keep["skeleton_key"].apply(lambda k: pd.Series(split_key(k)))
        if ep.shape[1] != 2:
            raise RuntimeError("Every skeleton_key must contain exactly one gene pair.")
        ep.columns = ["gene_a", "gene_b"]
        keep = pd.concat([keep.reset_index(drop=True), ep.reset_index(drop=True)], axis=1)
    else:
        keep["gene_a"] = keep["gene_a"].astype(str)
        keep["gene_b"] = keep["gene_b"].astype(str)

    if (keep["gene_a"] == keep["gene_b"]).any():
        raise RuntimeError("Self-loop found in frozen Top-K edge set.")

    # Reconstruct the key from the pair fields and require exact agreement.
    reconstructed = keep["gene_a"].astype(str) + "__PAIR__" + keep["gene_b"].astype(str)
    if not reconstructed.equals(keep["skeleton_key"]):
        # The stored gene columns may use the reverse undirected orientation.
        reverse = keep["gene_b"].astype(str) + "__PAIR__" + keep["gene_a"].astype(str)
        if not reverse.equals(keep["skeleton_key"]):
            raise RuntimeError("skeleton_key and gene_a/gene_b fields are inconsistent.")

    return keep.reset_index(drop=True)

def compute_edge_effect(expr,labels,a,b,subtype_name):
    if a not in expr.columns or b not in expr.columns:
        return dict(rho_target=np.nan,rho_rest=np.nan,delta_z=np.nan,n_target=0,n_rest=0)
    y=labels.astype(str).to_numpy(); tm=y==subtype_name; rm=~tm
    xa=pd.to_numeric(expr[a],errors="coerce").to_numpy(float); xb=pd.to_numeric(expr[b],errors="coerce").to_numpy(float)
    rt=safe_spearman(xa[tm],xb[tm]); rr=safe_spearman(xa[rm],xb[rm])
    return dict(rho_target=rt,rho_rest=rr,delta_z=safe_atanh(rt)-safe_atanh(rr),n_target=int(tm.sum()),n_rest=int(rm.sum()))


def compute_all_replication(frozen,tcga_expr,tcga_labels,met_expr,met_labels):
    needed=sorted(set(frozen["gene_a"].astype(str))|set(frozen["gene_b"].astype(str)))
    mt=sorted(set(needed)-set(met_expr.columns)); tt=sorted(set(needed)-set(tcga_expr.columns))
    if tt: raise RuntimeError(f"Frozen edges missing TCGA genes: {tt}")
    if mt: raise RuntimeError(f"Frozen edges missing METABRIC genes: {mt}")
    uniq=frozen[["subtype","subtype_name","skeleton_key","gene_a","gene_b"]].drop_duplicates()
    rows=[]
    for _,r in uniq.iterrows():
        tc=compute_edge_effect(tcga_expr,tcga_labels,r.gene_a,r.gene_b,r.subtype_name)
        me=compute_edge_effect(met_expr,met_labels,r.gene_a,r.gene_b,r.subtype_name)
        s1=sign_nonzero(tc["delta_z"]); s2=sign_nonzero(me["delta_z"])
        match=(bool(s1==s2) if np.isfinite(s1) and np.isfinite(s2) else np.nan)
        rows.append({"subtype":int(r.subtype),"subtype_name":r.subtype_name,"skeleton_key":r.skeleton_key,
                     "gene_a":r.gene_a,"gene_b":r.gene_b,
                     "tcga_rho_target":tc["rho_target"],"tcga_rho_rest":tc["rho_rest"],"tcga_delta_z":tc["delta_z"],
                     "metabric_rho_target":me["rho_target"],"metabric_rho_rest":me["rho_rest"],"metabric_delta_z":me["delta_z"],
                     "direction_match":match,
                     "abs_error_delta_z":abs(me["delta_z"]-tc["delta_z"]) if np.isfinite(me["delta_z"]) and np.isfinite(tc["delta_z"]) else np.nan,
                     "abs_metabric_delta_z":abs(me["delta_z"]) if np.isfinite(me["delta_z"]) else np.nan,
                     "abs_tcga_delta_z":abs(tc["delta_z"]) if np.isfinite(tc["delta_z"]) else np.nan})
    eff=pd.DataFrame(rows)
    return frozen.merge(eff,on=["subtype","subtype_name","skeleton_key","gene_a","gene_b"],how="left",validate="many_to_one")

def summarize_strategy(df):
    rows=[]
    for (st,name,K,strat),z in df.groupby(["subtype","subtype_name","K","strategy"]):
        v=z[np.isfinite(z.tcga_delta_z)&np.isfinite(z.metabric_delta_z)].copy()
        dm=v.direction_match.dropna().astype(bool)
        rows.append({"subtype":int(st),"subtype_name":name,"K":int(K),"strategy":strat,
                     "n_selected":len(z),"n_evaluable":len(v),"direction_match_n":int(dm.sum()),
                     "direction_concordance_rate":float(dm.mean()) if len(dm) else np.nan,
                     "tcga_metabric_spearman":safe_corr(v.tcga_delta_z,v.metabric_delta_z,"spearman"),
                     "tcga_metabric_pearson":safe_corr(v.tcga_delta_z,v.metabric_delta_z,"pearson"),
                     "median_abs_error_delta_z":float(v.abs_error_delta_z.median()),
                     "median_abs_metabric_delta_z":float(v.abs_metabric_delta_z.median()),
                     "median_abs_tcga_delta_z":float(v.abs_tcga_delta_z.median())})
    return pd.DataFrame(rows)

def compare_strategies(s):
    keys=["subtype","subtype_name","K"]; vals=["n_evaluable","direction_concordance_rate","tcga_metabric_spearman",
        "tcga_metabric_pearson","median_abs_error_delta_z","median_abs_metabric_delta_z","median_abs_tcga_delta_z"]
    r=s[s.strategy=="RAW"][keys+vals].rename(columns={c:"raw_"+c for c in vals})
    a=s[s.strategy=="EAAF_POLICY_V2"][keys+vals].rename(columns={c:"audit_"+c for c in vals})
    o=r.merge(a,on=keys,validate="one_to_one")
    o["audit_minus_raw_direction_rate"]=o.audit_direction_concordance_rate-o.raw_direction_concordance_rate
    o["audit_minus_raw_spearman"]=o.audit_tcga_metabric_spearman-o.raw_tcga_metabric_spearman
    o["audit_minus_raw_median_abs_error"]=o.audit_median_abs_error_delta_z-o.raw_median_abs_error_delta_z
    return o

def add_unique_classes(df):
    out=[]
    for (st,name,K),z in df.groupby(["subtype","subtype_name","K"]):
        rk=set(z.loc[z.strategy=="RAW","skeleton_key"]); ak=set(z.loc[z.strategy=="EAAF_POLICY_V2","skeleton_key"]); sh=rk&ak
        r=z[(z.strategy=="RAW")&(~z.skeleton_key.isin(sh))].copy(); r["unique_class"]="RAW_ONLY"
        a=z[(z.strategy=="EAAF_POLICY_V2")&(~z.skeleton_key.isin(sh))].copy(); a["unique_class"]="EAAF_ONLY"
        out.extend([r,a])
    return pd.concat(out,ignore_index=True)

def summarize_unique(df):
    rows=[]
    for (st,name,K,cls),z in df.groupby(["subtype","subtype_name","K","unique_class"]):
        v=z[np.isfinite(z.tcga_delta_z)&np.isfinite(z.metabric_delta_z)]
        dm=v.direction_match.dropna().astype(bool)
        rows.append({"subtype":int(st),"subtype_name":name,"K":int(K),"unique_class":cls,"n":len(v),
                     "direction_concordance_rate":float(dm.mean()) if len(dm) else np.nan,
                     "tcga_metabric_spearman":safe_corr(v.tcga_delta_z,v.metabric_delta_z,"spearman"),
                     "median_abs_error_delta_z":float(v.abs_error_delta_z.median()),
                     "median_abs_metabric_delta_z":float(v.abs_metabric_delta_z.median())})
    return pd.DataFrame(rows)


def balanced_edge_effects(expr,labels,a,b,subtype_name,n_reps,seed):
    y=labels.astype(str).to_numpy(); ti=np.where(y==subtype_name)[0]; ri=np.where(y!=subtype_name)[0]
    n=min(len(ti),len(ri))
    if n<4:return np.full(n_reps,np.nan)
    xa=pd.to_numeric(expr[a],errors="coerce").to_numpy(float); xb=pd.to_numeric(expr[b],errors="coerce").to_numpy(float)
    rng=np.random.default_rng(seed); out=np.full(n_reps,np.nan)
    for i in range(n_reps):
        t=rng.choice(ti,n,replace=False); r=rng.choice(ri,n,replace=False)
        out[i]=safe_atanh(safe_spearman(xa[t],xb[t]))-safe_atanh(safe_spearman(xa[r],xb[r]))
    return out

def balanced_sensitivity(frozen,tcga_expr,tcga_labels,met_expr,met_labels,n_reps):
    uniq=frozen[["subtype","subtype_name","skeleton_key","gene_a","gene_b"]].drop_duplicates()
    rows=[]
    for i,r in uniq.reset_index(drop=True).iterrows():
        seed=SEED+i*1009+int(r.subtype)*100000
        tc=balanced_edge_effects(tcga_expr,tcga_labels,r.gene_a,r.gene_b,r.subtype_name,n_reps,seed)
        me=balanced_edge_effects(met_expr,met_labels,r.gene_a,r.gene_b,r.subtype_name,n_reps,seed+500000)
        t=float(np.nanmedian(tc)); m=float(np.nanmedian(me))
        rows.append({"subtype":int(r.subtype),"subtype_name":r.subtype_name,"skeleton_key":r.skeleton_key,"gene_a":r.gene_a,"gene_b":r.gene_b,
                     "balanced_tcga_median_delta_z":t,"balanced_metabric_median_delta_z":m,
                     "balanced_direction_match":bool(np.sign(t)==np.sign(m)) if np.isfinite(t) and np.isfinite(m) and t!=0 and m!=0 else np.nan,
                     "balanced_abs_error":abs(m-t) if np.isfinite(t) and np.isfinite(m) else np.nan,"n_reps":n_reps})
    edge=pd.DataFrame(rows)
    merged=frozen.merge(edge,on=["subtype","subtype_name","skeleton_key","gene_a","gene_b"],how="left",validate="many_to_one")
    summ=[]
    for (st,name,strat),z in merged.groupby(["subtype","subtype_name","strategy"]):
        dm=z.balanced_direction_match.dropna().astype(bool)
        summ.append({"subtype":int(st),"subtype_name":name,"strategy":strat,"K":PRIMARY_K,"n":len(z),
                     "balanced_direction_concordance_rate":float(dm.mean()) if len(dm) else np.nan,
                     "balanced_tcga_metabric_spearman":safe_corr(z.balanced_tcga_median_delta_z,z.balanced_metabric_median_delta_z,"spearman"),
                     "balanced_median_abs_error":float(z.balanced_abs_error.median())})
    return merged,pd.DataFrame(summ)

def macro_summary(s):
    x=s[s.subtype.isin(PRIMARY_SUBTYPES)&(s.K==PRIMARY_K)]
    rows=[]
    for strat,z in x.groupby("strategy"):
        rows.append({"strategy":strat,"primary_subtype_count":len(z),
                     "macro_mean_direction_concordance_rate":float(z.direction_concordance_rate.mean()),
                     "macro_median_direction_concordance_rate":float(z.direction_concordance_rate.median()),
                     "macro_mean_spearman":float(z.tcga_metabric_spearman.mean()),
                     "macro_median_abs_error":float(z.median_abs_error_delta_z.median())})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(
        description="Compute Step420D independent METABRIC replication results using frozen 420B Policy-v2 edges."
    )
    ap.add_argument("--topk", type=Path, default=DEFAULT_TOPK)
    ap.add_argument("--topk-manifest", type=Path, default=DEFAULT_TOPK.parent / "run_manifest.json")
    ap.add_argument("--tcga-expression", type=Path, default=DEFAULT_TCGA_EXPR)
    ap.add_argument("--tcga-labels", type=Path, default=DEFAULT_TCGA_LABELS)
    ap.add_argument("--metabric-expression", type=Path, default=DEFAULT_MET_EXPR)
    ap.add_argument("--metabric-clinical", type=Path, default=DEFAULT_MET_CLIN)
    ap.add_argument("--balanced-reps", type=int, default=BALANCED_REPS)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()

    inputs = {
        "topk": a.topk,
        "topk_manifest": a.topk_manifest,
        "tcga_expression": a.tcga_expression,
        "tcga_labels": a.tcga_labels,
        "metabric_expression": a.metabric_expression,
        "metabric_clinical": a.metabric_clinical,
    }
    for name, path in inputs.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name} file not found: {path}")

    if int(a.balanced_reps) < 1:
        raise ValueError("--balanced-reps must be at least 1.")
    if Path(a.topk).resolve().parent != Path(a.topk_manifest).resolve().parent:
        raise RuntimeError(
            "The 420B Top-K CSV and its run_manifest.json must be from the same output directory."
        )

    print("[420D Policy-v2] Validating the frozen 420B manifest...")
    topk_manifest = validate_420b_policy_manifest(a.topk_manifest)

    out = a.output_root
    out.mkdir(parents=True, exist_ok=True)

    print("[420D Policy-v2] Loading frozen Top-K candidate sets...")
    frozen = prepare_topk(a.topk)
    frozen.to_csv(out / "00_frozen_edge_sets.csv", index=False)

    topk_qc = (
        frozen.groupby(["subtype", "subtype_name", "K", "strategy"], as_index=False)
        .agg(n_rows=("skeleton_key", "size"), n_unique=("skeleton_key", "nunique"))
    )
    topk_qc["expected"] = topk_qc["K"]
    topk_qc["pass"] = topk_qc["n_rows"].eq(topk_qc["expected"]) & topk_qc["n_unique"].eq(topk_qc["expected"])
    topk_qc.to_csv(out / "00_topk_capacity_qc.csv", index=False)
    if not topk_qc["pass"].all() or len(topk_qc) != 30:
        raise RuntimeError("Frozen Top-K capacity QC failed; expected 30 subtype × K × strategy groups.")

    print("[420D Policy-v2] Loading TCGA-BRCA discovery cohort...")
    tcga_expr, tcga_labels = load_tcga(a.tcga_expression, a.tcga_labels)

    print("[420D Policy-v2] Loading independent METABRIC cohort...")
    met_expr, met_labels, met_qc = load_metabric(a.metabric_expression, a.metabric_clinical)
    write_json(met_qc, out / "QC_metabric_id_alignment.json")

    missing = sorted(set(tcga_expr.columns) - set(met_expr.columns))
    if missing:
        raise RuntimeError("METABRIC missing frozen BRCA102 genes: " + ",".join(missing))
    met_expr = met_expr[list(tcga_expr.columns)].copy()

    print("[420D Policy-v2] Computing frozen-edge subtype-associated effects...")
    long = compute_all_replication(
        frozen, tcga_expr, tcga_labels, met_expr, met_labels
    )
    long.to_csv(out / "01_edge_replication_long.csv", index=False)

    print("[420D Policy-v2] Summarizing each frozen strategy...")
    summ = summarize_strategy(long)
    summ.to_csv(out / "02_strategy_replication_summary.csv", index=False)

    comp = compare_strategies(summ)
    comp.to_csv(out / "03_raw_vs_eaaf_replication_comparison.csv", index=False)

    unique = add_unique_classes(long)
    unique.to_csv(out / "04_unique_edge_replication.csv", index=False)
    unique_summary = summarize_unique(unique)
    unique_summary.to_csv(out / "05_unique_strategy_summary.csv", index=False)

    # K=30/50/100 comparison table for the four primary subtypes.
    sensitivity = comp[
        comp["subtype"].isin(PRIMARY_SUBTYPES)
        & comp["K"].isin(K_VALUES)
    ].copy().sort_values(["subtype", "K"])
    sensitivity.to_csv(out / "06_topk_sensitivity.csv", index=False)

    print("[420D Policy-v2] Running balanced within-cohort subsampling sensitivity...")
    frozen_k50 = frozen[frozen["K"].eq(PRIMARY_K)].copy()
    balanced_edges, balanced_summary = balanced_sensitivity(
        frozen_k50,
        tcga_expr,
        tcga_labels,
        met_expr,
        met_labels,
        a.balanced_reps,
    )
    balanced_edges.to_csv(out / "07_balanced_subsampling_edge_summary.csv", index=False)
    balanced_summary.to_csv(out / "08_balanced_subsampling_strategy_summary.csv", index=False)

    macro = macro_summary(summ)
    macro.to_csv(out / "09_macro_summary.csv", index=False)

    # Direct inputs required by the user's final v1.3 plotting design.
    audit_primary = summ[
        summ["subtype"].isin(PRIMARY_SUBTYPES)
        & summ["K"].eq(PRIMARY_K)
        & summ["strategy"].eq("EAAF_POLICY_V2")
    ].copy().sort_values("subtype")
    raw_reference = summ[
        summ["subtype"].isin(PRIMARY_SUBTYPES)
        & summ["K"].eq(PRIMARY_K)
        & summ["strategy"].eq("RAW")
    ].copy().sort_values("subtype")
    comparison_primary = comp[
        comp["subtype"].isin(PRIMARY_SUBTYPES)
        & comp["K"].eq(PRIMARY_K)
    ].copy().sort_values("subtype")

    if len(audit_primary) != 4 or len(raw_reference) != 4 or len(comparison_primary) != 4:
        raise RuntimeError("Primary K=50 result tables must contain four PAM50-corroborated subtypes.")

    audit_primary.to_csv(out / "00_audit_transportability_primary.csv", index=False)
    raw_reference.to_csv(out / "01_raw_contextual_reference.csv", index=False)
    comparison_primary.to_csv(out / "02_audit_vs_raw_contextual_comparison.csv", index=False)

    # Additional machine-readable panel table with EAAF terminology.
    comparison_export = comparison_primary.rename(columns={
        "audit_direction_concordance_rate": "eaaf_direction_concordance_rate",
        "audit_tcga_metabric_spearman": "eaaf_tcga_metabric_spearman",
        "audit_tcga_metabric_pearson": "eaaf_tcga_metabric_pearson",
        "audit_median_abs_error_delta_z": "eaaf_median_abs_error_delta_z",
    })
    comparison_export.to_csv(out / "02_eaaf_vs_raw_contextual_comparison.csv", index=False)

    primary_rows = comparison_primary.copy()
    lines = [
        "# Step420D Policy-v2 — Independent transportability of EAAF-prioritized candidate relations",
        "",
        "## Status",
        "**PASS**",
        "",
        "## Frozen protocol",
        "- Candidate relations were frozen in TCGA-BRCA using the unchanged 420B Policy-v2 v2.0 ranking.",
        "- METABRIC was used only for independent evaluation; no reranking or edge reselection was performed.",
        "- Primary analysis: Top-50, Basal-like, HER2-enriched, Luminal A and Luminal B.",
        "- Sensitivity analysis: Top-30/Top-100 and exploratory Normal-like subtype.",
        "- For each edge, Δz = atanh(Spearman_target) − atanh(Spearman_rest).",
        "- Direction concordance compares the sign of Δz between TCGA-BRCA and METABRIC.",
        "- Effect-size concordance is Spearman correlation across edge-level Δz values between cohorts.",
        "- Cross-cohort agreement indicates reproducibility of expression coupling, not causal regulation.",
        "",
        "## Primary Top-50 Raw versus EAAF Policy-v2",
        "",
        dataframe_markdown(primary_rows),
        "",
        "## Macro summary",
        "",
        dataframe_markdown(macro[macro["strategy"].isin(["RAW", "EAAF_POLICY_V2"])]),
        "",
        "## Cohort QC",
        "",
        f"- TCGA-BRCA: {len(tcga_labels)} samples, {tcga_expr.shape[1]} genes.",
        f"- METABRIC: {len(met_labels)} recognized samples, {met_expr.shape[1]} matched genes.",
        f"- METABRIC subtype counts: {met_qc['class_counts']}.",
        "",
        "## Strategy naming",
        "",
        "The 420B Policy-v2 frozen Top-K file retains the historical source token `FULL_AUDIT_STEP36`. "
        "After validating the 420B v2.0 manifest and frozen policy SHA256, this token is represented "
        "in Step420D outputs as `EAAF_POLICY_V2`.",
        "",
        "## Interpretation boundary",
        "",
        "METABRIC replication evaluates whether TCGA-prioritized candidate edges retain subtype-associated "
        "expression-coupling patterns in an independent cohort. It does not establish direct regulation, "
        "causal direction, or molecular mechanism.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    topk_hash = sha256_file(a.topk)
    manifest = {
        "protocol": "BRCA_STEP420D_INDEPENDENT_TRANSPORTABILITY_POLICY_V2_V1_0",
        "version": VERSION,
        "status": "PASS",
        "candidate_source": {
            "protocol": topk_manifest["protocol"],
            "audit_source_mode": topk_manifest["audit_source_mode"],
            "policy_v2_frozen_sha256": topk_manifest["policy_v2_frozen_sha256"],
            "topk_csv": str(a.topk),
            "topk_csv_sha256": topk_hash,
            "topk_manifest": str(a.topk_manifest),
            "topk_manifest_sha256": sha256_file(a.topk_manifest),
            "source_strategy_mapping": {
                "RAW": "RAW",
                "FULL_AUDIT_STEP36": "EAAF_POLICY_V2",
            },
        },
        "primary_k": PRIMARY_K,
        "sensitivity_k": list(K_VALUES),
        "primary_subtypes": list(PRIMARY_SUBTYPES),
        "exploratory_subtypes": list(SENSITIVITY_SUBTYPES),
        "balanced_reps": int(a.balanced_reps),
        "cohorts": {
            "tcga_brca": {
                "role": "discovery_and_candidate_selection",
                "n_samples": int(len(tcga_labels)),
                "n_genes": int(tcga_expr.shape[1]),
                "subtype_counts": tcga_labels.value_counts().to_dict(),
            },
            "metabric": {
                "role": "independent_evaluation",
                "n_samples": int(len(met_labels)),
                "n_genes_matched": int(met_expr.shape[1]),
                "qc": met_qc,
            },
        },
        "topk_capacity_qc": topk_qc.to_dict(orient="records"),
        "scientific_firewall": {
            "metabric_reranking": False,
            "metabric_edge_reselection": False,
            "tcga_candidate_sets_changed": False,
            "policy_v2_rules_modified": False,
            "native_audit_rerun": False,
            "graph_context_audit_rerun": False,
            "external_knowledge_audit_rerun": False,
            "causal_claim_allowed": False,
        },
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in inputs.items()
        },
        "outputs": [
            "00_frozen_edge_sets.csv",
            "00_topk_capacity_qc.csv",
            "QC_metabric_id_alignment.json",
            "01_edge_replication_long.csv",
            "02_strategy_replication_summary.csv",
            "03_raw_vs_eaaf_replication_comparison.csv",
            "04_unique_edge_replication.csv",
            "05_unique_strategy_summary.csv",
            "06_topk_sensitivity.csv",
            "07_balanced_subsampling_edge_summary.csv",
            "08_balanced_subsampling_strategy_summary.csv",
            "09_macro_summary.csv",
            "00_audit_transportability_primary.csv",
            "01_raw_contextual_reference.csv",
            "02_audit_vs_raw_contextual_comparison.csv",
            "02_eaaf_vs_raw_contextual_comparison.csv",
            "summary.md",
        ],
    }
    write_json(manifest, out / "run_manifest.json")

    print("[420D Policy-v2] PASS")
    print(f"[output] {out}")
    print(f"[summary] {out / 'summary.md'}")
    print(f"[Panel A input] {out / '01_edge_replication_long.csv'}")
    print(f"[Panel B/C input] {out / '02_audit_vs_raw_contextual_comparison.csv'}")


if __name__ == "__main__":
    main()
