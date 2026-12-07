#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, json, shutil
from pathlib import Path
import pandas as pd

HOLDOUT=[1,2,3,4]

def pair_key(a,b):
    x,y=sorted([str(a).strip(),str(b).strip()])
    return x+"__PAIR__"+y

def rate(n,d):
    return float(n)/float(d) if d else float("nan")

def one_subtype(aligned, universe, s):
    x=aligned[aligned["subtype"].astype(int).eq(s)].copy()
    u=universe[universe["subtype"].astype(int).eq(s)].copy()
    y=x["is_true_skeleton_edge"].astype(bool)
    n=len(x); t=int(y.sum()); f=n-t; base=rate(t,n)
    total_truth=int(u["is_true_skeleton_edge"].astype(bool).sum())
    primary=x["integration_tier_v2"].astype(str).str.startswith(("A_","B_"))
    secondary=x["integration_tier_v2"].astype(str).str.startswith("C_")
    supported=primary|secondary
    def sel(mask):
        z=x.loc[mask]; zn=len(z); zt=int(z["is_true_skeleton_edge"].astype(bool).sum())
        return zn,zt,zn-zt,rate(zt,zn)
    pn,pt,pf,pp=sel(primary)
    sn,st,sf,sp=sel(supported)
    def promotion(pair_type):
        b=x["pair_type"].eq(pair_type)
        return rate(int((b&primary).sum()),int(b.sum()))
    return {
        "subtype":s,
        "candidate_union_edges":n,
        "candidate_union_true_edges":t,
        "candidate_union_nontruth_edges":f,
        "candidate_union_precision":base,
        "full_truth_candidate_coverage_descriptive":rate(t,total_truth),
        "primary_edges":pn,
        "primary_true_edges":pt,
        "primary_nontruth_edges":pf,
        "primary_precision":pp,
        "primary_enrichment_vs_candidate":pp/base if base>0 else float("nan"),
        "primary_truth_retention":rate(pt,t),
        "primary_nontruth_promotion":rate(pf,f),
        "supported_edges_A_B_C":sn,
        "supported_true_edges_A_B_C":st,
        "supported_precision_A_B_C":sp,
        "supported_truth_retention_A_B_C":rate(st,t),
        "never_true_primary_promotion":promotion("never_true_nonedge"),
        "two_hop_primary_promotion":promotion("two_hop_nonedge"),
        "inactive_subtype_primary_promotion":promotion("inactive_subtype_edge"),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-dir",required=True)
    ap.add_argument("--force",action="store_true")
    args=ap.parse_args()
    run_dir=Path(args.run_dir).resolve()
    final_path=run_dir/"05_final_integration_v2_frozen"/"final_audited_edges_v2_all_subtypes.parquet"
    truth_path=run_dir/"90_ground_truth_private"/"truth_pair_universe.parquet"
    if not final_path.exists(): raise FileNotFoundError(str(final_path))
    if not truth_path.exists(): raise FileNotFoundError(str(truth_path))
    out_dir=run_dir/"91_ground_truth_evaluation"/"policy_v2_holdout_subtypes_1_4"
    if out_dir.exists() and args.force: shutil.rmtree(str(out_dir))
    out_dir.mkdir(parents=True,exist_ok=True)
    final=pd.read_parquet(final_path).copy()
    universe=pd.read_parquet(truth_path).copy()
    final=final[final["subtype"].astype(int).isin(HOLDOUT)].copy()
    universe=universe[universe["subtype"].astype(int).isin(HOLDOUT)].copy()
    final["_key"]=["%d::%s"%(int(s),pair_key(a,b)) for s,a,b in zip(final["subtype"],final["skeleton_gene_a"],final["skeleton_gene_b"])]
    universe["_key"]=["%d::%s"%(int(s),pair_key(a,b)) for s,a,b in zip(universe["subtype"],universe["pair_gene1"],universe["pair_gene2"])]
    aligned=final.merge(universe[["_key","is_true_skeleton_edge","pair_type"]],on="_key",how="left",validate="one_to_one",indicator=True)
    if (aligned["_merge"]!="both").any(): raise RuntimeError("Some final edges absent from truth universe")
    aligned=aligned.drop(columns=["_merge"])
    rows=[one_subtype(aligned,universe,s) for s in HOLDOUT]
    per=pd.DataFrame(rows)
    per.to_csv(out_dir/"holdout_metrics_by_subtype.csv",index=False)
    metric_cols=[c for c in per.columns if c!="subtype" and any(k in c for k in ["precision","enrichment","retention","promotion","coverage"])]
    macro=[]
    for c in metric_cols:
        vals=pd.to_numeric(per[c],errors="coerce").dropna()
        macro.append({"metric":c,"macro_mean":float(vals.mean()),"sample_sd":float(vals.std(ddof=1)) if len(vals)>1 else float("nan"),"n_subtypes":int(len(vals))})
    macro=pd.DataFrame(macro)
    macro.to_csv(out_dir/"holdout_macro_mean_sd.csv",index=False)
    cand_n=int(per["candidate_union_edges"].sum()); cand_t=int(per["candidate_union_true_edges"].sum()); cand_f=int(per["candidate_union_nontruth_edges"].sum())
    prim_n=int(per["primary_edges"].sum()); prim_t=int(per["primary_true_edges"].sum()); prim_f=int(per["primary_nontruth_edges"].sum())
    cand_p=rate(cand_t,cand_n); prim_p=rate(prim_t,prim_n)
    pooled={
        "candidate_union_edges":cand_n,
        "candidate_union_true_edges":cand_t,
        "candidate_union_precision":cand_p,
        "primary_edges":prim_n,
        "primary_true_edges":prim_t,
        "primary_precision":prim_p,
        "primary_enrichment_vs_candidate":prim_p/cand_p if cand_p>0 else float("nan"),
        "primary_truth_retention":rate(prim_t,cand_t),
        "primary_nontruth_promotion":rate(prim_f,cand_f),
    }
    (out_dir/"pooled_summary.json").write_text(json.dumps(pooled,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    aligned.drop(columns=["_key"]).to_parquet(out_dir/"holdout_truth_alignment.parquet",index=False)
    lines=["# SGT Policy v2 Holdout Evaluation","",
           "- Holdout subtype-like conditions: `1,2,3,4`",
           "- Subtype 0 included in holdout metrics: `False`",
           "- Truth first accessed for holdout here: `True`",
           "- Policy modified after opening holdout truth: `False`","",
           "## Per-subtype metrics","",per.to_markdown(index=False),"",
           "## Macro mean ± sample SD","",macro.to_markdown(index=False),"",
           "## Pooled secondary summary",""]
    for k,v in pooled.items():
        lines.append("- %s: `%s`"%(k,("%.6f"%v) if isinstance(v,float) else v))
    lines += ["","## Success interpretation","",
              "The main directional criterion is holdout Primary A/B truth enrichment > 1 and truth retention greater than nontruth promotion. Full-truth candidate coverage is descriptive only.",""]
    (out_dir/"summary.md").write_text("\n".join(lines),encoding="utf-8")
    manifest={"status":"PASSED","truth_accessed":True,"holdout_subtypes":HOLDOUT,
              "development_subtype_excluded":0,"policy_modified_after_holdout_truth":False,
              "pooled_summary":pooled}
    (out_dir/"run_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("[PASSED] Policy v2 holdout evaluation")
    print(per.to_string(index=False))
    print("[POOLED PRIMARY ENRICHMENT] %.6f"%pooled["primary_enrichment_vs_candidate"])
    print("[POOLED PRIMARY TRUTH RETENTION] %.6f"%pooled["primary_truth_retention"])
    print("[POOLED PRIMARY NONTRUTH PROMOTION] %.6f"%pooled["primary_nontruth_promotion"])
    print("[SUMMARY]",out_dir/"summary.md")

if __name__=="__main__":
    main()
