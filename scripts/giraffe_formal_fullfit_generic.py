#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic multi-cancer GIRAFFE formal full-fit bridge v1.2.

Scientific semantics are inherited from frozen BRCA Step103. This bridge only
removes BRCA-specific sample/gene/subtype/prior-path assumptions and introduces
a preregistered capacity-limited Native K when the structural candidate universe
contains fewer than 300 unique skeletons (e.g. OV).
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

SHIM_ID = "giraffe-formal-fullfit-generic-shim-1.2"


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def load_module(path: Path, name: str):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None: raise ImportError(path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod


def read_expression(path: Path) -> pd.DataFrame:
    df=pd.read_csv(path)
    if df.empty: raise ValueError(f"Empty expression: {path}")
    if 'sample_id' in df.columns: df=df.set_index('sample_id')
    elif not pd.api.types.is_numeric_dtype(df.iloc[:,0]): df=df.set_index(df.columns[0])
    df.columns=[str(c).strip().upper() for c in df.columns]
    if df.columns.duplicated().any(): raise ValueError('Duplicate genes after normalization')
    df=df.apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.to_numpy(float)).all(): raise FloatingPointError('Non-finite expression')
    return df


def read_labels(path: Path, expression_index: pd.Index) -> np.ndarray:
    lab=pd.read_csv(path)
    if 'subtype' not in lab.columns: raise KeyError('labels_csv lacks subtype')
    if len(lab)!=len(expression_index): raise ValueError('Expression/label row mismatch')
    if 'sample_id' in lab.columns and lab['sample_id'].astype(str).tolist()!=expression_index.astype(str).tolist():
        raise ValueError('Expression/label sample order mismatch')
    return pd.to_numeric(lab['subtype'],errors='raise').astype(int).to_numpy()


def read_matrix(path: Path) -> pd.DataFrame:
    df=pd.read_csv(path,index_col=0)
    df.index=[str(x).strip().upper() for x in df.index]
    df.columns=[str(x).strip().upper() for x in df.columns]
    if df.index.duplicated().any() or pd.Index(df.columns).duplicated().any(): raise ValueError(f'Duplicate prior labels: {path}')
    df=df.apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.to_numpy(float)).all(): raise FloatingPointError(f'Non-finite prior: {path}')
    return df


def unique_capacity(genes, tfs):
    return len({'--'.join(sorted((s,t))) for t in genes for s in tfs if s!=t})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--legacy_runner',type=Path,required=True)
    ap.add_argument('--giraffe_repo',type=Path,required=True)
    ap.add_argument('--expression_csv',type=Path,required=True)
    ap.add_argument('--labels_csv',type=Path,required=True)
    ap.add_argument('--motif_prior',type=Path,required=True)
    ap.add_argument('--ppi_prior',type=Path,required=True)
    ap.add_argument('--dataset',required=True)
    ap.add_argument('--subtypes',nargs='+',type=int,required=True)
    ap.add_argument('--base_seed',type=int,default=2024)
    ap.add_argument('--native_k',type=int,default=300)
    ap.add_argument('--benchmark_k',type=int,default=30)
    ap.add_argument('--out_dir',type=Path,required=True)
    a=ap.parse_args()

    legacy=load_module(a.legacy_runner.resolve(),'giraffe_step103_legacy_generic_v12')
    required=['run_giraffe','edges_from_R','MAX_ITER','MIN_ITER','LR','L1']
    missing=[x for x in required if not hasattr(legacy,x)]
    if missing: raise RuntimeError(f'Legacy Step103 missing: {missing}')

    repo=a.giraffe_repo.resolve(); sys.path.insert(0,str(repo)); from giraffe import Giraffe
    expr=read_expression(a.expression_csv.resolve())
    labels=read_labels(a.labels_csv.resolve(),expr.index)
    genes=list(expr.columns)
    wanted=sorted(set(map(int,a.subtypes)))
    observed=sorted(np.unique(labels).astype(int).tolist())
    if observed!=wanted: raise ValueError(f'Subtype contract mismatch labels={observed}, requested={wanted}')

    motif_df=read_matrix(a.motif_prior.resolve())
    missing_genes=[g for g in genes if g not in motif_df.index]
    if missing_genes: raise ValueError(f'Motif prior lacks genes: {missing_genes[:20]}')
    motif_df=motif_df.loc[genes]
    tfs=list(motif_df.columns)
    if not tfs: raise RuntimeError('No GIRAFFE source TFs')
    outside=[t for t in tfs if t not in genes]
    if outside: raise ValueError(f'Source TFs outside analysis universe: {outside}')
    ppi_df=read_matrix(a.ppi_prior.resolve())
    missing_tfs=[t for t in tfs if t not in ppi_df.index or t not in ppi_df.columns]
    if missing_tfs: raise ValueError(f'PPI lacks source TFs: {missing_tfs}')
    ppi_df=ppi_df.loc[tfs,tfs]
    motif=motif_df.to_numpy(float); ppi=ppi_df.to_numpy(float)
    if not np.allclose(ppi,ppi.T,atol=1e-8,rtol=0): raise AssertionError('PPI not symmetric')
    if not np.allclose(np.diag(ppi),1.0,atol=1e-8,rtol=0): raise AssertionError('PPI diagonal not all one')
    denom=float(np.sqrt(np.trace(motif.T@motif)))
    if not np.isfinite(denom) or denom<=0: raise ValueError('Invalid motif normalization denominator')
    motif_norm=motif/denom

    capacity=unique_capacity(genes,tfs)
    effective_k=min(int(a.native_k),int(capacity))
    if effective_k<int(a.benchmark_k): raise RuntimeError(f'Capacity {capacity} < benchmark K {a.benchmark_k}')

    out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    summaries=[]; top_sets={}
    print(f'[GIRAFFE GENERIC FULLFIT] dataset={a.dataset.upper()} genes={len(genes)} tfs={len(tfs)} capacity={capacity} requested_k={a.native_k} effective_k={effective_k}',flush=True)
    for s in wanted:
        X=expr.loc[labels==s,genes].to_numpy(float).T
        if X.shape[1]<2: raise ValueError(f'subtype {s} has too few samples')
        seed=int(a.base_seed+s*10007)
        model,runtime,converged,logs=legacy.run_giraffe(Giraffe=Giraffe,X=X,motif=motif.copy(),ppi=ppi.copy(),seed=seed)
        R=np.asarray(model.get_regulation(),dtype=float); TFA=np.asarray(model.get_tfa(),dtype=float)
        if R.shape!=motif.shape: raise AssertionError(f'subtype {s}: R shape {R.shape} != {motif.shape}')
        if TFA.shape!=(len(tfs),X.shape[1]): raise AssertionError(f'subtype {s}: TFA shape {TFA.shape}')
        if not np.isfinite(R).all() or not np.isfinite(TFA).all(): raise FloatingPointError(f'subtype {s}: non-finite output')
        directed,skeleton=legacy.edges_from_R(R=R,genes=genes,tfs=tfs,motif_binary=motif)
        if len(skeleton)!=capacity: raise AssertionError(f'subtype {s}: skeleton {len(skeleton)} != capacity {capacity}')
        top=skeleton.head(effective_k).copy(); top_sets[s]=set(top['skeleton_key'].astype(str))
        preview=top.head(int(a.benchmark_k)).copy()
        sd=out/f'subtype_{s}'; sd.mkdir(parents=True,exist_ok=True)
        np.save(sd/'R.npy',R); np.save(sd/'TFA.npy',TFA)
        directed.to_parquet(sd/'directed_edges.parquet',index=False)
        skeleton.to_parquet(sd/'skeleton_candidates.parquet',index=False)
        top.to_parquet(sd/'native_candidates.parquet',index=False)
        preview.to_parquet(sd/'benchmark_preview_top30.parquet',index=False)
        delta=R-motif_norm
        if hasattr(legacy,'pearson_flat'): corr=float(legacy.pearson_flat(R,motif_norm))
        else: corr=float(np.corrcoef(R.ravel(),motif_norm.ravel())[0,1]) if R.size>1 else float('nan')
        summaries.append({'subtype':int(s),'n_samples':int(X.shape[1]),'seed':seed,'runtime_sec':float(runtime),'converged_by_giraffe_criterion':bool(converged),'R_finite':True,'TFA_finite':True,'source_tf_count':len(tfs),'unique_skeleton_count':len(skeleton),'effective_native_k':effective_k,'native_candidate_count':len(top),'benchmark_preview_count':len(preview),'topk_direct_motif_support_fraction':float(top['direct_motif_prior_support'].mean()),'R_vs_internal_normalized_prior_pearson':corr,'R_vs_internal_normalized_prior_relative_l2_delta':float(np.linalg.norm(delta)/max(np.linalg.norm(motif_norm),1e-12)),'giraffe_log_messages':logs})
        print(f'[GIRAFFE FULLFIT OK] subtype={s} n={X.shape[1]} skeletons={len(skeleton)} K={effective_k}',flush=True)

    pair=[]
    for i,s1 in enumerate(wanted):
        for s2 in wanted[i+1:]:
            u=top_sets[s1]|top_sets[s2]; pair.append({'subtype_a':s1,'subtype_b':s2,'topk_jaccard':float(len(top_sets[s1]&top_sets[s2])/len(u)) if u else 1.0})
    pd.DataFrame(summaries).to_csv(out/'formal_fullfit_subtype_summary.csv',index=False)
    pd.DataFrame(pair).to_csv(out/'formal_fullfit_pairwise_topk_jaccard.csv',index=False)
    all_pass=all(r['converged_by_giraffe_criterion'] and r['R_finite'] and r['TFA_finite'] and r['native_candidate_count']==effective_k for r in summaries)
    manifest={'protocol_id':'GIRAFFE_GENERIC_FORMAL_FULLFIT_V1_2','generic_shim_id':SHIM_ID,'created_at_utc':datetime.now(timezone.utc).isoformat(),'dataset':a.dataset.upper(),'method':'giraffe','method_family':'biologically_informed_matrix_factorization','reference_blind':True,'reference_evidence_map_read':False,'information_condition':'target_expression_plus_cisbp_motif_plus_string_physical_ppi','independent_evidence_eligibility':'CONDITIONAL_EXTERNAL_PRIOR','graph_context_family_vote_eligibility':'NOT_ELIGIBLE_AS_INDEPENDENT_CF','formal_parameters':{k:getattr(legacy,k) for k in ['MAX_ITER','MIN_ITER','LR','L1']},'candidate_policy':{'requested_native_k':int(a.native_k),'effective_native_k':effective_k,'unique_skeleton_capacity':capacity,'capacity_limited':effective_k<int(a.native_k),'benchmark_k':int(a.benchmark_k),'ranking_score':'abs(R[source_tf -> target_gene])','self_loops':'excluded'},'gate':{'formal_fullfit_pass':bool(all_pass),'decision':'READY_FOR_GIRAFFE_NATIVE_AUDIT' if all_pass else 'BLOCKED_FORMAL_FULLFIT'},'inputs':{'expression_csv':str(a.expression_csv.resolve()),'expression_sha256':sha256(a.expression_csv.resolve()),'labels_csv':str(a.labels_csv.resolve()),'labels_sha256':sha256(a.labels_csv.resolve()),'motif_prior':str(a.motif_prior.resolve()),'motif_prior_sha256':sha256(a.motif_prior.resolve()),'ppi_prior':str(a.ppi_prior.resolve()),'ppi_prior_sha256':sha256(a.ppi_prior.resolve())},'subtype_summary':summaries,'pairwise_topk_jaccard':pair,'legacy_runner':str(a.legacy_runner.resolve()),'legacy_runner_sha256':sha256(a.legacy_runner.resolve())}
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8')
    lines=['# GIRAFFE Generic Formal Full-Fit v1.2','',f'- Dataset: `{a.dataset.upper()}`',f'- Genes: `{len(genes)}`',f'- Source TFs: `{len(tfs)}`',f'- Unique skeleton capacity: `{capacity}`',f'- Requested Native K: `{a.native_k}`',f'- Effective Native K: `{effective_k}`',f'- Capacity limited: `{effective_k<int(a.native_k)}`','- Reference Map used: `False`','- Evidence role: `CONDITIONAL_EXTERNAL_PRIOR`','','## Subtype summary','',pd.DataFrame(summaries).drop(columns=['giraffe_log_messages'],errors='ignore').to_markdown(index=False)]
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if not all_pass: raise RuntimeError('GIRAFFE formal full-fit gate failed; see run_manifest.json')
    print('[PASS] generic GIRAFFE full-fit v1.2',flush=True)

if __name__=='__main__': main()
