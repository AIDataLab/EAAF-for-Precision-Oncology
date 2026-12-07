#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic multi-cancer GIRAFFE Native Audit bridge v1.2.

Reuses frozen BRCA Step104 fitting, status thresholds and warning rules. The only
scientific adaptation is capacity-aware K=min(300, structural capacity), frozen
before any rebuild and applied consistently to full-fit and every rebuild.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

SHIM_ID='giraffe-native-generic-shim-1.2'

def sha256(path:Path)->str:
    h=hashlib.sha256();
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_module(path:Path,name:str):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None: raise ImportError(path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod

def read_expression(path:Path)->pd.DataFrame:
    df=pd.read_csv(path)
    if 'sample_id' in df.columns: df=df.set_index('sample_id')
    elif not pd.api.types.is_numeric_dtype(df.iloc[:,0]): df=df.set_index(df.columns[0])
    df.columns=[str(c).strip().upper() for c in df.columns]; df=df.apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.to_numpy(float)).all(): raise FloatingPointError('Non-finite expression')
    return df

def read_labels(path:Path,index:pd.Index)->np.ndarray:
    lab=pd.read_csv(path)
    if 'subtype' not in lab.columns: raise KeyError('labels_csv lacks subtype')
    if len(lab)!=len(index): raise ValueError('Expression/label row mismatch')
    if 'sample_id' in lab.columns and lab['sample_id'].astype(str).tolist()!=index.astype(str).tolist(): raise ValueError('Expression/label sample order mismatch')
    return pd.to_numeric(lab['subtype'],errors='raise').astype(int).to_numpy()

def read_matrix(path:Path)->pd.DataFrame:
    df=pd.read_csv(path,index_col=0); df.index=[str(x).strip().upper() for x in df.index]; df.columns=[str(x).strip().upper() for x in df.columns]
    df=df.apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.to_numpy(float)).all(): raise FloatingPointError(f'Non-finite matrix {path}')
    return df

def unique_capacity(genes,tfs): return len({'--'.join(sorted((s,t))) for t in genes for s in tfs if s!=t})
def mean(xs): return float(np.mean(xs)) if xs else float('nan')
def median(xs): return float(np.median(xs)) if xs else float('nan')

def rebuild(legacy,Giraffe,X,motif,ppi,genes,tfs,idx,seed,cache_path):
    if cache_path.is_file(): table=pd.read_parquet(cache_path); reused=True
    else:
        R,_=legacy.fit_giraffe(Giraffe,X[:,idx],motif.copy(),ppi.copy(),int(seed)); table=legacy.skeleton_table(R,genes,tfs,motif)
        cache_path.parent.mkdir(parents=True,exist_ok=True); table.to_parquet(cache_path,index=False); reused=False
    return legacy.rebuild_record(table),reused

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--legacy_runner',type=Path,required=True); ap.add_argument('--giraffe_repo',type=Path,required=True)
    ap.add_argument('--expression_csv',type=Path,required=True); ap.add_argument('--labels_csv',type=Path,required=True); ap.add_argument('--motif_prior',type=Path,required=True); ap.add_argument('--ppi_prior',type=Path,required=True)
    ap.add_argument('--formal_dir',type=Path,required=True); ap.add_argument('--dataset',required=True); ap.add_argument('--subtypes',nargs='+',type=int,required=True); ap.add_argument('--base_seed',type=int,default=2024); ap.add_argument('--requested_native_k',type=int,default=300); ap.add_argument('--out_dir',type=Path,required=True); ap.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True)
    a=ap.parse_args()
    legacy=load_module(a.legacy_runner.resolve(),'giraffe_step104_legacy_generic_v12')
    required=['fit_giraffe','skeleton_table','rebuild_record','normalize_formal_topk_schema','classify_native','warning_flags','BOOTSTRAP_REPEATS','DELETE_REPEATS','DELETE_FRACTION','MIN_SUCCESS_RATE','SMALL_SUBTYPE_THRESHOLD']
    missing=[x for x in required if not hasattr(legacy,x)]
    if missing: raise RuntimeError(f'Legacy Step104 missing: {missing}')
    protocol=(int(legacy.BOOTSTRAP_REPEATS),int(legacy.DELETE_REPEATS),float(legacy.DELETE_FRACTION),float(legacy.MIN_SUCCESS_RATE))
    if protocol!=(30,20,0.2,0.8): raise RuntimeError(f'Unexpected frozen GIRAFFE rebuild protocol: {protocol}')

    repo=a.giraffe_repo.resolve(); sys.path.insert(0,str(repo)); from giraffe import Giraffe
    expr=read_expression(a.expression_csv.resolve()); labels=read_labels(a.labels_csv.resolve(),expr.index); genes=list(expr.columns)
    wanted=sorted(set(map(int,a.subtypes))); observed=sorted(np.unique(labels).astype(int).tolist())
    if wanted!=observed: raise ValueError(f'Subtype mismatch labels={observed}, requested={wanted}')
    motif_df=read_matrix(a.motif_prior.resolve()).loc[genes]; tfs=list(motif_df.columns)
    outside=[t for t in tfs if t not in genes]
    if outside: raise ValueError(f'Source TFs outside analysis universe: {outside}')
    ppi_df=read_matrix(a.ppi_prior.resolve()).loc[tfs,tfs]; motif=motif_df.to_numpy(float); ppi=ppi_df.to_numpy(float)
    if not np.allclose(ppi,ppi.T,atol=1e-8,rtol=0): raise AssertionError('PPI not symmetric')
    if not np.allclose(np.diag(ppi),1.0,atol=1e-8,rtol=0): raise AssertionError('PPI diagonal not all one')
    capacity=unique_capacity(genes,tfs); effective_k=min(int(a.requested_native_k),capacity)
    legacy.TOP_K=int(effective_k)
    fm_path=a.formal_dir/'run_manifest.json'
    if not fm_path.is_file(): raise FileNotFoundError(fm_path)
    fm=json.loads(fm_path.read_text(encoding='utf-8')); fk=int(fm.get('candidate_policy',{}).get('effective_native_k',-1))
    if fk!=effective_k: raise RuntimeError(f'Full-fit K={fk} != Native K={effective_k}')

    out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True); cache=out/'cache'; cache.mkdir(parents=True,exist_ok=True)
    parts=[]; qcs=[]; failures=[]
    for s in wanted:
        X=expr.loc[labels==s,genes].to_numpy(float).T; n=X.shape[1]; small=n<int(legacy.SMALL_SUBTYPE_THRESHOLD)
        bp=a.formal_dir/f'subtype_{s}'/'native_candidates.parquet'
        if not bp.is_file(): raise FileNotFoundError(bp)
        base=pd.read_parquet(bp)
        if len(base)!=effective_k: raise AssertionError(f'subtype {s}: base rows {len(base)} != K {effective_k}')
        base=legacy.normalize_formal_topk_schema(base,s)
        boots=[]; dels=[]; bfail=0; dfail=0
        print(f'[GIRAFFE NATIVE] subtype={s} n={n} K={effective_k} boot={legacy.BOOTSTRAP_REPEATS} del={legacy.DELETE_REPEATS}',flush=True)
        for b in range(int(legacy.BOOTSTRAP_REPEATS)):
            rng=np.random.default_rng(a.base_seed+s*100000+b); idx=rng.integers(0,n,size=n); seed=a.base_seed+1000000+s*10000+b; cp=cache/f'subtype_{s}'/'bootstrap'/f'b{b:03d}.parquet'
            try:
                rec,reused=rebuild(legacy,Giraffe,X,motif,ppi,genes,tfs,idx,seed,cp) if (a.resume or not cp.exists()) else rebuild(legacy,Giraffe,X,motif,ppi,genes,tfs,idx,seed,cp)
                boots.append(rec); print(f'  [BOOT {b+1:02d}/{legacy.BOOTSTRAP_REPEATS}] OK reused={reused}',flush=True)
            except Exception as e: bfail+=1; failures.append({'subtype':s,'phase':'bootstrap','replicate':b,'error':repr(e)}); print(f'  [BOOT FAIL] {e!r}',flush=True)
        keep=max(2,int(round(n*(1.0-float(legacy.DELETE_FRACTION)))))
        for d in range(int(legacy.DELETE_REPEATS)):
            rng=np.random.default_rng(a.base_seed+200000+s*100000+d); idx=np.sort(rng.choice(n,size=keep,replace=False)); seed=a.base_seed+2000000+s*10000+d; cp=cache/f'subtype_{s}'/'deletion'/f'd{d:03d}.parquet'
            try:
                rec,reused=rebuild(legacy,Giraffe,X,motif,ppi,genes,tfs,idx,seed,cp); dels.append(rec); print(f'  [DEL {d+1:02d}/{legacy.DELETE_REPEATS}] OK reused={reused}',flush=True)
            except Exception as e: dfail+=1; failures.append({'subtype':s,'phase':'deletion','replicate':d,'error':repr(e)}); print(f'  [DEL FAIL] {e!r}',flush=True)
        br=len(boots)/int(legacy.BOOTSTRAP_REPEATS); dr=len(dels)/int(legacy.DELETE_REPEATS); subtype_ok=br>=float(legacy.MIN_SUCCESS_RATE) and dr>=float(legacy.MIN_SUCCESS_RATE)
        rows=[]
        for r in base.itertuples(index=False):
            key=str(r.skeleton_key); bs=str(r.source); bt=str(r.target); bsign=int(r.sign); bw=float(r.weight); ba=abs(bw); direct=bool(r.direct_motif_prior_support)
            boot_top=[]; del_top=[]; dirs=[]; signs=[]; ratios=[]; ranks=[]
            # Frozen Step104 semantics: direction/sign/rank/weight consistency are
            # evaluated whenever the skeleton exists in a successful rebuild,
            # irrespective of whether it remains in the rebuild Top-K. Top-K is
            # used only for bootstrap/deletion support.
            for rec in boots+dels:
                rr=rec.get(key)
                if rr is None: continue
                dirs.append(int(rr['source']==bs and rr['target']==bt))
                signs.append(int(rr['sign']==bsign))
                ranks.append(int(rr['rank']))
                if ba>1e-12: ratios.append(float(rr['abs_weight'])/ba)
            for rec in boots:
                rr=rec.get(key); boot_top.append(int(rr is not None and rr['in_topk']))
            for rec in dels:
                rr=rec.get(key); del_top.append(int(rr is not None and rr['in_topk']))
            boot=mean(boot_top); dele=mean(del_top); dirc=mean(dirs); signc=mean(signs)
            status=legacy.classify_native(boot,dele,signc,dirc,subtype_ok)
            rows.append({'method':'giraffe','method_family':'biologically_informed_matrix_factorization','subtype':int(s),'n_samples':int(n),'small_subtype_flag':bool(small),'gene_a':str(r.gene_a),'gene_b':str(r.gene_b),'source':bs,'target':bt,'skeleton_key':key,'candidate_rank':int(r.candidate_rank),'base_edge_score':ba,'base_weight':bw,'base_sign':bsign,'direct_motif_prior_support':direct,'bootstrap_support':boot,'sample_deletion_support':dele,'direction_consistency':dirc,'sign_consistency':signc,'rebuild_abs_weight_ratio_median':median(ratios),'rebuild_rank_median':median(ranks),'bootstrap_success_rate':br,'deletion_success_rate':dr,'necessity_score':np.nan,'edge_sufficiency_score':np.nan,'necessity_evidence_status':'NOT_APPLICABLE_METHOD_SPECIFIC','native_evidence_mode':'EXTERNAL_PRIOR_CONDITIONED_SAMPLE_STABILITY','native_status':status,'warning_flags':legacy.warning_flags(boot,signc,direct),'information_condition':'target_expression_plus_cisbp_motif_plus_string_physical_ppi','independent_evidence_eligibility':'CONDITIONAL_EXTERNAL_PRIOR','graph_context_family_vote_eligibility':'NOT_ELIGIBLE_AS_INDEPENDENT_CF'})
        part=pd.DataFrame(rows); parts.append(part); qcs.append({'subtype':int(s),'n_samples':int(n),'small_subtype_flag':bool(small),'rows':len(part),'bootstrap_success_rate':br,'deletion_success_rate':dr,'subtype_audit_usable':bool(subtype_ok),'bootstrap_failures':bfail,'deletion_failures':dfail,'status_counts':part['native_status'].value_counts().to_dict()})

    audited=pd.concat(parts,ignore_index=True)
    audited.to_parquet(out/'audited_edges.parquet',index=False)
    manifest={'protocol_id':'GIRAFFE_GENERIC_NATIVE_AUDIT_V1_2','generic_shim_id':SHIM_ID,'created_at_utc':datetime.now(timezone.utc).isoformat(),'dataset':a.dataset.upper(),'method':'giraffe','method_family':'biologically_informed_matrix_factorization','reference_blind':True,'reference_evidence_map_read':False,'information_condition':'target_expression_plus_cisbp_motif_plus_string_physical_ppi','independent_evidence_eligibility':'CONDITIONAL_EXTERNAL_PRIOR','graph_context_family_vote_eligibility':'NOT_ELIGIBLE_AS_INDEPENDENT_CF','candidate_policy':{'requested_native_k':int(a.requested_native_k),'effective_native_k':effective_k,'unique_skeleton_capacity':capacity,'capacity_limited':effective_k<int(a.requested_native_k)},'rebuild_protocol':{'bootstrap_repeats':int(legacy.BOOTSTRAP_REPEATS),'deletion_repeats':int(legacy.DELETE_REPEATS),'delete_fraction':float(legacy.DELETE_FRACTION),'min_success_rate':float(legacy.MIN_SUCCESS_RATE)},'subtype_qc':qcs,'failures':failures,'inputs':{'expression_csv':str(a.expression_csv.resolve()),'labels_csv':str(a.labels_csv.resolve()),'motif_prior':str(a.motif_prior.resolve()),'ppi_prior':str(a.ppi_prior.resolve()),'formal_dir':str(a.formal_dir.resolve())},'legacy_runner':str(a.legacy_runner.resolve()),'legacy_runner_sha256':sha256(a.legacy_runner.resolve())}
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8')
    qcdf=pd.DataFrame([{**{k:v for k,v in q.items() if k!='status_counts'},'status_counts':json.dumps(q['status_counts'],ensure_ascii=False,sort_keys=True)} for q in qcs])
    lines=['# GIRAFFE Generic Native Audit v1.2','',f'- Dataset: `{a.dataset.upper()}`',f'- Requested Native K: `{a.requested_native_k}`',f'- Effective Native K: `{effective_k}`',f'- Capacity limited: `{effective_k<int(a.requested_native_k)}`','- Native evidence: sample-rebuild stability conditional on fixed CIS-BP/STRING priors','- Independent biological evidence eligibility: `CONDITIONAL_EXTERNAL_PRIOR`','- Independent Graph-Context family vote: `NOT_ELIGIBLE_AS_INDEPENDENT_CF`','','## Subtype QC','',qcdf.to_markdown(index=False)]
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('[PASS] generic GIRAFFE Native Audit v1.2',flush=True)

if __name__=='__main__': main()
