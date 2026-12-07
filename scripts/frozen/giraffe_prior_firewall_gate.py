from __future__ import annotations

import argparse, hashlib, json, re, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

PROTOCOL_ID = 'BRCA_GIRAFFE_PRIOR_FIREWALL_GATE_V1_2'
ADAPTATION_ID = 'GIRAFFE_BRCA_CISBP_HG38_ADAPTED_PRIOR_V1_0'
MEME_URL = 'https://raw.githubusercontent.com/ruochiz/FigRmotifs/main/human_pfms_v4_meme.txt'
TSS_URL = 'https://raw.githubusercontent.com/ruochiz/FigRmotifs/main/hg38TSSRanges.txt'
UCSC_API = 'https://api.genome.ucsc.edu/getData/sequence'
EXPECTED_RDS_MD5 = '9a4415a875c04798aa95b5b469c94c96'
SUBTYPE_COUNTS = {0:119,1:54,2:320,3:124,4:21}
UP, DOWN, PTHRESH, TOPK = 750, 250, 1e-4, 300


def hfile(path, alg='sha256'):
    h = hashlib.new(alg)
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def download(url, out, tries=5):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    err = None
    for i in range(tries):
        try:
            print(f'[DOWNLOAD] attempt {i+1}/{tries}: {url}', flush=True)
            req = Request(url, headers={'User-Agent':'Mozilla/5.0'})
            with urlopen(req, timeout=90) as r, open(out,'wb') as f:
                shutil.copyfileobj(r,f)
            if out.stat().st_size == 0:
                raise RuntimeError('empty download')
            print(f'[DOWNLOAD OK] {out} ({out.stat().st_size} bytes)', flush=True)
            return
        except Exception as e:
            err = e
            print(f'[DOWNLOAD RETRY] {type(e).__name__}: {e}', flush=True)
            if out.exists(): out.unlink()
            time.sleep(2*(i+1))
    raise RuntimeError(f'download failed: {url}') from err


def read_expr(path):
    df = pd.read_csv(path)
    if str(df.columns[0]).strip().lower() in {'sample','sample_id','sampleid','id','index','unnamed: 0'}:
        df = df.iloc[:,1:]
    df = df.apply(pd.to_numeric, errors='coerce')
    if df.isna().any().any(): raise ValueError('expression contains NaN/non-numeric values')
    df.columns = [str(c).strip().upper() for c in df.columns]
    if pd.Index(df.columns).duplicated().any(): raise ValueError('duplicate BRCA gene symbols')
    return df


def read_labels(path):
    df = pd.read_csv(path)
    cand = [c for c in df.columns if str(c).strip().lower() in {'label','labels','subtype','class','y'}]
    c = cand[0] if cand else df.columns[-1]
    return pd.to_numeric(df[c], errors='raise').astype(int).to_numpy()


def read_ppi(path):
    df = pd.read_csv(path, index_col=0)
    df.index = [str(x).strip().upper() for x in df.index]
    df.columns = [str(x).strip().upper() for x in df.columns]
    df = df.apply(pd.to_numeric, errors='coerce')
    if df.isna().any().any(): raise ValueError('PPI contains NaN/non-numeric values')
    if df.shape[0] != df.shape[1] or set(df.index) != set(df.columns): raise ValueError('PPI must be square with matching TF labels')
    df = df.loc[df.index, df.index]
    if not np.allclose(df.to_numpy(), df.to_numpy().T, atol=1e-8, rtol=0): raise ValueError('PPI is not symmetric')
    return df


def motif_ids(meme):
    out=[]
    rgx=re.compile(r'^MOTIF\s+(\S+)')
    with open(meme, encoding='utf-8', errors='replace') as f:
        for line in f:
            m=rgx.match(line)
            if m: out.append(m.group(1).upper())
    return out


def fetch_seq(chrom, start, end, tries=5):
    url = UCSC_API + '?' + urlencode({'genome':'hg38','chrom':chrom,'start':start,'end':end})
    err=None
    for i in range(tries):
        try:
            req=Request(url, headers={'User-Agent':'Mozilla/5.0'})
            with urlopen(req, timeout=60) as r:
                obj=json.loads(r.read().decode())
            dna=str(obj['dna']).upper()
            if len(dna) != end-start: raise RuntimeError('sequence length mismatch')
            return dna
        except Exception as e:
            err=e; time.sleep(2*(i+1))
    raise RuntimeError(f'UCSC sequence fetch failed: {chrom}:{start}-{end}') from err


def build_promoters(tss, genes, fasta, meta_csv):
    tss=tss.copy()
    tss['gene_name']=tss['gene_name'].astype(str).str.strip().str.upper()
    tss=tss[tss['gene_name'].isin(set(genes))]
    rows=[]; seen=set()
    total = len(tss)
    print(f'[PROMOTER] matched TSS rows/transcripts: {total}', flush=True)
    with open(fasta,'w') as fo:
        for idx, r in enumerate(tss.itertuples(index=False), start=1):
            if idx == 1 or idx % 25 == 0 or idx == total:
                print(f'[PROMOTER] fetching {idx}/{total}: {r.gene_name} {r.transcript_id}', flush=True)
            key=(r.gene_name, str(r.transcript_id), str(r.seqnames), int(r.start), str(r.strand))
            if key in seen: continue
            seen.add(key)
            tss0=int(r.start)
            if r.strand=='+': lo=max(0,tss0-UP); hi=tss0+DOWN
            elif r.strand=='-': lo=max(0,tss0-DOWN); hi=tss0+UP
            else: continue
            dna=fetch_seq(str(r.seqnames), lo, hi)
            tx=re.sub(r'[^A-Za-z0-9_.-]','_',str(r.transcript_id))
            sid=f'{r.gene_name}__{tx}'
            fo.write(f'>{sid}\n')
            for i in range(0,len(dna),80): fo.write(dna[i:i+80]+'\n')
            rows.append({'sequence_id':sid,'gene_name':r.gene_name,'transcript_id':r.transcript_id,
                         'chrom':r.seqnames,'tss':tss0,'strand':r.strand,'promoter_start':lo,'promoter_end':hi})
    meta=pd.DataFrame(rows); meta.to_csv(meta_csv,index=False); return meta


def run_fimo(fimo, meme, fasta, selected_tfs, out):
    cmd=[fimo,'--text','--no-qvalue','--thresh',str(PTHRESH),'--bgfile','motif-file']
    for tf in selected_tfs: cmd += ['--motif',tf]
    cmd += [str(meme),str(fasta)]
    with open(out,'w') as fo:
        p=subprocess.run(cmd, stdout=fo, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0: raise RuntimeError('FIMO failed:\n'+p.stderr[-4000:])


def parse_fimo(path):
    try: df=pd.read_csv(path, sep='\t', comment='#')
    except pd.errors.EmptyDataError: return pd.DataFrame(columns=['source_tf','target_gene','p_value'])
    mc='motif_id' if 'motif_id' in df.columns else df.columns[0]
    sc='sequence_name' if 'sequence_name' in df.columns else ('sequence name' if 'sequence name' in df.columns else None)
    pc=next((c for c in ['p-value','pvalue','p_value'] if c in df.columns),None)
    if sc is None or pc is None: raise ValueError(f'unrecognized FIMO columns: {list(df.columns)}')
    z=pd.DataFrame({'source_tf':df[mc].astype(str).str.upper(),
                    'target_gene':df[sc].astype(str).str.split('__',n=1).str[0].str.upper(),
                    'p_value':pd.to_numeric(df[pc],errors='coerce')})
    return z[np.isfinite(z.p_value) & (z.p_value<=PTHRESH)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--expression_csv',type=Path,default=Path('/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv'))
    ap.add_argument('--labels_csv',type=Path,default=Path('/data/WJR/gesubnet_agent/1_audit_framework_v2/network_inputs/BRCA/tree_grn/BRCA_sample_labels.csv'))
    ap.add_argument('--ppi_csv',type=Path,default=Path('/data/WJR/gesubnet_agent/external/giraffe/notebooks/data/breast/ppi_matrix.csv'))
    ap.add_argument('--cisbp_rds',type=Path,default=Path('/data/WJR/gesubnet_agent/external/giraffe_external_assets/cisBP_human_pfms_2021.rds'))
    ap.add_argument('--asset_dir',type=Path,default=Path('/data/WJR/gesubnet_agent/external/giraffe_external_assets/figr_cisbp_hg38'))
    ap.add_argument('--out_dir',type=Path,default=Path('/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/BRCA_results_expanded_v1/24_giraffe_prior_firewall_gate_v1_2'))
    ap.add_argument('--fimo',default='fimo')
    a=ap.parse_args(); a.asset_dir.mkdir(parents=True,exist_ok=True); a.out_dir.mkdir(parents=True,exist_ok=True)

    print('[START] Step101 v1.2 GIRAFFE prior/firewall gate', flush=True)
    print('[INPUT] reading frozen BRCA expression / labels / GIRAFFE breast PPI ...', flush=True)
    expr=read_expr(a.expression_csv); labels=read_labels(a.labels_csv); ppi=read_ppi(a.ppi_csv)
    if expr.shape!=(638,102): raise AssertionError(expr.shape)
    counts={int(s):int(np.sum(labels==s)) for s in sorted(np.unique(labels))}
    if counts!=SUBTYPE_COUNTS: raise AssertionError(counts)
    genes=list(expr.columns); gset=set(genes)
    print(f'[INPUT OK] expression={expr.shape}, PPI={ppi.shape}, subtype_counts={counts}', flush=True)

    fimo=shutil.which(a.fimo)
    if fimo is None:
        report={'protocol_id':PROTOCOL_ID,'adaptation_id':ADAPTATION_ID,'reference_blind':True,
                'reference_evidence_map_read':False,'gate':{'decision':'BLOCKED_MISSING_FIMO'},
                'install_hint':'conda install -c bioconda meme'}
        rp=a.out_dir/'giraffe_prior_firewall_report_v1_2.json'; rp.write_text(json.dumps(report,indent=2))
        print('[STOP] FIMO not found.', flush=True)
        print('Install with: conda install -c bioconda meme', flush=True)
        print('Report:', rp, flush=True)
        return
    print(f'[FIMO OK] {fimo}', flush=True)

    meme=a.asset_dir/'human_pfms_v4_meme.txt'; tssp=a.asset_dir/'hg38TSSRanges.txt'
    if not meme.exists():
        download(MEME_URL,meme)
    else:
        print(f'[ASSET] reuse {meme} ({meme.stat().st_size} bytes)', flush=True)
    if not tssp.exists():
        download(TSS_URL,tssp)
    else:
        print(f'[ASSET] reuse {tssp} ({tssp.stat().st_size} bytes)', flush=True)

    mids=motif_ids(meme); selected=sorted(set(mids)&set(ppi.index)&gset)
    print(f'[TF OVERLAP] motif IDs={len(mids)}, selected BRCA/PPI TFs={len(selected)}', flush=True)
    if not selected: raise RuntimeError('No overlap among CIS-BP motifs, BRCA-102 genes and GIRAFFE PPI TFs')

    print('[TSS] reading hg38 TSS table ...', flush=True)
    tss=pd.read_csv(tssp,sep='\t')
    fasta=a.out_dir/'brca102_hg38_promoters.fa'; metap=a.out_dir/'brca102_hg38_promoters.csv'
    print('[UCSC] fetching promoter sequences one transcript at a time; this is the slowest stage.', flush=True)
    meta=build_promoters(tss,genes,fasta,metap)
    genes_with_tss=set(meta.gene_name) if len(meta) else set()
    print(f'[UCSC OK] promoter sequences={len(meta)}, genes_with_tss={len(genes_with_tss)}', flush=True)

    fimo_out=a.out_dir/'fimo_hits.tsv'
    print(f'[FIMO] scanning {len(selected)} TF motifs; output={fimo_out}', flush=True)
    run_fimo(fimo,meme,fasta,selected,fimo_out)
    print('[FIMO OK] parsing hits ...', flush=True)
    hits=parse_fimo(fimo_out)
    motif=pd.DataFrame(0.0,index=genes,columns=selected)
    for r in hits[['target_gene','source_tf']].drop_duplicates().itertuples(index=False):
        if r.target_gene in motif.index and r.source_tf in motif.columns: motif.loc[r.target_gene,r.source_tf]=1.0
    ppis=ppi.loc[selected,selected].copy()
    motifp=a.out_dir/'giraffe_brca102_motif_prior.csv'; ppip=a.out_dir/'giraffe_brca102_ppi_prior.csv'
    motif.to_csv(motifp); ppis.to_csv(ppip)

    rows=[]
    for tf in selected:
        for gene in genes:
            if tf==gene: continue
            lo,hi=sorted((tf,gene))
            rows.append({'source_tf':tf,'target_gene':gene,'gene_low':lo,'gene_high':hi,
                         'skeleton_key':f'{lo}--{hi}','direct_motif_prior_support':bool(motif.loc[gene,tf]!=0)})
    uni=pd.DataFrame(rows); unip=a.out_dir/'giraffe_brca102_candidate_universe.csv'; uni.to_csv(unip,index=False)
    nsk=int(uni.skeleton_key.nunique()); cap=nsk>=TOPK
    diagok=bool(np.allclose(np.diag(ppis.to_numpy(float)),1.0,atol=1e-8,rtol=0))

    rds=None
    if a.cisbp_rds.exists():
        md5=hfile(a.cisbp_rds,'md5'); rds={'path':str(a.cisbp_rds.resolve()),'md5':md5,'expected_md5':EXPECTED_RDS_MD5,'md5_matches':md5==EXPECTED_RDS_MD5}

    report={
      'protocol_id':PROTOCOL_ID,'adaptation_id':ADAPTATION_ID,'created_at_utc':datetime.now(timezone.utc).isoformat(),
      'reference_blind':True,'reference_evidence_map_read':False,'method':'giraffe',
      'method_family':'biologically_informed_matrix_factorization',
      'information_condition':'target_expression_plus_cisbp_motif_plus_string_physical_ppi',
      'independent_evidence_eligibility':'CONDITIONAL_EXTERNAL_PRIOR',
      'graph_context_family_vote_eligibility':'NOT_ELIGIBLE_AS_INDEPENDENT_CF',
      'adaptation_status':'PUBLIC_CISBP_HG38_PRIOR_RECONSTRUCTION_NOT_AUTHORS_EXACT_BREAST_PRIOR',
      'prior_construction':{'motif_database':'FigR curated human CIS-BP motifs','meme_url':MEME_URL,'meme_sha256':hfile(meme),
                            'tss_url':TSS_URL,'tss_sha256':hfile(tssp),'genome':'hg38','promoter_rule':'[-750,+250] strand-aware TSS',
                            'multiple_transcripts_rule':'support if any RefSeq transcript promoter has a significant hit',
                            'scanner':'FIMO','fimo_p_threshold':PTHRESH,
                            'source_tf_rule':'CIS-BP motif IDs ∩ GIRAFFE breast PPI TFs ∩ frozen BRCA-102 genes',
                            'target_rule':'all frozen BRCA-102 genes'},
      'asset_qc':{'cisbp_rds':rds,'motif_ids_total':len(mids),'selected_source_tf_count':len(selected),'selected_source_tfs':selected,
                  'genes_with_tss':len(genes_with_tss),'genes_without_tss':sorted(gset-genes_with_tss),'promoter_sequence_count':len(meta),
                  'fimo_hit_rows':int(len(hits)),'direct_motif_edges':int(np.count_nonzero(motif.to_numpy())),
                  'motif_density':float(np.mean(motif.to_numpy()!=0)),'ppi_shape':list(ppis.shape),'ppi_diagonal_all_one':diagok},
      'candidate_universe':{'directed_pairs':int(len(uni)),'unique_skeletons':nsk,'native_k_required':TOPK,'capacity_pass':cap,
                            'candidate_semantics':'all learned TF->target entries in GIRAFFE R; motif prior is initialization/evidence, not a candidate filter'},
      'firewall':{'biogrid_read':False,'reactome_read':False,'reference_used_for_prior_build':False,'reference_used_for_candidate_generation':False,
                  'external_biological_prior_dependence':True},
      'gate':{'asset_gate_pass':True,'candidate_capacity_pass':cap,'technical_smoke_ready':bool(cap and diagok),
              'decision':'READY_FOR_STEP102_TECHNICAL_SMOKE' if cap and diagok else 'NOT_READY_FOR_FORMAL_INTEGRATION',
              'warnings':['ADAPTED_PRIOR_NOT_AUTHORS_EXACT_BREAST_PRIOR'] + ([] if diagok else ['PPI_DIAGONAL_NOT_ALL_ONE'])},
      'outputs':{'motif_prior':str(motifp),'ppi_prior':str(ppip),'candidate_universe':str(unip),'promoter_fasta':str(fasta),'promoter_metadata':str(metap),'fimo_hits':str(fimo_out)}
    }
    rp=a.out_dir/'giraffe_prior_firewall_report_v1_2.json'; rp.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('[DONE] Step101 v1.2', flush=True); print('selected TFs:',len(selected), flush=True); print('direct motif edges:',int(np.count_nonzero(motif.to_numpy())), flush=True)
    print('unique skeletons:',nsk, flush=True); print('decision:',report['gate']['decision'], flush=True); print('report:',rp, flush=True)

if __name__=='__main__': main()
