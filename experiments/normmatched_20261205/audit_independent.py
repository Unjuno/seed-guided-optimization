"""Independent, read-only raw-count and checkpoint audit.

This is intentionally not part of the frozen training source and reconstructs
all statistics from raw integer-count/CE-sum rows without importing analyze().
"""
from __future__ import annotations
import csv
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
import numpy as np
import torch
from scipy.stats import t
from switch_engine import tree_digest

ROOT=Path(__file__).resolve().parent
POLICIES=('Mraw','B50raw','Mmatch','B50match')
NPOOL=12
NSEED=4
CONTRASTS={
 'matched_shift':('Mmatch','B50match','shifted_ce','greater',0.),
 'matched_clean':('Mmatch','B50match','clean_ce','less',.05),
 'raw_shift':('Mraw','B50raw','shifted_ce','greater',0.),
 'raw_clean':('Mraw','B50raw','clean_ce','less',.05)
}

def rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def flag(ok,label):
    if not ok:raise AssertionError(label)

def holm(p):
    ordered=sorted(p,key=lambda k:(p[k],k))
    ans={};v=0.
    for j,k in enumerate(ordered):
        v=max(v,(len(p)-j)*p[k]);ans[k]=min(1.,v)
    return ans

def main():
    torch.set_num_threads(1)
    freeze=json.loads((ROOT/'runs/freeze.json').read_text())
    glob=json.loads((ROOT/'runs/GLOBAL_SEAL.json').read_text())
    flag(glob['state_count']==192,'global count')
    flag(not glob['heldout_constructed'],'preheldout flag')
    flag(glob['config_hash']==freeze['config_hash'],'config seal binding')
    for p,digest in freeze['source_hashes'].items():
        flag(sha(ROOT/p)==digest,'frozen source changed '+p)
    checkpoint_count=0;trace_count=0;eval_count=0;clean_count=0
    raw=[];clean=[];norm=[];file_count=0;prefix_comparisons=0
    for pool in range(NPOOL):
        td=ROOT/f'runs/train/pool{pool}'
        ed=ROOT/f'runs/eval/pool{pool}'
        m=json.loads((td/'manifest.json').read_text())
        flag(m['heldout_constructed'] is False,'train manifest barrier')
        for name,digest in m['filenames'].items():
            flag(sha(td/name)==digest,'train SHA '+name)
            file_count+=1
        states=rows(td/'states.csv')
        traces=rows(td/'trace.csv')
        flag(len(states)==16 and len(traces)==3200,'train grid size')
        flag({(int(r['seed']),r['policy']) for r in states}=={(s,p) for s in range(NSEED) for p in POLICIES},'model grid')
        flag(len({(int(r['seed']),r['policy'],int(r['step'])) for r in traces})==3200,'trace grid')
        for seed in range(NSEED):
            init_digests={r['init_digest'] for r in states if int(r['seed'])==seed}
            flag(len(init_digests)==1,'init not paired')
            # Check exact equality of first-80 training-side trajectory diagnostics.
            for step in range(1,81):
                q=[next(r for r in traces if int(r['seed'])==seed and r['policy']==pol and int(r['step'])==step) for pol in POLICIES]
                for key in ('train_ce','hidden_grad_norm','update_norm_a','update_norm_m','update_cosine','applied_norm'):
                    flag(all(r[key]==q[0][key] for r in q),'common prefix not exact')
                    prefix_comparisons+=3
        for r in states:
            path=td/r['filename']
            flag(sha(path)==r['file_sha'],'state file digest')
            cp=torch.load(path,weights_only=True,map_location='cpu')
            flag(tree_digest(cp['engine'])==r['engine_digest'],'state tensor tree digest')
            flag(cp['heldout_constructed'] is False and cp['steps']==200,'stored heldout flag')
            flag(cp['engine']['steps']==200,'model engine step count')
            for tensor in cp['engine']['model'].values():
                flag(torch.isfinite(tensor).all().item(),'nonfinite model tensor')
            checkpoint_count+=1
        for r in traces:
            tstep=int(r['step']);pol=r['policy']
            flag(tstep in range(1,201) and pol in POLICIES,'bad trace item')
            expected_alpha=.5 if tstep>80 and pol in ('B50raw','B50match') else 0.
            expected_matched=int(tstep>80 and pol in ('Mmatch','B50match'))
            flag(float(r['alpha'])==expected_alpha and int(r['norm_matched'])==expected_matched,'wrong proposal policy')
            if expected_matched:
                flag(abs(float(r['applied_norm'])-.0825)<2e-6,'normalized update actual norm')
            for key in ('update_norm_a','update_norm_m','applied_norm','hidden_grad_norm','train_ce'):
                flag(math.isfinite(float(r[key])),'nonfinite trace')
            if tstep>80:norm.append(dict(pool=pool,seed=int(r['seed']),policy=pol,applied=float(r['applied_norm']),
                                    muon=float(r['update_norm_m']),adam=float(r['update_norm_a']),cos=float(r['update_cosine'])))
            trace_count+=1
        manifest=json.loads((ed/'manifest.json').read_text())
        flag(manifest['heldout_constructed'] and manifest['seal_digest']==glob['seal_digest'],'eval global binding')
        for name,digest in manifest['files'].items():
            flag(sha(ed/name)==digest,'eval data SHA mismatch')
            file_count+=1
        tr=rows(ed/'heldout_counts.csv')
        cl=rows(ed/'clean_counts.csv')
        flag(len(tr)==768 and len(cl)==16,'evaluated grid wrong')
        flag(len({(int(r['seed']),r['policy'],int(r['env_index'])) for r in tr})==768,'duplicated evaluation')
        flag(len({(int(r['seed']),r['policy']) for r in cl})==16,'duplicated clean')
        for r in tr+cl:
            flag(int(r['n'])==809 and 0<=int(r['correct'])<=809,'bad integer correct count')
            flag(float(r['ce_sum'])>=0 and math.isfinite(float(r['ce_sum'])),'invalid CE')
        raw.extend(tr);clean.extend(cl)
        eval_count+=len(tr);clean_count+=len(cl)
    flag((checkpoint_count,trace_count,eval_count,clean_count)==(192,38400,9216,192),'total grid drift')
    by_val=defaultdict(list)
    for r in raw:
        by_val[(int(r['pool']),r['policy'],'shifted_ce')].append(float(r['ce_sum'])/809)
        by_val[(int(r['pool']),r['policy'],'shift_accuracy')].append(int(r['correct'])/809)
    for r in clean:
        by_val[(int(r['pool']),r['policy'],'clean_ce')].append(float(r['ce_sum'])/809)
        by_val[(int(r['pool']),r['policy'],'clean_accuracy')].append(int(r['correct'])/809)
    means={key:statistics.fmean(vals) for key,vals in by_val.items()}
    flag(all(len(v)==(192 if k[2] in ('shifted_ce','shift_accuracy') else 4) for k,v in by_val.items()),'pool sample size')
    pvals={}; tests=[];pairs=[]
    for contrast,(base,target,col,alt,null) in CONTRASTS.items():
        xs=[]
        for pool in range(NPOOL):
            x=(means[(pool,base,col)]-means[(pool,target,col)]) if alt=='greater' else (means[(pool,target,col)]-means[(pool,base,col)])
            xs.append(x); pairs.append(dict(pool=pool,contrast=contrast,value=x))
        avg=statistics.fmean(xs)
        se=statistics.stdev(xs)/math.sqrt(NPOOL)
        flag(se>0 and math.isfinite(se),'zero SE')
        z=(avg-null)/se
        p=float(t.sf(z,11) if alt=='greater' else t.cdf(z,11))
        pvals[contrast]=p
        half=float(t.ppf(.975,11)*se)
        tests.append(dict(contrast=contrast,n_pools=12,alternative=alt,null=null,
                          mean=avg,se=se,ci95_low=avg-half,ci95_high=avg+half,
                          p_raw=p,positive_pools=sum(x>0 for x in xs)))
    adj=holm(pvals)
    for r in tests:
        c=r['contrast'];r['p_holm4']=adj[c]
        r['decision']='SUPPORT' if adj[c]<.05 and (r['mean']>=.01 if r['alternative']=='greater' else r['mean']<.05) else 'NOT SUPPORTED'
    # Cross-check original frozen aggregator, if present. Original method is not used to compute results here.
    published=rows(ROOT/'results/primary.csv')
    flag(len(published)==4,'missing official results')
    for trow in tests:
        r=next(x for x in published if x['contrast']==trow['contrast'])
        for key in ('mean','se','ci95_low','ci95_high','p_raw','p_holm4'):
            flag(abs(float(r[key])-trow[key])<1e-12,'discrepant primary computation '+key)
        flag(r['decision']==trow['decision'],'discrepant registered decision')
    policy_means=[]
    for pol in POLICIES:
        q=dict(policy=pol)
        for field in ('shifted_ce','shift_accuracy','clean_ce','clean_accuracy'):
            q[field]=statistics.fmean(means[(pool,pol,field)] for pool in range(NPOOL))
        policy_means.append(q)
    norm_means=[]
    for pol in POLICIES:
        vv=[r for r in norm if r['policy']==pol]
        norm_means.append(dict(policy=pol,n=len(vv),applied_norm=statistics.fmean(r['applied'] for r in vv),
                               muon_norm=statistics.fmean(r['muon'] for r in vv),
                               adam_norm=statistics.fmean(r['adam'] for r in vv),
                               cosine=statistics.fmean(r['cos'] for r in vv)))
    pool_margin={pol:sum(means[(p,pol,'clean_ce')]-means[(p,base,'clean_ce')]> .05 for p in range(NPOOL)) for pol,base in [('B50match','Mmatch'),('B50raw','Mraw')]}
    receipt=dict(audited_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
                 freeze_file_sha256=sha(ROOT/'runs/freeze.json'),
                 global_seal_file_sha256=sha(ROOT/'runs/GLOBAL_SEAL.json'),
                 global_seal_digest=glob['seal_digest'],model_state_count=checkpoint_count,
                 update_trace_count=trace_count,heldout_count_rows=eval_count,clean_count_rows=clean_count,
                 manifest_files_hashed=file_count,first80_exact_field_comparisons=prefix_comparisons,
                 independent_primary=tests,policy_means=policy_means,norm_means=norm_means,
                 clean_margin_violating_pools=pool_margin)
    (ROOT/'audit').mkdir(exist_ok=True)
    (ROOT/'audit/INDEPENDENT_AUDIT.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('RAW_INDEPENDENT_AUDIT_PASS',json.dumps(dict(checkpoints=checkpoint_count,updates=trace_count,
          transformed=eval_count,clean=clean_count,tests=tests,norm=norm_means,guardrail_violations=pool_margin),indent=2))

if __name__=='__main__':main()
