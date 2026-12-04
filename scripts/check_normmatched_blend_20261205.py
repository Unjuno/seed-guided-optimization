"""Recalculate frozen 2026-12-05 four-component norm-matched Muon blend claims.

Only public 12-pool paired CE-difference CSVs and means are checked.
This does NOT authenticate state SHA256s, actual proposal magnitudes,
heldout generation time, image inference or experimental preregistration.
"""
import csv
import itertools
import math
import statistics
from pathlib import Path
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
NAMES=('matched_shift','matched_clean','raw_shift','raw_clean')
GROUPS={'matched_shift':('Mmatch','B50match','shifted_ce','greater',0.0),
        'matched_clean':('Mmatch','B50match','clean_ce','less',.05),
        'raw_shift':('Mraw','B50raw','shifted_ce','greater',0.0),
        'raw_clean':('Mraw','B50raw','clean_ce','less',.05)}

def load(name):
    with (ROOT/'results'/name).open(newline='') as f:
        return list(csv.DictReader(f))

def near(actual,expected,label):
    if not math.isfinite(actual) or abs(actual-expected)>1e-10:
        raise ValueError(f'{label}: {actual} vs {expected}')

def holm(ps):
    order=sorted(ps,key=lambda x:(ps[x],NAMES.index(x)))
    result={};running=0.0
    for j,k in enumerate(order):
        running=max(running,(len(order)-j)*ps[k])
        result[k]=min(1.,running)
    return result

def signflip(v,alt,null):
    centered=[z-null for z in v]
    observed=statistics.fmean(centered)
    num=0
    for signs in itertools.product((-1,1),repeat=len(centered)):
        estimate=sum(a*s for a,s in zip(centered,signs))/len(centered)
        num+=int(estimate<=observed+1e-13 if alt=='less'
                 else estimate>=observed-1e-13)
    return num/(2**len(centered)),num

def main():
    rows=load('normmatched_blend_20261205_pool_differences.csv')
    pub=load('normmatched_blend_20261205_primary.csv')
    m=load('normmatched_blend_20261205_policy_means.csv')
    sf=load('normmatched_blend_20261205_signflip_posthoc.csv')
    if len(rows)!=48 or len(pub)!=4 or len(m)!=4 or len(sf)!=4:
        raise ValueError('wrong row count')
    if {(r['contrast'],int(r['pool'])) for r in rows}!={(name,p) for name in NAMES for p in range(12)}:
        raise ValueError('incomplete or duplicated independent pool/contrast key')
    if {r['contrast'] for r in pub}!=set(NAMES) or {r['contrast'] for r in sf}!=set(NAMES):
        raise ValueError('changed preregistered comparison family')
    if {r['policy'] for r in m}!={'Mraw','Mmatch','B50raw','B50match'}:
        raise ValueError('changed policy grid')
    pvals={};sfp={};stat={};sym={}
    for name in NAMES:
        base,target,metric,alt,null=GROUPS[name]
        v=[float(next(r['value'] for r in rows
                      if r['contrast']==name and int(r['pool'])==p)) for p in range(12)]
        if not all(math.isfinite(z) for z in v):
            raise ValueError('nonfinite pooled CE')
        mu=statistics.fmean(v);se=statistics.stdev(v)/math.sqrt(12)
        if not se>0:raise ValueError('degenerate SE')
        p=float(t.sf((mu-null)/se,11) if alt=='greater' else t.cdf((mu-null)/se,11))
        hw=float(t.ppf(.975,11)*se)
        row=next(x for x in pub if x['contrast']==name)
        if int(row['n_pools'])!=12 or row['alternative']!=alt:
            raise ValueError('changed test direction or independent count')
        near(float(row['null']),null,name+' null')
        for col,value in (('mean',mu),('se',se),('ci95_low',mu-hw),
                          ('ci95_high',mu+hw),('p_raw',p)):
            near(float(row[col]),value,name+' '+col)
        pvals[name]=p
        q,num=signflip(v,alt,null)
        sfp[name]=q;sym[name]=(q,num,v)
        signrow=next(x for x in sf if x['contrast']==name)
        near(float(signrow['signflip_unadjusted']),q,'signflip p')
        if int(signrow['exceedances'])!=num:
            raise ValueError('signflip count drift')
        expected_violations=sum(x>.05 for x in v) if alt=='less' else None
        if expected_violations is not None and int(signrow['violations_of_clean_margin'])!=expected_violations:
            raise ValueError('clean margin violation count drift')
        bypol={x['policy']:x for x in m}
        actual=(float(bypol[base][metric])-float(bypol[target][metric])
                if alt=='greater' else float(bypol[target][metric])-float(bypol[base][metric]))
        near(actual,mu,name+' policy means')
        stat[name]=mu
    adj=holm(pvals);sfadj=holm(sfp)
    for row in pub:
        name=row['contrast']
        near(float(row['p_holm4']),adj[name],name+' Holm4')
        isshift=GROUPS[name][3]=='greater'
        passed=adj[name]<.05 and (stat[name]>=.01 if isshift else stat[name]<.05)
        if row['decision']!=('SUPPORT' if passed else 'NOT SUPPORTED'):
            raise ValueError('registered primary decision drift')
        srow=next(x for x in sf if x['contrast']==name)
        near(float(srow['posthoc_signflip_holm4']),sfadj[name],name+' posthoc Holm4')
    print('NORMMATCH_PUBLIC_STATS_PASS: 4 frozen tests, 48 pool contrasts, 12 pools, posthoc signflips')
    print('Matched joint support:',
          all(next(x for x in pub if x['contrast']==z)['decision']=='SUPPORT'
              for z in ('matched_shift','matched_clean')))
    print('This is STATISTICS-ONLY, not original checkpoint or raw-image audit.')

if __name__=='__main__':
    main()
