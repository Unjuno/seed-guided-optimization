"""Pre-frozen four-arm CPU experiment: AdamW/Muon blend norm control.

Training and heldout evaluation are separate executable modes. Test environments
cannot be constructed before SHA256 global checkpoint seal. The first valid
complete frozen run is authoritative, including non-significant outcomes.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
import scipy
import sklearn
import torch
from scipy.stats import t
import common
import legacy_study as legacy
from norm_match_engine import NormEngine,POLICIES,TARGET_NORM
from switch_engine import ADAM,MUON,tree_digest

NPOOLS=12
NSEEDS=4
STEPS=200
SOURCES=("PROTOCOL.md","run_normmatch.py","code/common.py","code/legacy_study.py",
         "code/switch_engine.py","code/norm_match_engine.py","tests/test_norm_match.py")
CONFIG=dict(name='normmatched-blend-20261205-v1',pools=NPOOLS,seeds=NSEEDS,
            policies=POLICIES,steps=STEPS,batch=100,epochs=25,fit=800,test=809,
            selected_environments=4,fit_environments=64,eval_environments=48,
            norm_target=TARGET_NORM,norm_match_after=80,
            init_base=18900000000,init_stride=7919,
            schedule_base=25500000000,schedule_stride=1201,
            environment_base=4200000,environment_stride=20000,test_offset=5000,
            adam=ADAM,muon=MUON,holm_family=4,
            primary_shift_point_gain=.01,clean_margin=.05,alpha=.05,
            reused_historical_test_images=True)
CONFIG_HASH=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()

def now():return datetime.now(timezone.utc).isoformat()
def require(condition,msg):
    if not condition:raise ValueError(msg)
def sha_file(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def sha_array(a):return sha_bytes(np.ascontiguousarray(a).tobytes())
def source_hashes():return {p:sha_file(ROOT/p) for p in SOURCES}
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
def write_csv(path,rows):
    require(bool(rows),'empty CSV')
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read_csv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def setup():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def backend():
    raw=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    cpu=next((s.split(':',1)[1].strip() for s in raw.splitlines() if s.startswith('model name')),platform.processor())
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                scipy=scipy.__version__,sklearn=sklearn.__version__,cpu=cpu,
                clock='uncontrolled',threads=torch.get_num_threads(),mkldnn=torch.backends.mkldnn.enabled,
                thread_env={k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None)
def data_hashes():return legacy.data_hashes()
def init_key(pool,seed):
    require(pool in range(NPOOLS) and seed in range(NSEEDS),'unregistered init cohort')
    return CONFIG['init_base']+CONFIG['init_stride']*(NSEEDS*pool+seed)
def fit_keys(pool):
    base=CONFIG['environment_base']+CONFIG['environment_stride']*pool
    return list(range(base,base+64))
def test_keys(pool):
    base=CONFIG['environment_base']+CONFIG['environment_stride']*pool+5000
    return list(range(base,base+48))
def schedule(pool):
    require(pool in range(NPOOLS),'unknown pool')
    s=CONFIG['schedule_base']+CONFIG['schedule_stride']*pool
    gen=torch.Generator().manual_seed(s);rng=np.random.default_rng(s+1)
    rows=[]
    for _ in range(25):
        for batch in torch.randperm(800,generator=gen).split(100):
            rows.append((batch.numpy().astype(np.int64),rng.choice(64,4,replace=False).astype(np.int64)))
    require(len(rows)==STEPS,'bad schedule length')
    return rows
def schedule_hash(rows):
    h=hashlib.sha256()
    for b,e in rows:
        h.update(np.asarray(b,dtype='<i8').tobytes())
        h.update(np.asarray(e,dtype='<i8').tobytes())
    return h.hexdigest()
def validate_freeze():
    p=ROOT/'runs/freeze.json'
    require(p.is_file(),'freeze required before train/test')
    z=json.loads(p.read_text())
    require(z['config_hash']==CONFIG_HASH and z['config']==json.loads(json.dumps(CONFIG,sort_keys=True)),'config changed')
    require(z['source_hashes']==source_hashes(),'source mutation after freeze')
    require(z['data_hashes']==data_hashes(),'dataset/split mutation')
    x=backend()
    for key in ('python','torch','numpy','scipy','sklearn','threads','mkldnn'):
        require(z['backend'][key]==x[key],'backend drift '+key)
    return z
def freeze():
    setup();require(not (ROOT/'runs/freeze.json').exists(),'freeze exists')
    require(not list((ROOT/'runs').rglob('*.pt')),'cannot freeze after training')
    require(not list((ROOT/'runs').rglob('*heldout*')),'heldout already exists')
    write_json(ROOT/'runs/freeze.json',dict(created=now(),config=CONFIG,config_hash=CONFIG_HASH,
                source_hashes=source_hashes(),data_hashes=data_hashes(),backend=backend(),
                trained_states=0,heldout_constructed=False))
    print('FROZEN',CONFIG_HASH,flush=True)
def fit_batches(pool):
    x,y=legacy.image_data('fit')
    require(len(x)==800 and len(y)==800,'unexpected canonical Digits split')
    env=torch.stack([torch.from_numpy(common.geometric_environment(x,k)) for k in fit_keys(pool)])
    batches=[]
    for b,e in schedule(pool):
        idx=torch.from_numpy(b);k=torch.from_numpy(e)
        batches.append((env[k][:,idx].reshape(-1,8,8),y[idx].repeat(4)))
    return batches

def train(pool):
    setup();validate_freeze();require(pool in range(NPOOLS),'unregistered pool')
    require(not (ROOT/'runs/GLOBAL_SEAL.json').exists(),'cannot train after global seal')
    d=ROOT/f'runs/train/pool{pool}'
    d.mkdir(parents=True,exist_ok=False)
    batches=fit_batches(pool);sch=schedule_hash(schedule(pool))
    states=[];traces=[]
    for seed in range(NSEEDS):
        first_digest=None
        for policy in POLICIES:
            engine=NormEngine(init_key(pool,seed))
            initial=tree_digest(engine.model.state_dict())
            if first_digest is None:first_digest=initial
            require(initial==first_digest,'bad paired initialization')
            for t,(xb,yb) in enumerate(batches,1):
                z=engine.step(xb,yb,policy,t)
                if t>80 and policy in ('Mmatch','B50match'):
                    require(abs(z['applied_norm']-TARGET_NORM)<2.e-6,'matched norm manipulation failure')
                traces.append(dict(pool=pool,seed=seed,policy=policy,step=t,**z))
            require(engine.steps==STEPS,'incomplete engine state')
            state=engine.state_dict()
            filename=f'seed{seed}_{policy}_step200.pt'
            ckpt=d/filename
            torch.save(dict(engine=state,pool=pool,seed=seed,policy=policy,steps=STEPS,
                            initial_digest=initial,config_hash=CONFIG_HASH,
                            schedule_hash=sch,heldout_constructed=False),ckpt)
            states.append(dict(pool=pool,seed=seed,policy=policy,filename=filename,
                              init_digest=initial,engine_digest=tree_digest(state),
                              file_sha=sha_file(ckpt),schedule_hash=sch))
        print('TRAIN_GROUP',pool,seed,flush=True)
    write_csv(d/'states.csv',states)
    write_csv(d/'trace.csv',traces)
    write_json(d/'manifest.json',dict(pool=pool,created=now(),config_hash=CONFIG_HASH,
                        source_hashes=source_hashes(),data_hashes=data_hashes(),
                        states=16,steps=3200,heldout_constructed=False,
                        filenames={p.name:sha_file(p) for p in sorted(d.iterdir()) if p.is_file()}))
    print('TRAIN_POOL_DONE',pool,flush=True)

def seal():
    setup();validate_freeze()
    require(not (ROOT/'runs/GLOBAL_SEAL.json').exists(),'existing seal')
    require(not (ROOT/'runs/eval').exists(),'heldout eval existed before seal')
    records=[]
    for pool in range(NPOOLS):
        d=ROOT/f'runs/train/pool{pool}'
        manifest=json.loads((d/'manifest.json').read_text())
        require(manifest['heldout_constructed'] is False and manifest['config_hash']==CONFIG_HASH,'pool manifest drift')
        require(manifest['source_hashes']==source_hashes() and manifest['data_hashes']==data_hashes(),'pool source drift')
        for name,digest in manifest['filenames'].items():
            require(sha_file(d/name)==digest,'pool file digest drift')
        rows=read_csv(d/'states.csv')
        require(len(rows)==16 and {(int(x['seed']),x['policy']) for x in rows}==
                {(i,p) for i in range(NSEEDS) for p in POLICIES},'bad model grid')
        trace=read_csv(d/'trace.csv')
        require(len(trace)==3200,'missing update traces')
        require(len({(int(x['seed']),x['policy'],int(x['step'])) for x in trace})==3200,'duplicated update trace')
        for x in trace:
            step=int(x['step']);pol=x['policy']
            require(step in range(1,201) and pol in POLICIES,'invalid trace axis')
            expected_alpha=0 if step<=80 or pol in ('Mraw','Mmatch') else .5
            expected_matched=int(step>80 and pol in ('Mmatch','B50match'))
            require(abs(float(x['alpha'])-expected_alpha)<1e-12 and
                    int(x['norm_matched'])==expected_matched,'wrong proposal coefficients')
            if expected_matched:
                require(abs(float(x['applied_norm'])-TARGET_NORM)<2e-6,'norm drift')
        for row in rows:
            path=d/row['filename']
            cp=torch.load(path,weights_only=True,map_location='cpu')
            require(sha_file(path)==row['file_sha'],'state file mutated')
            require(tree_digest(cp['engine'])==row['engine_digest'],'state tensor drift')
            require(cp['config_hash']==CONFIG_HASH and cp['heldout_constructed'] is False and cp['steps']==STEPS,'bad cp')
            records.append(dict(pool=pool,seed=int(row['seed']),policy=row['policy'],
                            file_sha=row['file_sha'],engine_digest=row['engine_digest']))
    require(len(records)==192,'global state incomplete')
    global_sha=sha_bytes(json.dumps(records,sort_keys=True).encode())
    write_json(ROOT/'runs/GLOBAL_SEAL.json',dict(created=now(),state_count=192,
                config_hash=CONFIG_HASH,source_hashes=source_hashes(),data_hashes=data_hashes(),
                heldout_constructed=False,seal_digest=global_sha,records=records))
    print('GLOBAL_SEAL_PASS',global_sha,flush=True)

def verify_seal():
    setup();validate_freeze()
    p=ROOT/'runs/GLOBAL_SEAL.json'
    require(p.is_file(),'cannot construct heldout prior to global seal')
    sealrec=json.loads(p.read_text())
    require(sealrec['state_count']==192 and sealrec['config_hash']==CONFIG_HASH and
            sealrec['heldout_constructed'] is False,'invalid global seal')
    for row in sealrec['records']:
        path=ROOT/f"runs/train/pool{row['pool']}/seed{row['seed']}_{row['policy']}_step200.pt"
        require(sha_file(path)==row['file_sha'],'state mutated since seal')
    return sealrec

def evaluate(pool):
    setup();verify_seal()
    require(pool in range(NPOOLS),'unregistered eval pool')
    d=ROOT/f'runs/eval/pool{pool}'
    d.mkdir(parents=True,exist_ok=False)
    x,y=legacy.image_data('test')
    require(len(y)==809,'unexpected test size')
    # This line is the first construction of heldout environments, after all states sealed.
    env=torch.stack([torch.from_numpy(common.geometric_environment(x,k)) for k in test_keys(pool)])
    transformed=[];clean=[]
    for seed in range(NSEEDS):
        for policy in POLICIES:
            cp=torch.load(ROOT/f'runs/train/pool{pool}/seed{seed}_{policy}_step200.pt',weights_only=True,map_location='cpu')
            eng=NormEngine.from_state_dict(cp['engine'])
            eng.model.eval()
            with torch.no_grad():
                logits=eng.model(torch.from_numpy(x))[0]
                l=torch.nn.functional.cross_entropy(logits,y,reduction='none')
                clean.append(dict(pool=pool,seed=seed,policy=policy,n=809,
                                  correct=int((logits.argmax(1)==y).sum()),ce_sum=float(l.double().sum())))
                for j,xx in enumerate(env):
                    logits=eng.model(xx)[0]
                    l=torch.nn.functional.cross_entropy(logits,y,reduction='none')
                    transformed.append(dict(pool=pool,seed=seed,policy=policy,env_index=j,
                                  env_key=test_keys(pool)[j],n=809,
                                  correct=int((logits.argmax(1)==y).sum()),ce_sum=float(l.double().sum())))
    require(len(clean)==16 and len(transformed)==768,'incomplete heldout evaluation')
    write_csv(d/'heldout_counts.csv',transformed)
    write_csv(d/'clean_counts.csv',clean)
    write_json(d/'manifest.json',dict(pool=pool,created=now(),seal_digest=verify_seal()['seal_digest'],
                        test_keys=test_keys(pool),heldout_constructed=True,
                        files={p.name:sha_file(p) for p in sorted(d.iterdir()) if p.is_file()}))
    print('EVAL_POOL_DONE',pool,flush=True)

def holm(p):
    order=sorted(p,key=lambda name:(p[name],name))
    out={};z=0
    for i,name in enumerate(order):
        z=max(z,(len(order)-i)*p[name]);out[name]=min(1.0,z)
    return out

def analyze():
    setup();glob=verify_seal();data=[];clean=[]
    for pool in range(NPOOLS):
        d=ROOT/f'runs/eval/pool{pool}';manifest=json.loads((d/'manifest.json').read_text())
        require(manifest['seal_digest']==glob['seal_digest'],'eval seal mismatch')
        for name,digest in manifest['files'].items():require(sha_file(d/name)==digest,'eval digest drift')
        tr=read_csv(d/'heldout_counts.csv');cl=read_csv(d/'clean_counts.csv')
        require(len(tr)==768 and len(cl)==16,'wrong evaluation rows')
        for x in tr+cl:
            require(int(x['n'])==809 and 0<=int(x['correct'])<=809 and
                    math.isfinite(float(x['ce_sum'])) and float(x['ce_sum'])>=0,'bad integer/count/CE')
        data.extend(tr);clean.extend(cl)
    require(len(data)==9216 and len(clean)==192,'incomplete eval grid')
    pooled=[]
    for pool in range(NPOOLS):
        for policy in POLICIES:
            tx=[r for r in data if int(r['pool'])==pool and r['policy']==policy]
            cx=[r for r in clean if int(r['pool'])==pool and r['policy']==policy]
            require(len(tx)==192 and len(cx)==4,'bad test grid')
            pooled.append(dict(pool=pool,policy=policy,
                   shifted_ce=math.fsum(float(r['ce_sum']) for r in tx)/(len(tx)*809),
                   clean_ce=math.fsum(float(r['ce_sum']) for r in cx)/(len(cx)*809),
                   shift_accuracy=sum(int(r['correct']) for r in tx)/(len(tx)*809),
                   clean_accuracy=sum(int(r['correct']) for r in cx)/(len(cx)*809)))
    # Four preregistered one-sided tests form ONE Holm4 family.
    cmp=dict(matched_shift=('Mmatch','B50match','shifted_ce','greater',0.0),
             matched_clean=('Mmatch','B50match','clean_ce','less',.05),
             raw_shift=('Mraw','B50raw','shifted_ce','greater',0.0),
             raw_clean=('Mraw','B50raw','clean_ce','less',.05))
    pair=[];primary=[];pvals={}
    for name,(base,target,col,alt,null) in cmp.items():
        dif=[]
        for pool in range(NPOOLS):
            lookup={r['policy']:r for r in pooled if r['pool']==pool}
            diff=(lookup[base][col]-lookup[target][col]) if alt=='greater' else (lookup[target][col]-lookup[base][col])
            pair.append(dict(pool=pool,contrast=name,value=diff));dif.append(diff)
        x=np.array(dif,dtype=np.float64)
        mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x)))
        require(se>0 and np.isfinite(se),'degenerate standard error')
        p=float(t.sf((mean-null)/se,11) if alt=='greater' else t.cdf((mean-null)/se,11))
        pvals[name]=p;hw=float(t.ppf(.975,11)*se)
        primary.append(dict(contrast=name,n_pools=NPOOLS,alternative=alt,null=null,
             mean=mean,se=se,ci95_low=mean-hw,ci95_high=mean+hw,p_raw=p))
    adj=holm(pvals)
    for r in primary:
        name=r['contrast'];r['p_holm4']=adj[name]
        ok=(r['mean']>=.01 if r['alternative']=='greater' else r['mean']<.05) and adj[name]<.05
        r['decision']='SUPPORT' if ok else 'NOT SUPPORTED'
    means=[]
    for pol in POLICIES:
        q=[r for r in pooled if r['policy']==pol]
        means.append(dict(policy=pol,**{c:float(np.mean([r[c] for r in q]))
                    for c in ('shifted_ce','clean_ce','shift_accuracy','clean_accuracy')}))
    write_csv(ROOT/'results/pool_policy.csv',pooled)
    write_csv(ROOT/'results/pool_differences.csv',pair)
    write_csv(ROOT/'results/primary.csv',primary)
    write_csv(ROOT/'results/policy_means.csv',means)
    write_json(ROOT/'results/summary.json',dict(created=now(),config_hash=CONFIG_HASH,
                global_seal_digest=glob['seal_digest'],models=192,heldout_rows=9216,clean_rows=192,
                primary=primary,policy_means=means,frozen_decisions_not_retuned=True))
    print('ANALYSIS_COMPLETE',json.dumps(primary,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('freeze','train','seal','evaluate','analyze'))
    ap.add_argument('--pool',type=int)
    args=ap.parse_args()
    if args.mode in ('train','evaluate') and args.pool is None:ap.error('--pool required')
    if args.mode=='freeze':freeze()
    elif args.mode=='train':train(args.pool)
    elif args.mode=='seal':seal()
    elif args.mode=='evaluate':evaluate(args.pool)
    elif args.mode=='analyze':analyze()
