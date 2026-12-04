"""Supplementary sampled deterministic end-to-end replay + image reinference.

Selections are fixed by (pool, seed, policy), not chosen for favorable result.
Does not mutate original full state/checkpoints or frozen experiment source.
"""
from __future__ import annotations
import hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import torch
import common,legacy_study
import run_normmatch as r
from norm_match_engine import NormEngine
from switch_engine import tree_digest

TARGETS=((0,0,'Mraw'),(3,1,'Mmatch'),(5,2,'B50raw'),(11,3,'B50match'))
INFER=((0,0,'B50match',0),(11,3,'Mraw',47))

def main():
    r.setup();r.validate_freeze();r.verify_seal()
    out=[]
    for pool,seed,policy in TARGETS:
        cp=torch.load(ROOT/f'runs/train/pool{pool}/seed{seed}_{policy}_step200.pt',weights_only=True,map_location='cpu')
        eng=NormEngine(r.init_key(pool,seed))
        for t,(x,y) in enumerate(r.fit_batches(pool),1):eng.step(x,y,policy,t)
        target=tree_digest(cp['engine'])
        actual=tree_digest(eng.state_dict())
        if target!=actual:raise AssertionError(f'deterministic replay mismatch {pool} {seed} {policy}')
        out.append(dict(pool=pool,seed=seed,policy=policy,bitwise_equal=True,checkpoint_tree_hash=target))
        print('REPLAY_BITWISE_PASS',pool,seed,policy,flush=True)
    x,y=legacy_study.image_data('test')
    infer=[]
    for pool,seed,policy,j in INFER:
        ckpt=ROOT/f'runs/train/pool{pool}/seed{seed}_{policy}_step200.pt'
        cp=torch.load(ckpt,weights_only=True,map_location='cpu')
        eng=NormEngine.from_state_dict(cp['engine']);eng.model.eval()
        image=torch.from_numpy(common.geometric_environment(x,r.test_keys(pool)[j]))
        with torch.no_grad():
            logits=eng.model(image)[0]
            ce=torch.nn.functional.cross_entropy(logits,y,reduction='none')
            got=int((logits.argmax(1)==y).sum())
            got_ce=float(ce.double().sum())
        stored=next(z for z in r.read_csv(ROOT/f'runs/eval/pool{pool}/heldout_counts.csv')
                    if int(z['seed'])==seed and z['policy']==policy and int(z['env_index'])==j)
        if got != int(stored['correct']) or abs(got_ce-float(stored['ce_sum']))>1e-7:
            raise AssertionError(f'raw-image inference mismatch {pool} {seed} {policy} {j}')
        infer.append(dict(pool=pool,seed=seed,policy=policy,env_index=j,correct=got,ce_sum=got_ce,match=True))
        print('RAW_IMAGE_REINFERENCE_PASS',pool,seed,policy,j,flush=True)
    (ROOT/'audit').mkdir(exist_ok=True)
    (ROOT/'audit/REPLAY_REINFER.json').write_text(json.dumps(dict(bitwise_trajectories=out,raw_image_reinfer=infer),indent=2)+'\n')
    print('REPLAY_AND_REINFER_SAMPLE_PASS',len(out),len(infer))
if __name__=='__main__':main()
