"""Read-only verification of exact pre-outcome source and pre-heldout seal bytes.

No PyTorch required. Hashes were posted to GitHub Issue #137 *before* model
training; this check does NOT verify referenced .pt files absent from GitHub.
"""
from pathlib import Path
from hashlib import sha256
import json

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments'/'normmatched_20261205'
SOURCE={
 'PROTOCOL.md':'31cf87fc54504e8cc1dd4766808c69e34ccbcab0e3f64c7c8475edf5c4a283ca',
 'run_normmatch.py':'1dec5f09d791afa464ad646406dfacfcf4bf3362384893a3d41f4d77c36ec270',
 'code/norm_match_engine.py':'795927083017d680fba3a35f4091449c11d46956c62e4f82a55808485e984b13',
 'tests/test_norm_match.py':'2a22079737e4fe87dceb3fdd61a240a1458425e63d71527279a3656e8e6e00d3',
 'code/common.py':'ebd2e760dc30f23e1161c0718b192ccfbbf2f70f530f1233e5459f698151bb4a',
 'code/legacy_study.py':'0f17333062f9ed179ac8e3c3f64895feb27a1e2b73f0bf1e47ebfa5fd7c16af0',
 'code/switch_engine.py':'3bbc63af7e00510de64e5e3b45458b6f3dbb5f62514dc8e5271a71e51a5d0f0a'
}
HASHES={
 'evidence/freeze.json':'4f08fdcbea032bbf55af11fd782f84b728c0bcf5367e77cabcaab3116584049d',
 'evidence/GLOBAL_SEAL.json':'fc64e800497d498c16d07f8b4b28067da1e469d0d815d3b576ba3954d7ce769f'
}

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def main():
    for fn,sha in {**SOURCE,**HASHES}.items():
        path=EXP/fn
        if digest(path)!=sha:
            raise ValueError(f'pre-outcome SHA256 mismatch {fn}: {digest(path)} expected {sha}')
    freeze=json.loads((EXP/'evidence/freeze.json').read_text())
    seal=json.loads((EXP/'evidence/GLOBAL_SEAL.json').read_text())
    if freeze['trained_states']!=0 or freeze['heldout_constructed'] is not False:
        raise ValueError('pretrain freeze barrier invalid')
    if freeze['source_hashes']!={
        k:v for k,v in SOURCE.items() if k!='tests/__not_used__'
    }:
        raise ValueError('seven-source hash roster changed')
    if seal['state_count']!=192 or seal['heldout_constructed'] is not False or len(seal['records'])!=192:
        raise ValueError('preheldout global state count mismatch')
    if seal['source_hashes']!=freeze['source_hashes'] or seal['config_hash']!=freeze['config_hash']:
        raise ValueError('seal source/config not tied to freeze')
    if len({(x['pool'],x['seed'],x['policy']) for x in seal['records']})!=192:
        raise ValueError('seal contains duplicated or missing state identifier')
    print('NORMMATCH_PREOUTCOME_SOURCE_SHA_AND_GLOBAL_SEAL_MANIFEST_PASS')
    print('Note: raw .pt file digests cannot be validated without full-evidence ZIP.')

if __name__=='__main__':
    main()
