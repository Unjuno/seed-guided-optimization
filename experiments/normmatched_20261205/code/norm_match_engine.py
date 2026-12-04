"""Controlled study of raw versus fixed-norm Muon/AdamW hidden proposals.

All optimizer shadows update from the true realized gradient. Only the
selected hidden proposal is applied to real model weights. Output/bias AdamW
always updates. Fixed-norm policies exactly impose a Frobenius update norm
0.0825 after update 80; the first 80 actual updates use pure Muon.
"""
from __future__ import annotations
import math
import torch
from switch_engine import ShadowEngine

POLICIES = ('Mraw','B50raw','Mmatch','B50match')
TARGET_NORM = .0825


def proposal_update(muon:torch.Tensor, adam:torch.Tensor, *, alpha:float,
                    match_norm:bool, target_norm:float) -> torch.Tensor:
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    if not math.isfinite(target_norm) or not target_norm>0:
        raise ValueError('invalid target norm')
    if muon.shape != adam.shape or muon.ndim != 2:
        raise ValueError('hidden proposal shape mismatch')
    delta = (1.-alpha)*muon + alpha*adam
    if not torch.isfinite(delta).all():
        raise ValueError('nonfinite update')
    if match_norm:
        norm = delta.norm()
        if not float(norm) > 1.e-12:
            raise ValueError('zero or degenerate update norm')
        delta = delta * (float(target_norm)/norm)
    return delta


class NormEngine(ShadowEngine):
    def step(self,x:torch.Tensor,y:torch.Tensor,policy:str,t:int) -> dict[str,float]:
        if policy not in POLICIES or t!=self.steps+1 or t not in range(1,201):
            raise ValueError('bad policy or update order')
        self.model.train(); self.model.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(self.model(x)[0],y)
        if not torch.isfinite(loss): raise ValueError('nonfinite loss')
        loss.backward()
        g=self.hidden.grad.detach().clone()
        before=self.hidden.detach().clone()
        for p,opt in ((self.shadow_a,self.hidden_a),(self.shadow_m,self.hidden_m)):
            with torch.no_grad():p.copy_(before)
            p.grad=g.clone()
            opt.step()
        da=self.shadow_a.detach()-before
        dm=self.shadow_m.detach()-before
        alpha=0. if t<=80 or policy in ('Mraw','Mmatch') else .5
        norm_control=t>80 and policy in ('Mmatch','B50match')
        if t<=80 or (policy=='Mraw'):
            with torch.no_grad():self.hidden.copy_(self.shadow_m)
        else:
            delta=proposal_update(dm,da,alpha=alpha,match_norm=norm_control,target_norm=TARGET_NORM)
            with torch.no_grad():self.hidden.copy_(before+delta)
        applied=(self.hidden.detach()-before)
        self.head.step();self.steps+=1
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError('nonfinite model parameter')
        nm=float(dm.norm());na=float(da.norm());
        cos=float((da*dm).sum()/(da.norm()*dm.norm()).clamp_min(1e-30))
        return dict(train_ce=float(loss.detach()),hidden_grad_norm=float(g.norm()),
                    update_norm_a=na,update_norm_m=nm,update_cosine=cos,
                    applied_norm=float(applied.norm()),alpha=alpha,
                    norm_matched=int(norm_control),target_norm=TARGET_NORM)
