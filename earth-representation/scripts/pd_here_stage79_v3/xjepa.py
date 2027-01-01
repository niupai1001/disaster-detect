"""Directional latent prediction on common, independently supported regions."""
from collections import Counter,defaultdict
from types import SimpleNamespace as NS
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import days
from .support19 import legal,support
from .batch import scene,_transfer_scene
from .data import REFERENCES
from .model import Model,area_read,sum_by


def make_pair(d,pairs,device='cpu'):
    grouped=defaultdict(list)
    dirs=[]
    rel=[]
    left,right=[],[]
    for k,(i,j) in enumerate(pairs):
        x,y=d.obs[i],d.obs[j]
        if not legal(x,y): raise ValueError("ineligible cross-observation")
        a,b=d.get(i),d.get(j)
        left.append(a)
        right.append(b)
        rel.append([math.log(b.pitch/a.pitch),math.asinh(days(x,y)/7.)])
        dirs.append(x["payload"]+"->"+y["payload"])
        first=i<j
        m=support(a,b) if first else support(b,a)
        if m is None: raise ValueError("unregistered support")
        ca=m['a_coarse']==first
        key=(m['coarse'],m['fine']) if ca else (m['fine'],m['coarse'])
        grouped[key].append((k,ca,m))
    maps=[]
    for (u,v),items in grouped.items():
        fields=[[] for _ in range(8)]
        start=0
        for k,ca,m in items:
            n=len(m['pi'])
            coarse=(np.arange(n),m['ids'],np.ones(n))
            fine=(m['row'],m['col'],m['weights'])
            src,dst=(coarse,fine) if ca else (fine,coarse)
            for store,val in zip(fields,(np.full(n,k),m['pi'],src[0]+start,
                   src[1]+k*(56>>u)**2,src[2],dst[0]+start,dst[1]+k*(56>>v)**2,dst[2])):
                store.append(val)
            start+=n
        maps.append((u,v,[torch.as_tensor(np.concatenate(t),dtype=torch.float if i in (1,4,7) else torch.long,device=device) for i,t in enumerate(fields)]))
    def full(views,ix):
        return scene(views,[v.q for v in views],[d.obs[p[ix]] for p in pairs],REFERENCES,device)
    return NS(src=full(left,0),dst=full(right,1),maps=maps,rel=torch.tensor(rel,device=device,dtype=torch.float),
              dirs=dirs,coverage=dict(Counter(dirs)))


def move_pair(b,device):
    for part in (b.src,b.dst): _transfer_scene(part,device)
    b.rel=b.rel.to(device)
    b.maps=[(u,v,[x.to(device) for x in f]) for u,v,f in b.maps]


def centered(pred,target,pi,idx,n):
    def subtract(x):
        return x-sum_by(x*pi[:,None],idx,n)[idx]
    a,b=subtract(pred.float()),subtract(target.detach().float())
    error=F.smooth_l1_loss(a,b,beta=1.,reduction='none').mean(-1)
    return sum_by(error*pi,idx,n),a,b


class Predictor(nn.Module):
    def __init__(self,widths):
        super().__init__()
        self.psi=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128))
        self.phi=nn.Sequential(nn.Linear(258,128),nn.SiLU(),nn.Linear(128,128))
        self.h=nn.ModuleList(nn.Linear(d,256) for d in widths)
        self.q=nn.Linear(128,256)
        self.out=nn.ModuleList(nn.Linear(256,d,bias=False) for d in widths)

    def pool(self,d,qa):
        active=qa.any((1,3))
        return (self.psi(d*0.125)*active[...,None]).sum(1)/active.sum(1,keepdim=True).clamp_min(1)

    def forward(self,x,u,v,p,t,rel,idx):
        q=self.phi(torch.cat([p,t-p,rel],-1))
        return self.out[v](F.gelu(self.h[u](x))*(1+self.q(q).tanh()[idx]))


class Joint19(Model):
    def __init__(self,pretrained=True,*args,**kwargs):
        super().__init__(pretrained,*args,**kwargs)
        self.cross_latent=None
        with torch.random.fork_rng(devices=[]):
            self.predictor=Predictor(self.encoder.widths)

    def pair_loss(self,b,accel=None,diagnostic=None,swap=None):
        src,dst=b.src,b.dst
        if accel:
            h,d=self.encoder.tokens(src,True)
            levels=accel.student_backbone(h,slot=1)
        else: levels,d=self.encoder(src,True)
        with torch.no_grad():
            if accel:
                teacher=accel.teacher_backbone(self.teacher.tokens(dst,True)[0])
            else: teacher=self.teacher(dst,True)[0]
        p=self.predictor.pool(d,src.qa)
        t=self.predictor.pool(self.encoder.entry.operator(dst.raw),dst.qa)
        rel=b.rel
        if swap is not None: t,rel=swap(t,rel)
        n=len(b.dirs)
        terms=[]
        for u,v,f in b.maps:
            idx,pi=f[:2]
            x=area_read(levels[u],f[2:5],len(idx))
            y=area_read(teacher[v],f[5:],len(idx))
            y=F.layer_norm(y,(y.size(-1),))
            pred=self.predictor(x,u,v,p,t,rel,idx)
            loss,a,z=centered(pred,y,pi,idx,n)
            terms.append(loss)
            if diagnostic is not None:
                diagnostic.append((pred,y,pi,idx,a,z))
        # Include all four outputs in the captured backward even on shallow-only batches.
        return torch.stack(terms).sum(0)+sum(h[0,0,0]*0 for h in levels)

    def forward(self,b,ws,wc,accel=None,diagnostic=None):
        assert b.cross is None and not hasattr(b,'paired')
        m=super().forward(b,ws,0.,accel,cross_scale=0.)
        assert not {'cross_y','cross_f','value_mean'}.intersection(m)
        if wc:
            m['single']=m['total']
            m['xjepa']=self.pair_loss(b.xpair,accel,diagnostic=diagnostic).mean()
            m['total']=m['single']+wc*m['xjepa']
        return m


def spatial_variance(diagnostic, n=None):
    """Equal-pair area-weighted spatial variance & centered cosine across all pairs."""
    if not diagnostic:
        return {}
    with torch.no_grad():
        if n is None:
            n = max(int(idx.max()) for _, _, _, idx, _, _ in diagnostic) + 1
        p2 = diagnostic[0][4].new_zeros(n)
        t2 = diagnostic[0][4].new_zeros(n)
        dot = diagnostic[0][4].new_zeros(n)
        seen = diagnostic[0][4].new_zeros(n)
        for _, _, pi, idx, a, z in diagnostic:
            p2 = p2 + sum_by(a.square().mean(-1) * pi, idx, n)
            t2 = t2 + sum_by(z.square().mean(-1) * pi, idx, n)
            dot = dot + sum_by((a * z).mean(-1) * pi, idx, n)
            seen = seen + sum_by(pi, idx, n)
        valid = seen > 0
        cos = dot[valid] / (p2[valid].sqrt() * t2[valid].sqrt()).clamp_min(1e-12)
        return dict(
            pred_spatial_var=float(p2[valid].mean()),
            teacher_spatial_var=float(t2[valid].mean()),
            centered_cos=float(cos.mean()),
        )

