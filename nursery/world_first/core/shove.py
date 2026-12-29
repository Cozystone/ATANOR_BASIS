"""Shove the core, shake it, cut it, and see whether it comes back (sixty-four copies of each)."""
import torch, math, sys
from core import *
B=64
for spark in (1e-6,0.):
  print(f'##### spark {spark:g}')
  for N in (2,4,8) if spark else (2,4):
    c0=Core(B,N,spark=spark); c0.go(20000); print(f'=== {N} cells ({N*N+N} numbers)')
    def after(s,T=16000): X=s.go(T); m=level(X); b=back(X); return f'back in {b.median():.0f} s (slowest {b.max():.0f} s), quietest 26 s {m.min():.3f}, at the end {m[:,-5:].min():.3f}..{m[:,-5:].max():.3f}, live {alive(X[:,-3000:]).min():.2f} of {N}'
    for name,fac in (('its own wires x100',100.),('its own wires x1/100',.01)): s=c0.copy(); s.W=s.W*fac; print(f'{name:30s}: {after(s)}',flush=True)
    g=torch.Generator(dev).manual_seed(5); R=lambda *n:torch.randn(*n,generator=g,device=dev,dtype=F); d=torch.nn.functional.normalize(R(B,N),dim=1); one=torch.zeros(B,N,device=dev,dtype=F); one[:,0]=1
    for name,mk in (('noise from outside',lambda A:(lambda t:A*R(B,N))),('one steady shove',lambda A:(lambda t:A*d)),('one cell shaken by a wave',lambda A:(lambda t:A*math.sin(2*math.pi*t/50)*one))):
        for A in (1.,100.):
            s=c0.copy(); X=s.go(8000,mk(A)); m=level(X); print(f'{name:25s} x{A:<4g}: during it, first 26 s {m[:,0].mean():.3f}, then {m[:,-10:].min():.3f}..{m[:,-10:].max():.3f}; let go: {after(s)}',flush=True)
    for name in ('half of the wires cut','half of the cells cut off'):
        s=c0.copy()
        if 'wires' in name: s.W=s.W*(torch.rand(s.W.shape,generator=g,device=dev,dtype=F)>.5)
        else: s.W[:,:N//2]=0; s.W[:,:,:N//2]=0; s.x[:,:N//2]=0
        print(f'{name:30s}: {after(s,24000)}',flush=True)
