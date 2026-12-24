"""Doubts about brain5 (reading fixed 17:24, before the first look):
 1. HUSHED: the sound stands still while the rule still follows the hidden bell. If the brain truly uses the sound, its score falls; if it only follows its last feelings, nothing changes.
 2. One life of 256 beats, never cut (these brains only ever lived 64).
Fixed: cells uses the never-lived sound if hushing costs it .05 or more in all four births (mean of the five sound rooms, beats 24-64).
       In the long life the last quarter (beats 193-256): cells >= .90 and >= look + .10 in all four births -> the never-lived kind is found within one uninterrupted life; else say by how much it falls short.
python long5.py KIND NURSERY"""
import os, sys; kind, nur = sys.argv[1:3]; sys.argv = sys.argv[:1]
import torch, brain5 as B, laws as Lw, infant2 as I
from infant2 import DEV
b = B.Brain(kind, [1, 2, 3, 4]); b.p = {k: v.to(DEV) for k, v in torch.load(f'out/b5_{kind}_{nur}_1.pt', weights_only=True).items()}; I.Base.floor = .2; n = 192
class Hush:
    def __init__(s, w): s.__dict__['w'] = w
    def __getattr__(s, k): return getattr(s.w, k)
    def sense(s): s.w.sense(); s.w.sound = s.w.tone[:, 0]
def run(f, beats, hush=False):
    g = torch.Generator(device=DEV).manual_seed(777); w = Lw.room('k', **f)(b.M * n, g, True); return B.live(b, Hush(w) if hush else w, g, False, beats=beats)[0]
f2 = lambda x: ' '.join(f'{v:.2f}' for v in x.tolist())
with torch.no_grad():
    for grp in ('LAMP', 'SOUND', 'OLD', 'NEW'):
        R, H = [], []
        for k, f in Lw.GROUPS[grp].items():
            r = run(f, 256); R.append(torch.stack([r[24:64].mean(0), r[64:128].mean(0), r[192:].mean(0)])); h = run(f, 64, True)[24:].mean(0) if grp == 'SOUND' else None; H.append(h) if h is not None else None
            print(f'  {kind:6s} {k:16s} beats 24-64 {f2(R[-1][0])} | 65-128 {f2(R[-1][1])} | 193-256 {f2(R[-1][2])}' + (f' | hushed 24-64 {f2(h)}' if h is not None else ''), flush=True)
        r = torch.stack(R).mean(0); print(f'{kind:6s} {grp:5s} MEAN     beats 24-64 {f2(r[0])} | 65-128 {f2(r[1])} | 193-256 {f2(r[2])}' + (f' | hushed 24-64 {f2(torch.stack(H).mean(0))}' if H else ''), flush=True)
