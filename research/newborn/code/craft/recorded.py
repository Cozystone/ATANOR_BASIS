"""A piece of reckoning recorded once on the card and played again (maker).   R=Recorded(f) ; R()   f reads and writes fixed places only, draws no dice, gives nothing back.  The first `warm` times it runs as it is (while it is being recorded nothing is reckoned, only written down)."""
import torch
class Recorded:
    def __init__(s,f,warm=2,on=True): s.f,s.warm,s.on,s.g,s.k=f,warm,on,None,0
    def __call__(s):
        if s.g is None and (not s.on or s.k<s.warm): s.k+=1; s.f(); return
        if s.g is None:
            torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): s.f()
            s.g=g
        s.g.replay()
