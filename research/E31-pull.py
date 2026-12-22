"""Do the rooms push against each other? For one infant: the direction each room's lives push its weights (the nursery's own loss), measured twice on separate lives.
agree with itself = cosine of the two halves; between rooms = mean cosine across halves, divided by the noise ceiling sqrt(self_i*self_j).   python pull.py CHECKPOINT SEED"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(7); f=sys.argv[1]; p={k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}; KS='ADGHKNPR'; ks=list(p); n=1024
def push(kind,seed):
    g=torch.Generator().manual_seed(seed); Z=F.live('hebb',p,[{kind:n}],g,harm=torch.ones(1),act=True); got={}
    class O:
        def step(s,_,gr): [got.__setitem__(k,got.get(k,0)+x) for k,x in gr.items() if x is not None]
    F.learn('hebb',p,O(),Z,g,epochs=1,parts=4); return torch.cat([got[k].flatten() for k in ks if k in got and not k.startswith(('val','act.2'))])
A={k:(push(k,1+int(sys.argv[2])),push(k,1001+int(sys.argv[2]))) for k in KS}; c=lambda a,b: float(torch.nn.functional.cosine_similarity(a,b,0)); own={k:c(*A[k]) for k in KS}
print(f,'agrees with itself',{k:round(v,2) for k,v in own.items()},'size',{k:round(float(A[k][0].norm()),2) for k in KS}); print('    '+'     '.join(KS))
for a in KS: print(a,' '.join('  .  ' if a==b else f'{(c(A[a][0],A[b][1])+c(A[a][1],A[b][0]))/2:+.2f}' for b in KS),flush=True)
