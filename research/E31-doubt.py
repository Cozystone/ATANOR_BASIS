"""Try to break a good inference score. Room G's exam on sheets never used before. all: every unseen pair. first: only the first time that very pair is met in the life. very first: only the first unseen pair of the whole life.
true: as lived. lies: the felt good/bad of every touch is told upside down. sheet out / trunk out: one half of the memory wiped at every look. shuffled looks at the exam: things get new looks when the unseen pairs begin (nothing learnt can help).   python doubt.py CHECKPOINT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(3); f,net=sys.argv[1:3]; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}; K=I.K; n=2000; old=F.fwd; mode='true'; H=176
def fwd(net,p,look,rest,felt,sound,h):
    if mode=='lies': felt=torch.cat([felt[...,:-1],-felt[...,-1:]],-1)
    if mode=='sheet out': h=torch.cat([h[...,:H],h[...,H:]*0],-1)
    if mode=='trunk out': h=torch.cat([h[...,:H]*0,h[...,H:]],-1)
    return old(net,p,look,rest,felt,sound,h)
F.fwd=fwd; W=I.WORLDS['G']; keep=[]; init=W.__init__
def spy(s,*a,**k): init(s,*a,**k); keep.append(s)
W.__init__=spy
@torch.no_grad()
def run(sheet):
    I.Base.floor=.2; Z=F.live(net,p,[{'G':n}],torch.Generator().manual_seed(sheet),True); I.Base.floor=0.; w=keep[-1]; ok,pr,look=Z[9][0]>0,Z[10][0]>0,Z[0][0]
    ids=(look[:,:,:,None]-w.base[None,:,None]).abs().sum(4).argmin(3); there=look.abs().sum(3)>1e-6; key=torch.zeros(len(pr),n,w.m).scatter_add_(2,ids,there.float()).clamp(max=1); code=(key*2.**torch.arange(w.m)).sum(2).long()
    seen=torch.zeros(n,2**w.m,dtype=torch.bool); i=torch.arange(n); first=torch.zeros_like(pr)
    before=0
    for t in range(len(pr)): first[t]=pr[t]&~seen[i,code[t]]; before+=int((pr[t]&seen[i,code[t]]).sum()); seen[i,code[t]]=True
    vf=pr&(pr.long().cumsum(0)==1); m=lambda q: float(ok[q].float().mean()); return m(pr),m(first),m(vf),float(first.sum()/pr.sum())
out=[]
for mode in ('true','lies','sheet out','trunk out'):
    R=[run(s) for s in ((901,902) if mode=='true' else (901,))]; out.append(f"{mode}: "+' ; '.join(f"all {a:.2f} first {b:.2f} very first {c:.2f}" for a,b,c,_ in R)+(f" (first meetings are {R[0][3]:.2f} of all)" if mode=='true' else ''))
print(f,'|',' | '.join(out),flush=True)
