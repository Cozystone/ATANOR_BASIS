"""Y: is it its own memory? At the first look at the first pair that returns: right, split by what it had itself touched of that pair in the first 12 s (good one / only the bad one / neither), after being gone for 25, 41, 70, 110 s (reared with 18..46 s); and, in place of the bad one or the good one, a thing never met: does it take the old good one, does it keep off the old bad one?   python handY.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, sflock as F, infant2 as I
torch.set_num_threads(5); f=sys.argv[1]; net='hebb' if '-hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}; n=1200; K=I.K; eye=torch.eye(I.A); i=torch.arange(n); Y=I.WORLDS['Y']; near=lambda L,x: ((L-x[:,None]).abs().sum(2)<1e-5)
def run(gone,mode,wipe=False,seed=4):
    g=torch.Generator().manual_seed(seed); I.Base.floor=.2; Y.gone=gone; W=Y(n,g,True); h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); d=torch.ones(n); tg=torch.zeros(n,6,dtype=torch.bool); R=[]
    for t in range(int((gone+4)/.8)+12):
        W.dt=torch.exp(torch.rand(n,generator=g)*2.0794-1.3863); W.sense(); look=W.look; pr=W.probe.clone(); m=W.match[i,0]; G,B=m//3,3+m%3
        if mode!='both' and pr.any():
            x=W.six[i,B if mode=='good+new' else G]; at=near(look,x); new=W.looks(2)[:,0]; look=torch.where((at&pr[:,None])[:,:,None],new[:,None],look); W.look=look
        V=lambda x:x.view(1,1,n,*x.shape[1:]); h2=h*0 if wipe else h; h,lg,_,_=F.fwd(net,p,V(look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h2,d.view(1,1,n)); a=lg.view(n,I.A).argmax(1)
        if pr.any():
            c=look[i,a.clamp(max=2)]; to=a<K; R.append(torch.stack([near(c[:,None],W.six[i,G])[:,0]&to,near(c[:,None],W.six[i,B])[:,0]&to,to,tg[i,G],tg[i,B]],1)[pr].float())
        if t<40:
            c=look[i,a.clamp(max=2)]
            for q in range(6): tg[:,q]|=near(c[:,None],W.six[:,q])[:,0]&(a<K)&(W.clock<12)
        r,e,*_=W.step(a); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],(r/W.dt)[:,None]*10],1); d=W.dt.clone()
    I.Base.floor=0.; Y.gone=None; return torch.cat(R)
M=lambda x: f'{float(x.mean()):.2f}' if len(x)>20 else ' -  '
with torch.no_grad():
    print(f)
    for gone in (25.,41.,70.,110.):
        q=run(gone,'both'); gd,bd=q[:,3]>0,q[:,4]>0; print(f'  gone {gone:.0f} s: takes the good one {M(q[:,0])} (memory wiped {M(run(gone,"both",True)[:,0])}) | had touched the good one {M(q[gd,0])} ({float(gd.float().mean()):.2f}), only the bad one {M(q[bd&~gd,0])} ({float((bd&~gd).float().mean()):.2f}), neither {M(q[~bd&~gd,0])} ({float((~bd&~gd).float().mean()):.2f})',flush=True)
    a,b=run(33.,'good+new'),run(33.,'bad+new'); ga,bb=a[:,3]>0,b[:,4]>0; print(f'  gone 33 s: old good one beside a thing never met: takes the old {M(a[ga,0])} | old bad one beside a thing never met: takes the old {M(b[bb,1])}, the new {M(b[bb,2]-b[bb,1])}',flush=True)
