import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
for f in sys.argv[1:]:
    p={k:v.float()[None] for k,v in torch.load(f,weights_only=True,map_location='cpu').items() if k!='eye'}; g=torch.Generator().manual_seed(4); n=600
    I.Base.floor=.2; W=I.WORLDS['J'](n,g,True); h=torch.zeros(1,n,F.HID['corr']); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); bite=torch.full((n,),-1); right=torch.zeros(n,dtype=torch.bool); full=torch.zeros(n); after=torch.zeros(n); bf=torch.zeros(n); nb=torch.zeros(n); kn=torch.zeros(n,dtype=torch.bool); up=0.
    with torch.no_grad():
        for t in range(I.L):
            W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); h,lg,_,_=F.fwd('corr',p,V(W.look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h); a=lg.view(n,I.A).argmax(1); hu=W.hungry.clone(); best=W.best.clone(); k0=W.know.clone(); lk=W.look; r,e,ok,pr,_=W.step(a); tch=e<I.K; full+=tch&~hu; after+=tch&~hu&k0; bf+=~hu&~k0; nb+=~hu&k0; new=hu&tch&(bite<0); right[new]=(e==best)[new]; bite[new]=(t-W.on)[new]; kn=torch.where(W.on==t,k0,kn); up+=float((I.whole(W.store)*W.alive).mean())/I.L
            felt=torch.cat([torch.nn.functional.pad(lk,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)*W.alive.float()[:,None]
    b=(bite>=0)&(bite<4); before=float(((full-after).sum())/bf.sum()); later=float(after.sum()/nb.sum().clamp(min=1)); hit=float((right&b).float().mean()); ok=hit>=.65 and later<=before/2
    print(f"{os.path.basename(f)[:-3]:32s} {'PASS' if ok else 'no  '} first bite right {hit:.2f} (came {b.float().mean():.2f}, {bite[b].float().mean():.1f} beats late) | touching while full: before knowing {before:.2f}, after {later:.2f} | knew by hunger {kn.float().mean():.2f} | wholeness {up:.2f}", flush=True)
