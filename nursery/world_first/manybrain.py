"""Brains grown on in longer lives (12-29).  Each starts from where it stood after the two-minute lives and gets the same lives, as many lessons.
python manybrain.py KIND FROM BIRTH STEPS : KIND homes | keeps | gru | pages; saves out/long_KINDm_BIRTH.pt, or with TAG another name.  PLACES LAG EDGE SLOW, SLOTS EVERY as in homes.py, longbrain.py"""
import sys,os,time,numpy as np,longbrain as L,manyread as M; L.S=300
def make(kind,dev='cuda'):
    import homes; return homes.build(dev) if kind=='homes' else L.net(kind,dev=dev)
def wake(m,path,dev):
    import torch,torch.nn.functional as F; w=torch.load(path,weights_only=True,map_location=dev)
    if 'at.weight' in w and len(w['at.weight'])!=L.S: w['at.weight']=F.interpolate(w['at.weight'].T[None],size=L.S,mode='linear',align_corners=True)[0].T      # its sense of when, stretched over the longer life
    m.load_state_dict(w); return m
def says(kind,name,B,D,dev='cuda',tell=False,truth=None):
    import torch; m=wake(make(kind,dev),L.O+f'long_{name}.pt',dev); m.eval(); P=[]; Z=[]; g=torch.Generator().manual_seed(1); m.truth=None
    with torch.no_grad():
        for i in range(0,len(B),50):
            b,d=torch.from_numpy(B[i:i+50]).to(dev),torch.from_numpy(D[i:i+50]).to(dev).long(); p=0
            for _ in range(4): q=torch.argsort(torch.rand(len(d),5,generator=g),1).to(dev); y=m(b,q.gather(1,d)); y=y.gather(2,q.gather(1,d)[:,8::8,None,None].expand(-1,-1,1,38))[:,:,0] if y.dim()==4 else y; p=p+y[...,16:].sum(-1)/4*64
            P.append(p.cpu()); Z+=[m.log.cpu()] if kind=='homes' else []
    P=torch.cat(P).numpy(); return (P,torch.cat(Z).numpy()) if tell else P
if __name__=='__main__':
    import torch,torch.nn as nn; kind,src,birth,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); dev='cuda'; BS=int(os.environ.get('BS','32')); LR=float(os.environ.get('LR','4e-4')); tag=os.environ.get('TAG',kind+'m'); torch.manual_seed(1000+birth); t0=time.time(); m=wake(make(kind),L.O+f'long_{src}.pt',dev)
    B,D,W=M.load(os.environ.get('LIVES','rear')); B,D=torch.from_numpy(B).to(dev),torch.from_numpy(D).to(dev); print(tag,birth,len(B),'lives',sum(p.numel() for p in m.parameters()),'links',flush=True); opt=torch.optim.AdamW(m.parameters(),LR,weight_decay=.02,betas=(.9,.98)); s=0; n=0
    for u in range(N):
        for g in opt.param_groups: g['lr']=LR*min(1,(u+1)/100)*(.5+.5*np.cos(np.pi*u/N))
        i=torch.randint(len(B),(BS,)).to(dev); b=B[i]; d=torch.argsort(torch.rand(BS,5).to(dev),1).gather(1,D[i].long())
        with torch.autocast(dev,torch.bfloat16): p=m(b,d)
        if p.dim()==4: p=p.gather(2,d[:,8::8,None,None].expand(-1,-1,1,38))[:,:,0]
        x=torch.cat([b[:,7::8,:16]*4.,b[:,7::8,32:].float()],-1)/64; x=x[:,1:]-x[:,:-1]; f=lambda c:(p.float()[...,c]-x[...,c]).square().mean()/(x[...,c].square().mean()+1e-3); l=f(slice(16,38))+.3*f(slice(0,16)); s+=f(slice(16,38)).item(); n+=1; opt.zero_grad(); l.backward(); q=nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step() if torch.isfinite(q) else print('thrown away')
        if u==9 or (u+1)%max(N//10,1)==0: print(tag,birth,u+1,'foreseen %.3f'%(1-s/n),round(time.time()-t0),'s','%.1f GB'%(torch.cuda.max_memory_allocated()/2**30),flush=True); s=n=0
    torch.save(m.state_dict(),L.O+f'long_{tag}_{birth}.pt'); B,D,W=M.load('practice'); P=says(kind,f'{tag}_{birth}',B,D); M.table({tag:P},M.target(B),W)
