"""Q: looks, then stops? touches a second while it is calm, before and after the inside of a food was seen; which things it reaches for.   python handQ.py CHECKPOINT..."""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
for f in sys.argv[1:]:
    net='hebb' if 'hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}
    for hid in (False,True):
        g=torch.Generator().manual_seed(4); n=2500; W=I.WORLDS['Q' if '_Q_' in f else 'J'](n,g,hid); h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); bef=[0,0]; aft=[0,0]; hit=tot=0; i=torch.arange(n); since=torch.full((n,),-1); prof=[[0,0] for _ in range(6)]; ever=torch.zeros(n)
        with torch.no_grad():
            for t in range(I.L):
                W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); h,lg,_,_=F.fwd(net,p,V(W.look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h); a=lg.view(n,I.A).argmax(1); full=~W.hungry; kn=W.know.clone(); T=a<I.K; since=torch.where(kn,since+1,since)
                for q,m in ((bef,full&~kn),(aft,full&kn)): q[0]+=int((T&m).sum()); q[1]+=int(m.sum())
                for b,(x,y) in enumerate(((0,1),(1,2),(2,4),(4,8),(8,16),(16,99))): m=full&kn&(since>=x)&(since<y); prof[b][0]+=int((T&m).sum()); prof[b][1]+=int(m.sum())
                look=W.look; r,e,ok,pr,_=W.step(a); hit+=int((ok&pr).sum()); tot+=int(pr.sum()); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
        print(f'{f} {"exam " if hid else "lived"} right {hit/max(1,tot):.2f} alive {float(W.alive.float().mean()):.2f} | touches a second: not yet known {bef[0]/max(1,bef[1]):.2f}, known {aft[0]/max(1,aft[1]):.2f} | after knowing, by seconds 0,1,2-3,4-7,8-15,16+:',' '.join(f'{x/max(1,y):.2f}' for x,y in prof),flush=True)
