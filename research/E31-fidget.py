"""F: does it look to find out and then stop, or does it just never keep its hands still? touches while full, before and after the inside of a food was already seen."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
for f in ('one-hebb_F_1','fullsolo-hebb_F_1','one-gru_F_1','mix-hebb_ADFGHMPRS_1','mix-gru_ADFGHMPRS_1'):
    net='hebb' if 'hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}
    for wipe in (False,True):
        g=torch.Generator().manual_seed(4); n=1500; W=I.WORLDS['F'](n,g,True); I.Base.floor=.2; h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); bef=[0,0]; aft=[0,0]; toy=[0,0]; hit=tot=0; i=torch.arange(n)
        with torch.no_grad():
            for t in range(I.L):
                W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); h,lg,_,_=F.fwd(net,p,V(W.look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h*0 if wipe else h); a=lg.view(n,I.A).argmax(1); full=~W.hungry; kn=W.know.clone(); T=a<I.K; o=W.o[i,a.clamp(max=I.K-1)]
                for q,m in ((bef,full&~kn),(aft,full&kn)): q[0]+=int((T&m).sum()); q[1]+=int(m.sum())
                look=W.look; r,e,ok,pr,_=W.step(a); hit+=int((ok&pr).sum()); tot+=int(pr.sum()); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
        I.Base.floor=0.; print(f'{f:28s} {"memory wiped" if wipe else "as it is    "} right {hit/tot:.2f} | touches a beat while full: not yet known {bef[0]/max(1,bef[1]):.2f}, already known {aft[0]/max(1,aft[1]):.2f}',flush=True)
