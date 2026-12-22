"""K: on pairs shown before, takes the good one? on brand-new pairs, passes?   python handK.py CHECKPOINT..."""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
for f in sys.argv[1:]:
    net='hebb' if 'hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}; g=torch.Generator().manual_seed(4); n=2500; I.Base.floor=.2; w=I.WORLDS['K'](n,g,True); h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); c={'known':[0,0,0],'new':[0,0,0]}; asked=torch.zeros(n,6); fst=[0,0]
    with torch.no_grad():
        for t in range(I.L):
            w.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); ask=t>=8 and t%2==1; good=w.v.argmax(1); h,lg,_,_=F.fwd(net,p,V(w.look),V(torch.stack([w.store,w.lamp],1)),V(felt),V(w.sound),h); a=lg.view(n,I.A).argmax(1)
            if ask:
                for q,m in (('known',w.known_now),('new',~w.known_now)): c[q][0]+=int(m.sum()); c[q][1]+=int((m&(a==good)).sum()); c[q][2]+=int((m&(a<I.K)&(w.v[i,a.clamp(max=I.K-1)]<0)).sum())
            look=w.look; r,e,*_=w.step(a); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
    I.Base.floor=0.; print(f,' | '.join(f'{q} pair: good {v[1]/v[0]:.2f} bad {v[2]/v[0]:.2f} passes {1-(v[1]+v[2])/v[0]:.2f}' for q,v in c.items()),flush=True)
