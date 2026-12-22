import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
f=sys.argv[1]; net='hebb' if 'hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}
g=torch.Generator().manual_seed(4); n=400; W=I.WORLDS['J'](n,g,True); h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); rows=[]
with torch.no_grad():
    for t in range(I.L):
        W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); h,lg,_,_=F.fwd(net,p,V(W.look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h); a=lg.view(n,I.A).argmax(1); hu=W.hungry.clone(); b=W.best.clone(); st=W.store.clone(); pr=W.probe.clone()
        look=W.look; r,e,ok,_,_=W.step(a); rows.append(['.' if a[j]==I.K else ('O' if a[j]==b[j] else 'x') if hu[j] else 'o' for j in range(5)]); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
        rows[-1]=[c if not pr[j] else '['+c+']' for j,c in enumerate(rows[-1])]
print(f); [print('  hunger at',int(W.on[j]),''.join(r[j] for r in rows)) for j in range(5)]
