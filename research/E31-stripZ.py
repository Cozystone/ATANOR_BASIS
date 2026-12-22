"""Z beat by beat (one look a second): . rest, o early touch of the food, x touch of another thing, | the second it ripens, O eats.   python stripZ.py SEED"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, sflock as F, infant2 as I
torch.set_num_threads(4); p={k:v.float()[None] for k,v in torch.load(f'out/infsec-hebb_Z_{sys.argv[1]}.pt',weights_only=True).items() if k!='eye'}
n=600; g=torch.Generator().manual_seed(4); I.Base.floor=.2; W=I.WORLDS['Z'](n,g,False); h=torch.zeros(1,n,F.HID['hebb']); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); R=[]; c=[0,0,0,0,0]; d=torch.ones(1,1,n); pr=[]; gt=[]
with torch.no_grad():
    for t in range(64):
        W.dt=torch.ones(n); W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); h,lg,v,_=F.fwd('hebb',p,V(W.look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h,d); a=lg.view(n,I.A).argmax(1); P=lg.view(n,I.A).softmax(1); pr.append(P.max(1).values.mean()); T=a==W.food; rp=W.ripe.clone(); look=W.look
        c[0]+=int((T&~rp).sum()); c[1]+=int((~rp).sum()); c[2]+=int(((a<I.K)&~T).sum()); c[3]+=int((a==I.K).sum()); c[4]+=int((T&rp).sum())
        R.append([('|' if rp[j] and not T[j] else 'O' if rp[j] else 'o' if T[j] else 'x' if a[j]<I.K else '.') for j in range(6)]); r,e,*_=W.step(a); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
print('seed',sys.argv[1],f'unripe: touches food {c[0]/c[1]:.2f} | other things {c[2]/n/64:.2f} | rests {c[3]/n/64:.2f} | meals a life {c[4]/n:.1f} | how sure of its choice: first 8 s {float(torch.stack(pr[:8]).mean()):.2f}, later {float(torch.stack(pr[8:]).mean()):.2f}')
[print('  ripens every',int(W.tau[j]),''.join(r[j] for r in R)) for j in range(6)]
