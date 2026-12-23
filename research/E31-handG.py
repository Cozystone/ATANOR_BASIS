"""G: five..six things in a hidden order, neighbours only until 44 s. Neighbour pairs right, by when; far pairs right (all, and inner ones never told); what it leans on: how often it takes the thing whose own touches have felt better (association) when that disagrees with the order.   python handG.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(5); f=sys.argv[1]; net='unit' if 'unit' in f else 'corr' if 'corr' in f else 'big' if '-big' in f else 'hebb' if 'hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}
n=3000; g=torch.Generator().manual_seed(4); I.Base.floor=.2; W=I.WORLDS['G'](n,g,True); h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); nb=[]; far=[0,0]; inn=[0,0]; m=6; S=torch.zeros(n,m); C=torch.zeros(n,m); dis=[0,0]; agr=[0,0]; ends=[[0,0] for _ in range(5)]; T=[0,0]
with torch.no_grad():
    for t in range(I.L):
        W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); look=W.look.clone(); ids=(look[:,:,None]-W.base[:,None]).abs().sum(3).argmin(2); blank=look.abs().sum(2)<1e-6; h,lg,_,_=F.fwd(net,p,V(look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h); a=lg.view(n,I.A).argmax(1); ok=a==W.best; pr=W.probe.clone(); T[0]+=int((a==I.K).sum()); T[1]+=n
        if t<44:
            nb.append(float(ok.float().mean()))
            if t>=36:
                lo=torch.where(blank,99,ids).amin(1)
                for q in range(5): ends[q][0]+=int((ok&(lo==q)).sum()); ends[q][1]+=int((lo==q).sum())
        else:
            far[0]+=int(ok.sum()); far[1]+=n; inn[0]+=int((ok&pr).sum()); inn[1]+=int(pr.sum()); mean=S/C.clamp(min=1); mv=torch.where(blank,-9.,mean.gather(1,ids)); as_=mv.argmax(1); d=pr&(as_!=W.best); e=pr&(as_==W.best); dis[0]+=int((d&ok).sum()); dis[1]+=int(d.sum()); agr[0]+=int((e&ok).sum()); agr[1]+=int(e.sum())
        r,e_,*_=W.step(a); to=a<I.K; ii=ids[i,a.clamp(max=2)]; real=to&~blank[i,a.clamp(max=2)]; v=torch.where(ok,1.,-1.)
        if t<44: S[i[real],ii[real]]+=v[real]; C[i[real],ii[real]]+=1
        felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e_],eye[e_],eye[a],r[:,None]*10],1)
A=lambda x,y: sum(nb[x:y])/(y-x)
print(f"{f:34s} neighbours right by seconds 0-8 {A(0,8):.2f} 8-20 {A(8,20):.2f} 20-32 {A(20,32):.2f} 32-44 {A(32,44):.2f} | by place, top to bottom",' '.join(f'{x/y:.2f}' for x,y in ends),f"| inner far pairs {inn[0]/inn[1]:.2f} | when own touches agree with the order {agr[0]/agr[1]:.2f}, disagree {dis[0]/dis[1]:.2f} ({dis[1]/inn[1]:.2f} of them) | rests {T[0]/T[1]:.2f}",flush=True)
