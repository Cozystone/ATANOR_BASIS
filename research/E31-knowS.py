import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
def pol(f):
    if f.startswith('#'): return None,None
    return ('hebb' if 'hebb' in f else 'gru'),{k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}
for f in ('one-hebb_S_1','mix-hebb_ADFGHMPRS_1','one-gru_S_1','#knows','#pass','#guess when hungry','#takes the one seen before'):
    net,p=pol(f); g=torch.Generator().manual_seed(4); n=2000; w=I.WORLDS['S'](n,g,False); I.Base.floor=0.; h=torch.zeros(1,n,F.HID[net]) if net else None; felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); c={k:[0,0,0] for k in ('shown','never shown')}; up=0.
    with torch.no_grad():
        for t in range(I.L):
            w.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); ask=t>=8 and t%2==1; good=w.v.argmax(1); k=torch.full((n,),I.K)
            if net: h,lg,_,_=F.fwd(net,p,V(w.look),V(torch.stack([w.store,w.lamp],1)),V(felt),V(w.sound),h); a=lg.view(n,I.A).argmax(1)
            else: a={'#knows':w.best,'#pass':k,'#guess when hungry':torch.where(w.store<.3,torch.where(torch.rand(n)<.5,good,w.v.argmin(1)),k),'#takes the one seen before':w.best}[f]
            if ask:
                for q,m in (('shown',w.known_now),('never shown',~w.known_now)): m=m&w.alive; c[q][0]+=int(m.sum()); c[q][1]+=int((m&(a==good)).sum()); c[q][2]+=int((m&(w.v[i,a.clamp(max=I.K-1)]<0)&(a<I.K)).sum())
            look=w.look; r,e,ok,pr,_=w.step(a); up+=float((I.whole(w.store)*w.alive).mean())/I.L; felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
    print(f'{f:28s}',' | '.join(f'{q}: takes good {v[1]/v[0]:.2f} bad {v[2]/v[0]:.2f} passes {1-(v[1]+v[2])/v[0]:.2f}' for q,v in c.items()),f'| whole {up:.2f} alive {float(w.alive.float().mean()):.2f}',flush=True)
