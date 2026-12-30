"""How far do the things that MAY BE LIKED give the needs away ?  (na)  Dice bodies ; how well can thirst, hunger, tiredness, as far as the picture shows them (below 5 of 9), be read as ONE STRAIGHT ARROW off
 the 21 impressions of born.py | 21 numbers out of a small newborn net, links by lot, never touched | the same net with plain straight mixtures
Read on bodies the arrow was not made from.  1 = the need lies there ready, 0 = nothing of it.   python gives.py PORT DOINGS [SEED]    env DEV
CLOCK=1 in a world without needs (FREE=food,drink): the need she WOULD have at her age.  What can be read there is only that night falls at a certain age ; it must be taken off the first reading."""
import sys,os,torch,numpy as np,torch.nn as nn,torch.nn.functional as F; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import *; from child import canvas,eyeof; from born import impression,NAMES,D
CLOCK=int(os.environ.get('CLOCK','0')); PORT,T=int(sys.argv[1]),int(sys.argv[2]); SEED=int(sys.argv[3]) if len(sys.argv)>3 else 0; dev=os.environ.get('DEV','cpu'); torch.manual_seed(SEED+31); rng=np.random.default_rng(SEED+31); d=Door(PORT); N=d.N; V=eyeof(N,dev,SEED)
nets=[nn.Sequential(nn.Conv2d(27,32,3,2,1),nn.SiLU(),nn.Conv2d(32,32,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(512,D)).to(dev) for _ in range(3)]; mix=[torch.randn(27*256,D,device=dev)/83 for _ in range(3)]
pic,_,o=d.now; e,at=V.look(canvas(pic,dev)); im,w=impression(e,None); X={'the 21 impressions':[],**{f'newborn net {i+1}':[] for i in range(3)},**{f'straight mixture {i+1}':[] for i in range(3)}}; Y=[]
for t in range(T):
    pic,x,o=d.do(rng.integers(43,size=N)); e,at=V.look(canvas(pic,dev)); im,w=impression(e,w)
    if x.any(): V.eye.reset(torch.from_numpy(np.flatnonzero(x)).to(dev))
    if t%4: continue
    with torch.no_grad():
        X['the 21 impressions'].append(im.cpu().numpy()); [X[f'newborn net {i+1}'].append(n(e.float()).cpu().numpy()) for i,n in enumerate(nets)]; [X[f'straight mixture {i+1}'].append((e.float().flatten(1)@m).cpu().numpy()) for i,m in enumerate(mix)]
    y=np.clip((5-(o[:,1:4] if not CLOCK else np.maximum(9-np.floor(o[:,7:8]/np.array([[26,21,31]])),0)))/5,0,1); y[x>0]=np.nan; Y.append(np.concatenate([y,o[:,6:7]],1))
Y=np.stack(Y); fit=np.arange(N)%2==0; print(f'{N} bodies, {T} doings ; share of moments with the need showing: food {np.nanmean(Y[...,0]>0):.2f} drink {np.nanmean(Y[...,1]>0):.2f} energy {np.nanmean(Y[...,2]>0):.2f}')
for k,v in X.items():
    v=np.stack(v); mu,sd=v.reshape(-1,D).mean(0),v.reshape(-1,D).std(0)+1e-6; v=np.clip((v-mu)/sd,-4,4); R=[]
    for j in range(3):
        y=Y[...,j]; ok=~np.isnan(y); f=lambda b: np.concatenate([v[:,b][ok[:,b]],np.ones((ok[:,b].sum(),1))],1); a=np.linalg.solve(f(fit).T@f(fit)+10*np.eye(D+1),f(fit).T@y[:,fit][ok[:,fit]]); p=f(~fit)@a; q=y[:,~fit][ok[:,~fit]]; R.append((1-((q-p)**2).mean()/q.var(),a[:D]))
    y=Y[...,:3].sum(-1); ok=~np.isnan(y); f=lambda b: np.concatenate([v[:,b][ok[:,b]],np.ones((ok[:,b].sum(),1))],1); a=np.linalg.solve(f(fit).T@f(fit)+10*np.eye(D+1),f(fit).T@y[:,fit][ok[:,fit]]); q=y[:,~fit][ok[:,~fit]]; p=f(~fit)@a
    print(f'{k:20s} hunger {R[0][0]:+.2f} thirst {R[1][0]:+.2f} tiredness {R[2][0]:+.2f} | all three in one arrow {1-((q-p)**2).mean()/q.var():+.2f}'+(' | that arrow against need: '+', '.join(f'{NAMES[i]} {-a[i]/np.linalg.norm(a[:D]):+.2f}' for i in np.argsort(-abs(a[:D]))[:6]) if k.startswith('the') else ''),flush=True)
print('END')
