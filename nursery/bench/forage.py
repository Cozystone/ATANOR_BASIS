"""The child in someone else's world without end: Forager (andnp/forager 91d3815), its code untouched, flowers .1 thorns .2 walls .01 as in its own README, on a field of 64 by 64 (README: 1000 by 1000).
One uncut life, weights frozen.  The translator, fixed before any score (12-27): the child faces one way and sees three cells: left, ahead, right.  Each kind of thing has a look thrown once for the life; an empty cell shows nothing.  Choosing a place = stepping there and facing that way.  Resting = staying and turning the head a quarter to the right (without it a being that will not step on thorns is walled in for good; mended before any score of the child was seen).  A flower fills the belly by .2, thorns take .2; it sinks .05 a look, never below .2.
python bench/forage.py LOOKS LIVES SEED FILE..   env WIPE=1 memory emptied at every look; WHO=coin|greedy|ahead instead of the child (greedy: told what is good: an open flower first, never thorns)
SWAP=k: after every k looks the look of flowers and the look of thorns change places (mine, not the benchmark's)"""
import sys, os, time; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.','D:/ATANOR-experiments/benchmarks/forager']; sys.argv=['x','-']
import numpy as np, torch, anyroom as Y
from forager.Env import ForagerEnv; from forager.config import ForagerConfig; from forager.objects import Wall, Flower, Thorns
E,J,DEV=Y.E,Y.J,Y.DEV; OP=1901858568; T,n,SEED,F=int(ARG[0]),int(ARG[1]),int(ARG[2]),ARG[3:]; M=len(F); N=M*n; WIPE,WHO,SWAP=os.environ.get('WIPE')=='1',os.environ.get('WHO','child'),int(os.environ.get('SWAP',0))
def world(s): e=ForagerEnv(ForagerConfig(size=64,object_types={'wall':Wall,'flower':Flower,'thorns':Thorns},observation_mode='objects',aperture=3,seed=s)); e.generate_objects(.1,'flower'); e.generate_objects(.01,'wall'); e.generate_objects(.2,'thorns'); return e
env=[world(SEED*1000+i%n) for i in range(N)]; ob=np.stack([e.start() for e in env]); face=np.zeros(N,int); rng=np.random.RandomState(SEED); CELL=np.array([[0,1],[1,2],[2,1],[1,0]]); g=torch.Generator(device=DEV).manual_seed(SEED); kind=torch.nn.functional.normalize(torch.randn(n,3,8,generator=g,device=DEV),dim=2).repeat(M,1,1)      # names sorted: flower thorns wall
p=E.named(E.load(F)); V=lambda x:x.view(M,n,*x.shape[1:]).float(); st=J.fresh(M,n,opts=OP); felt=torch.zeros(N,17,device=DEV); store=torch.full((N,),.5,device=DEV); al=torch.ones(N,device=DEV); z=torch.zeros(N,device=DEV); snd=torch.zeros(N,8,device=DEV); R=np.zeros((T,N)); could=np.zeros((T,N)); rest=np.zeros((T,N)); I_=np.arange(N); t0=time.time()
with torch.no_grad():
    for t in range(T):
        d=(face[:,None]+np.array([-1,0,1]))%4; see=ob[I_[:,None],CELL[d][...,0],CELL[d][...,1]].astype(np.float32); could[t]=(see[:,:,0]>0).any(1); k=kind if not SWAP or (t//SWAP)%2==0 else kind[:,[1,0,2]]; look=torch.einsum('nks,nsd->nkd',torch.tensor(see,device=DEV),k); st=J.fresh(M,n,opts=OP) if WIPE else st
        if WHO=='child': lg,_,_,st=J.beat(p,V(look),V(store),V(z),V(snd),V(felt),st,OP); a=lg.reshape(N,4).argmax(1)
        elif WHO=='coin': a=torch.tensor(rng.randint(0,4,N),device=DEV)
        elif WHO=='ahead': a=torch.ones(N,dtype=torch.long,device=DEV)
        else: s_=see[:,:,0]*4-see[:,:,1]*4-see[:,:,2]+np.array([0,.5,0])+rng.rand(N,3)*.1; a=torch.tensor(np.where(s_.max(1)>-2,s_.argmax(1),3),device=DEV)
        ac=a.cpu().numpy(); r=np.zeros(N,np.float32)
        for i in range(N):
            if ac[i]<3: face[i]=d[i,ac[i]]; ob[i],r[i]=env[i].step(int(face[i]))
            else: face[i]=(face[i]+1)%4
        R[t]=r; rest[t]=ac==3; dv=torch.tensor(r,device=DEV)*.2; store=(store+dv-.05).clamp(.2,1); felt=J.felt_of(look,a,a,dv,al)
q=lambda x:x.reshape(-1,M,n); B=max(1,T//4) if not SWAP else SWAP; print(f'{WHO}{" memory emptied" if WIPE else ""} | {n} lives of {T} looks, {time.time()-t0:.0f}s, swap {SWAP}')
for m in range(M if WHO=='child' else 1):
    r,c,s=q(R)[:,m],q(could)[:,m],q(rest)[:,m]; print('  ',F[m][-12:-3] if WHO=='child' else WHO,'| worth a look, by part of life',' '.join('%+.3f'%r[b:b+B].mean() for b in range(0,T,B)),'| first 20 looks %+.3f'%r[:20].mean(),'| flowers %.3f thorns %.3f rest %.2f'%((r>0).mean(),(r<0).mean(),s.mean()),'| a flower in view taken %.2f'%((r>0).sum()/c.sum()))
    if SWAP: print('      the first ten looks after a change %+.3f, looks 11-50 %+.3f, the rest %+.3f'%tuple(np.mean([r[b+x:b+y].mean() for b in range(SWAP,T,SWAP)]) for x,y in ((0,10),(10,50),(50,SWAP))))
