"""What does the world of hidden bodies hold for a brain? Everything answers as it lives, before it feels: 1.06 s ahead, told the movements meant in between.
sum = one plain sum mended exactly every look, with fading (eight tries, picked on lives 1-4); told = the same with one sum for each body and told which body it is (what perfect recognition and no forgetting would give).
python d2price.py [d1|d2]"""
import sys,numpy as np,torch,time
D='cuda'; H=8; t0=time.time(); which=sys.argv[1] if len(sys.argv)>1 else 'd2'; Z=torch.from_numpy(np.load(f'out/{which}lives.npy')[:,:27273]).to(D).double(); N=Z.shape[1]; B=np.load('out/d2which.npy') if which=='d2' else np.zeros((8,N),int)
mu,sd=Z[:,:4000].mean((0,1)),Z[:,:4000].std((0,1))+1e-3; Z=((Z-mu)/sd).clamp(-5,5); S,U=Z[...,:54],Z[...,54:]; TR=[0.,30.,60.,120.,300.,600.,1200.,1e9]; TR=TR[1:]+[15.]; C=len(TR); L=8
back=np.full((L,N),-1); seen=np.zeros((L,N),int)
for l in range(L):
    s=0; met={}
    for t in range(N):
        if t==0 or B[l,t]!=B[l,t-1]: s=t; met[B[l,t]]=met.get(B[l,t],0)+1
        back[l,t]=t-s; seen[l,t]=met[B[l,t]]
def feat(t): return torch.cat([Z[:,t-j] for j in range(3)]+[U[:,t+j] for j in range(1,H+1)]+[torch.ones(L,1,device=D).double()],1)
TRY=[(f,r) for f in(20.,45.,120.,600.) for r in(3.,30.)]; C=8; TR=TRY
def live(told):   # exact weighted least squares held up by a steady ridge, so quick fading cannot blow up; solved afresh every fourth look
    c=1 if told else C; nb=4 if told else 1; f=feat(10).shape[1]; A=torch.zeros(L,c,nb,f,f,device=D).double(); Y_=torch.zeros(L,c,nb,f,54,device=D).double(); W=torch.zeros_like(Y_); T_=[(1e9,30.)] if told else TRY; lam=torch.tensor([np.exp(-.132/x[0]) for x in T_],device=D).double()[None,:,None,None]; I=torch.stack([torch.eye(f,device=D).double()*x[1] for x in T_])[None]; ar=torch.arange(L,device=D); g3=lambda x:torch.stack([x[...,a:b].sum(-1) for a,b in((0,16),(16,32),(32,54))],-1); Es,Qs=[],[]
    for t in range(10,N-H):
        k=torch.tensor(B[:,t] if told else np.zeros(L,int),device=D); x=feat(t); y=S[:,t+H]-S[:,t]; p=torch.einsum('lf,lcfo->lco',x,W[ar,:,k]); Es.append(g3((p-y[:,None])**2)); Qs.append(g3(y**2)); u=t-H
        if u<10: continue
        k=torch.tensor(B[:,u] if told else np.zeros(L,int),device=D); x=feat(u); y=S[:,t]-S[:,u]; A[ar,:,k]=lam*A[ar,:,k]+(x[:,:,None]*x[:,None])[:,None]; Y_[ar,:,k]=lam*Y_[ar,:,k]+(x[:,:,None]*y[:,None])[:,None]
        if t%4==0: W[ar,:,k]=torch.cholesky_solve(Y_[ar,:,k],torch.linalg.cholesky(A[ar,:,k]+I))
    return torch.stack(Es,2).cpu().numpy(),torch.stack(Qs,1).cpu().numpy()
b,sn=back[:,10:N-H],seen[:,10:N-H]; late=np.arange(10,N-H)[None]>N//3
def mark(E,Q,m): return np.array([(1-E[l][m[l]].sum(0)/Q[l][m[l]].sum(0)) for l in range(4,8)])
E1,Q=live(False); pk=np.array([np.mean([(1-E1[l,c][late[0]].sum(0)/Q[l][late[0]].sum(0)).mean() for l in range(4)]) for c in range(C)]); c=int(pk.argmax()); print('fading s',TR,np.round(pk,3),'picked',TR[c]); E2,_=live(True)
for nm,m in(('all, after first 20 min',late|(b<0)),('0-5 s after a body returns',(b<38)&(b>=0)&(sn>1)&late),('5-20 s',(b>=38)&(b<152)&(sn>1)&late),('20-60 s',(b>=152)&(b<455)&(sn>1)&late),('later',(b>=455)&(sn>1)&late)):
    m=np.broadcast_to(m,b.shape)
    if m[4:].sum()<100 or (which=='d1' and nm[0]!='a'): continue
    a,o=mark(E1[:,c],Q,m),mark(E2[:,0],Q,m); print(f'{nm:28s} plain sum joints %.2f speed %.2f skin %.2f  all %.3f | told which body %.2f %.2f %.2f  all %.3f | room %.3f +- %.3f'%(*a.mean(0),a.mean(),*o.mean(0),o.mean(),(o-a).mean(),(o-a).mean(1).std()/2))
print('%.0f s'%(time.time()-t0))
