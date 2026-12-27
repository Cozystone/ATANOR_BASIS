"""does anything in its own two minutes tell which of its movements really do something?  against the real effect of each, from one same moment (want_6, 960 looks lived).  rank agreement within a body (1 perfect, 0 nothing); how often the strongest is found (blind .20)"""
import pickle,torch,numpy as np,torch.nn.functional as F; from strokes import Strokes; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+'want_6.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.15); m=Strokes().cuda(); m.load_state_dict(torch.load(D+'s4.pt',weights_only=True)); m.eval(); R={}
def put(k,x,re):
    r=lambda z:z.argsort(1).argsort(1).float()-2; R.setdefault(k,[]).append(torch.stack([(r(x)*r(re)).mean(1)/2,(x.argmax(1)==re.argmax(1)).float()]).cpu())
with torch.no_grad():
    for b in range(0,len(X),10):
        o=X[b:b+10]; B=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a,d=[t(i).transpose(0,1) for i in (0,1,2)]; d=d.long(); five=t(3).long(); be=t(4)
        L=be[:,:,-1].float(); re=((L-L.median(1,keepdim=True)[0]).abs().amax(-1)>40).float().sum((2,3)); hv=[]; mem=m.start(B,'cuda'); h=m.fresh(B,'cuda'); V,Y,Q=[],[],[]
        with torch.autocast('cuda',torch.bfloat16):
            for s in range(0,960,40):
                v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+20],a[k:k+20],e[k-1] if k else None) for k in (s,s+20)])]; y,h=m.live(v,w,h,did=d[s:s+40]); tr=m.lay(mem,y,v,d[s:s+40]); Q.append(torch.stack([m.coming(m.about(y,five[:,j][None].expand(40,-1),tr).float(),1) for j in range(5)],2)); mem=m.keep(tr); V.append(v.float())
        V,Q=torch.cat(V),torch.cat(Q); ch=torch.stack([d==five[:,j] for j in range(5)],2)
        for n in (4,8):
            hold=ch.clone()
            for i in range(1,n): hold[i:]&=ch[:-i]
            H=hold[n:].float(); dv=V[n:]-V[:-n]; N=H.sum(0); M=torch.einsum('tbj,tbz->bjz',H,dv)/(N+1)[...,None]; c=m.came(dv); al=dv.mean(0)[:,None]
            put(f'stroke {n}: mean change it brought, apart from the usual change here',(M-al*(N/(N+1))[...,None]).norm(dim=2),re); sd=((H[...,None]*(dv[:,:,None]-M[None])**2).sum((0,3))/(N+1)).sqrt(); put(f'stroke {n}: the same, against its own scatter',(M-al*(N/(N+1))[...,None]).norm(dim=2)*N.sqrt()/(sd+1e-3),re); C=torch.einsum('tbj,tbz->bjz',H,c)/(N+1)[...,None]; put(f'stroke {n}: the same in what it aims at',(C-c.mean(0)[:,None]).norm(dim=2),re)
            if n==4: S=torch.einsum('tbjz,tbz->tbj',Q[:-n],c); G=(S*5-S.sum(2,keepdim=True))/4*dv.norm(dim=2)[...,None]; put('stroke 4: felt as its own doing, mean over strokes (what own.py goes by)',(G*H).sum(0)/(N+1),re)
        P=F.avg_pool2d(e.flatten(0,1).permute(0,3,1,2).float()/255,2).permute(0,2,3,1).view(960,B,32,32,3); H=ch[1:].float(); df=P[1:]-P[:-1]; T=torch.einsum('tbj,tbxyz->bjxyz',H,df)/(H.sum(0)+1)[...,None,None,None]; put('a plain picture of each movement, no mind',(T-df.mean(0)[:,None]).flatten(2).norm(dim=2),re); sp=(df.abs().amax(-1)>.05).float(); put('how much moved at all under it, no mind',torch.einsum('tbj,tb->bj',H,sp.mean((2,3)))/(H.sum(0)+1),re)
for k,x in R.items(): x=torch.cat(x,1); print('%.3f  strongest %.3f  '%tuple(x.mean(1).tolist()),k)
