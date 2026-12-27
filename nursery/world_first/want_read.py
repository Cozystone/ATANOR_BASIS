import sys,pickle,torch,numpy as np,torch.nn.functional as F; from cere import Cere; from change import ChRecalling; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+f'want_{sys.argv[1]}.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.35)
def pos(a): return a.float()
for n in sys.argv[2:]:
    m=(ChRecalling if n[0]=='b' else Cere)().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); m.eval(); R={}; EF=[]
    with torch.no_grad():
        for b in range(0,len(X),25):
            o=X[b:b+25]; B=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a,d=[t(i).transpose(0,1) for i in (0,1,2)]; five=t(3).long(); be,ba=t(4),t(5)
            with torch.autocast('cuda',torch.bfloat16): v,s=[torch.cat(z) for z in zip(*[m.sense(e[k:k+20],a[k:k+20],e[k-1] if k else None) for k in range(0,240,20)])]; h,_=m.live(v,s,m.fresh(B,'cuda'),did=d.long()); mem=m.lay(m.start(B,'cuda'),h,v,d.long()); z=[m.about(h[-1],five[:,j],mem).float() for j in range(5)]
            fl=be.flatten(0,1).transpose(0,1); al=ba.flatten(0,1).transpose(0,1)      # looks, B*5
            with torch.autocast('cuda',torch.bfloat16): bv=torch.cat([m.sense(fl[k:k+8],al[k:k+8],fl[k-1] if k else e[-1].repeat_interleave(5,0))[0] for k in (0,8)]).float().view(16,B,5,-1)
            now=v[-1].float()
            for k,look in enumerate((0,3,15)):
                w=F.normalize(m.is_eye(bv[look]).float(),dim=-1); q=torch.stack([m.ahead(x,2*k) for x in z],1); S=torch.einsum('bjz,bwz->bwj',q,w); S2=S-S.mean(1,keepdim=True); R.setdefault(f'scene, wanted {look+1} looks off',[]).append((S2.argmax(2)==torch.arange(5,device='cuda')).float().flatten())
                c=m.came(bv[look]-now[:,None]); q=torch.stack([m.coming(x) for x in z],1); S=torch.einsum('bjz,bwz->bwj',q,c); R.setdefault(f'change, wanted {look+1} looks off',[]).append((S.argmax(2)==torch.arange(5,device='cuda')).float().flatten()); S=S-S.mean(1,keepdim=True)
                R.setdefault(f'change, against its usual, wanted {look+1} looks off',[]).append((S.argmax(2)==torch.arange(5,device='cuda')).float().flatten())
            # own effect: how far the foreseen change under a movement stands from the mean of the five; against how far the picture really went
            q=torch.stack([m.coming(x) for x in z],1); im=(q-q.mean(1,keepdim=True)).norm(dim=2); L=be[:,:,3].float(); re=((L-L.mean(1,keepdim=True)).abs().amax(-1)>20).float().mean((2,3)); EF.append(torch.stack([im,re]).cpu())
    print(n,flush=True); [print('   ',k,'%.3f'%float(torch.cat(x).mean())) for k,x in R.items()]; im,re=torch.cat(EF,1); r=lambda x:x.argsort(1).argsort(1).float(); print('    own effect imagined against real, rank agreement within a moment %.3f; the movement it thinks strongest is the strongest %.3f (blind .20)'%(float(((r(im)-2)*(r(re)-2)).mean()/2),float((im.argmax(1)==re.argmax(1)).float().mean())),flush=True)
