"""the floor for a wanted moment: a plain table of what each movement usually brought here (the child's own eye, its last 240 looks), nothing seen of the other ends"""
import pickle,torch,numpy as np,torch.nn.functional as F; from cere import Cere; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+'want_5.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.2); m=Cere().cuda(); m.load_state_dict(torch.load(D+'k4.pt',weights_only=True)); m.eval(); R={}; I=torch.arange(5,device='cuda')
with torch.no_grad():
    for b in range(0,len(X),25):
        o=X[b:b+25]; B=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a,d=[t(i).transpose(0,1) for i in (0,1,2)]; five=t(3).long(); be,ba=t(4),t(5); fl=be.flatten(0,1).transpose(0,1); al=ba.flatten(0,1).transpose(0,1)
        with torch.autocast('cuda',torch.bfloat16): v=torch.cat([m.sense(e[k:k+20],a[k:k+20],e[k-1] if k else None)[0] for k in range(0,240,20)]).float(); bv=torch.cat([m.sense(fl[k:k+8],al[k:k+8],fl[k-1] if k else e[-1].repeat_interleave(5,0))[0] for k in (0,8)]).float().view(16,B,5,-1)
        for k in (4,8):
            hold=torch.stack([d==five[:,j] for j in range(5)],2); h=hold.clone()
            for i in range(1,k): h[i:]&=hold[:-i]
            h=h[k:].float(); dv=v[k:]-v[:-k]; n=h.sum(0)[...,None]; M=torch.einsum('tbj,tbz->bjz',h,dv)/(n+1)
            for far in (8,16):
                w=bv[far-1]-v[-1][:,None]
                for nm,q in (('direction',F.normalize(M,dim=-1)),('direction less the common',F.normalize(M-M.mean(1,keepdim=True),dim=-1))): R.setdefault(f'stroke of {k}, wanted {far} off, {nm}',[]).append((torch.einsum('bjz,bwz->bwj',q,w).argmax(2)==I).float().flatten())
for k,x in R.items(): print('  ',k,'%.3f'%float(torch.cat(x).mean()))
