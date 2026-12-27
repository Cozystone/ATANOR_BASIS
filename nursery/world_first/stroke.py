"""how long should a stroke be?  one expectation per movement, kept over changes of 1, 2, 4, 8 looks while the movement is held; which of the five leads to the wanted moment?  blind .20; the child's own eye"""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from cere import Cere; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+f'want_{sys.argv[1]}.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.35); m=Cere().cuda(); m.load_state_dict(torch.load(D+'k4.pt',weights_only=True)); m.eval(); R={}; add=lambda k,x:R.setdefault(k,[]).append(x.float().flatten()); I=torch.arange(5,device='cuda')
with torch.no_grad():
    for b in range(0,len(X),25):
        o=X[b:b+25]; B=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a,d=[t(i).transpose(0,1) for i in (0,1,2)]; five=t(3).long(); be,ba=t(4),t(5); fl=be.flatten(0,1).transpose(0,1); al=ba.flatten(0,1).transpose(0,1)
        with torch.autocast('cuda',torch.bfloat16): v=torch.cat([m.sense(e[k:k+20],a[k:k+20],e[k-1] if k else None)[0] for k in range(0,240,20)]).float(); bv=torch.cat([m.sense(fl[k:k+8],al[k:k+8],fl[k-1] if k else e[-1].repeat_interleave(5,0))[0] for k in (0,8)]).float().view(16,B,5,-1)
        ch=torch.stack([d==five[:,j] for j in range(5)],2)      # T B 5
        for k in (1,2,4,8):
            hold=ch.clone()
            for i in range(1,k): hold[i:]&=ch[:-i]
            hold=hold[k:].float(); dv=v[k:]-v[:-k]; n=hold.sum(0); mu=dv.mean(0,keepdim=True)
            for nm,z,w in (('eye',dv,bv[k-1]-v[-1][:,None]),('aim',m.came(dv),m.came(bv[k-1]-v[-1][:,None]))):
                M=torch.einsum('tbj,tbz->bjz',hold,z)/(n+1)[...,None]; M=M-M.mean(1,keepdim=True); W=w-w.mean(1,keepdim=True); S=torch.einsum('bjz,bwz->bwj',M,W); add(f'{nm}: stroke of {k} looks, wanted at its end',S.argmax(2)==I)
                if nm=='eye':
                    for far in (8,16):
                        if far>k: w2=bv[far-1]-v[-1][:,None]; S=torch.einsum('bjz,bwz->bwj',M,w2-w2.mean(1,keepdim=True)); add(f'eye: stroke of {k} looks, wanted {far} looks off',S.argmax(2)==I)
            add(f'(movements held {k} looks at least once)',n>0)
        for k in (1,4,8,16): P=bv[k-1]; dif=(be[:,:,k-1].float().unsqueeze(1)-be[:,:,k-1].float().unsqueeze(2)).abs().amax(-1).gt(40).float().sum((-1,-2)); dif=dif+99*torch.eye(5,device='cuda'); add(f'(ends told apart by at least 6 dots after {k})',dif.amin(2)>=6)
for k,x in R.items(): print('   ',k,'%.3f'%float(torch.cat(x).mean()))
