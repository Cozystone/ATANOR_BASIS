"""python judge6.py NAME WANT_SEED LOOKS LINE HAND_SEED    the published verdict of step three, first half, for a child that foresees place by place; HAND_SEED 0: leave the hand out"""
if __name__=='__main__':
    import sys,pickle,torch,numpy as np,torch.nn.functional as F; from placed import Placed, wants; from lived import on; D='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.25)
    m=Placed().cuda(); m.load_state_dict(torch.load(D+sys.argv[1]+'.pt',weights_only=True)); m.eval(); X=pickle.load(open(D+f'want_{sys.argv[2]}.pkl','rb')); LK=int(sys.argv[3]); LN=float(sys.argv[4]); a=wants(m,X,LK,16,2); R={}; I=torch.arange(5,device='cuda')
    with torch.no_grad():      # the best plain table, through the same eye
        for b in range(0,len(X),25):
            o=X[b:b+25]; B=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,A,d=[t(i).transpose(0,1)[-LK:] for i in (0,1,2)]; five=t(3).long(); be,ba=t(4),t(5); fl=be.flatten(0,1).transpose(0,1); al=ba.flatten(0,1).transpose(0,1)
            with torch.autocast('cuda',torch.bfloat16): v=torch.cat([m.sense(e[k:k+20],A[k:k+20],e[k-1] if k else None)[0] for k in range(0,LK,20)]).float(); w=m.sense(fl[-1:],al[-1:],fl[-2])[0][0].float().view(B,5,-1)-v[-1][:,None]
            for k in (4,8):
                hold=torch.stack([d==five[:,j] for j in range(5)],2); h=hold.clone()
                for i in range(1,k): h[i:]&=hold[:-i]
                h=h[k:].float(); dv=v[k:]-v[:-k]; M=torch.einsum('tbj,tbz->bjz',h,dv)/(h.sum(0)[...,None]+1)
                for nm,q in (('direction',F.normalize(M,dim=-1)),('less the common',F.normalize(M-M.mean(1,keepdim=True),dim=-1))): R.setdefault(f'{k} {nm}',[]).append((torch.einsum('bjz,bwz->bwj',q,w).argmax(2)==I).float().flatten())
    R={k:float(torch.cat(x).mean()) for k,x in R.items()}; b=max(R.values()); print('plain tables',{k:round(x,3) for k,x in R.items()}); c=on(m,pickle.load(open(D+f'fresh_{sys.argv[5]}.pkl','rb')),240) if sys.argv[5]!='0' else float('nan')
    print(f'line 1 ({LN}): {a:.3f} {a>=LN} | line 2 (+.05 over the best table {b:.3f}): {a-b:+.3f} {a-b>=.05} | line 3 (hand kept, .70): {c:.3f} {c>=.70}',flush=True)
