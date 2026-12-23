"""G: what is inference worth to a life? Mean wholeness and survival of: one who knows the order; one who learns each neighbour pair at its first wrong/right touch and infers the far ones; the same but guessing the far ones; win-stay by the felt average of each thing; always guessing. Lived form and exam form."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys, torch, infant2 as I, roomsW
b,h=map(float,sys.argv[1:3]); roomsW.WW.big,roomsW.WW.hunger,roomsW.WW.calm=b,h,float(sys.argv[3])
torch.set_num_threads(3); roomsW.WW.near=float(sys.argv[4]); K=I.K
for hid in (False,):
    for way in ('knows','learns pairs, infers','learns pairs, else felt average','learns pairs, guesses far','felt average','guesses'):
        n=1500; g=torch.Generator().manual_seed(5); W=I.WORLDS['W'](n,g,hid); m=W.m; i=torch.arange(n); know=torch.zeros(n,m,m); S=torch.zeros(n,m); C=torch.zeros(n,m); up=0.; near=[0,0]; far=[0,0]
        for t in range(I.L):
            W.sense(); look=W.look; ids=(look[:,:,None]-W.base[:,None]).abs().sum(3).argmin(2); blank=look.abs().sum(2)<1e-6; r=torch.rand(n,K,generator=g)*1e-2-blank*99.
            if way=='knows': sc=W.v+r
            elif way=='guesses': sc=r
            elif way=='felt average': sc=torch.where(blank,-99.,(S/C.clamp(min=1)).gather(1,ids))+r
            else:
                R=know.clone()
                if 'infers' in way:
                    for _ in range(3): R=((R+R@R)>0).float()
                sc=r.clone()+(0 if 'else felt' not in way else torch.where(blank,-99.,.4*(S/C.clamp(min=1)).gather(1,ids)))
                for a in range(K):
                    for b in range(K):
                        if a!=b: sc[:,a]+=torch.where(blank[:,a]|blank[:,b],0.,R[i,ids[:,a],ids[:,b]]-R[i,ids[:,b],ids[:,a]])
            a=sc.argmax(1); ok=a==W.best; pr=W.probe.clone(); o=(near if t<54 else far); o[0]+=int(ok[pr].sum()) if t>=54 else int(ok.sum()); o[1]+=int(pr.sum()) if t>=54 else n
            other=torch.stack([((~blank[:,q])&(torch.arange(n)*0+q!=a)) for q in range(K)],1).float().argmax(1); ia,ib=ids[i,a],ids[i,other]; two=(~blank).sum(1)>1
            w=torch.where(ok,ia,ib); l=torch.where(ok,ib,ia); know[i[two],w[two],l[two]]=1.; S[i,ia]+=torch.where(ok,1.,-1.); C[i,ia]+=1
            W.step(a); up+=float((I.whole(W.store)*W.alive).mean())/I.L
        print('big',sys.argv[1],'hunger',h,'calm',sys.argv[3],'near',sys.argv[4],f'{way:28s} wholeness {up:.3f} alive {float(W.alive.float().mean()):.2f} | near {near[0]/near[1]:.2f} far {far[0]/max(1,far[1]):.2f}',flush=True)
