import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, sflock as S, infant2 as I
torch.manual_seed(0); M,T,n=2,20,6
for net in ('gru','hebb'):
    p={k:v[None].repeat(M,*[1]*v.dim())+0 for k,v in F.make(net,3).state_dict().items() if k!='eye'}; p={k:v+.05*torch.randn_like(v) for k,v in p.items()}
    look=torch.randn(M,T,n,I.K,I.D); rest=torch.rand(M,T,n,2); felt=torch.randn(M,T,n,I.D+2*I.A+1); snd=torch.randn(M,T,n,I.W); h=torch.zeros(M,n,F.HID[net])
    a=F.fwd(net,p,look,rest,felt,snd,h); one=torch.ones(M,T,n); b=S.fwd(net,p,look,rest,felt,snd,h,one)
    d=torch.rand(M,T,n)*1.75+.25; c=S.fwd(net,p,look,rest,felt,snd,h,d); q=h; o=[]
    for t in range(T): q,lg,_,_=S.fwd(net,p,look[:,t:t+1],rest[:,t:t+1],felt[:,t:t+1],snd[:,t:t+1],q,d[:,t:t+1]); o.append(lg)
    print(net,'same as the beat cell at one a second',float((a[1]-b[1]).abs().max()),'| whole life = step by step, uneven',float((c[1]-torch.cat(o,1)).abs().max()))
p={k:v.float()[None] for k,v in torch.load('out/infmany-hebb_N_1.pt',weights_only=True).items() if k!='eye'}; print('N infant in the seconds room',S.exam('hebb',p,'Z',n=400)[0]['paces'])
