"""How blurred is each room's own lesson? Six separate bundles of 512 lives a room: mean cosine between bundles of the choice push (15 pairs, +- spread by leaving one bundle out), from it the share of the push that is signal with n lives a turn, and how the averaged lessons of G and the others lie to each other (noise-corrected).   python blur.py CHECKPOINT"""
import sys; sys.argv=[sys.argv[0],sys.argv[1]]
src=open('drown.py',encoding='utf8').read().split('one,two={},{}')[0].replace('n=448','n=512').replace('set_num_threads(5)','set_num_threads(6)').replace('for l in (-(','for l in (-('); exec(src)
import itertools
def choice(kind,seed):
    Z,adv=lives(kind,seed); M=Z[8]; mu=(adv*M).sum()/M.sum(); sd=(((adv-mu)**2*M).sum()/M.sum()).sqrt(); look,rest,felt,sound,a,lp0,V,R,M,_,_=Z; pr={k:v.detach().requires_grad_() for k,v in p.items()}; _,lg,_,_=F.fwd(net,pr,look,rest,felt,sound,torch.zeros(1,n,F.HID[net])); lp=lg.log_softmax(3).gather(3,a[...,None])[...,0]; gr=torch.autograd.grad(-((lp-lp0).exp()*(adv-mu)/sd*M).sum()/M.sum(),[pr[k] for k in ks],allow_unused=True)
    return torch.cat([(gr[i] if gr[i] is not None else torch.zeros_like(p[ks[i]])).flatten() for i in trunk])
R6={k:torch.stack([choice(k,100+s) for s in range(6)]) for k in 'GPAKD'}
def inner(X,Y,same): S=X@Y.T; return float((S.sum()-S.trace())/(len(X)*(len(X)-1))) if same else float(S.mean())
sig={k:inner(X,X,True) for k,X in R6.items()}; tot={k:float((X*X).sum(1).mean()) for k,X in R6.items()}; print(f)
for k,X in R6.items():
    jk=[inner(X[[i for i in range(6) if i!=j]],X[[i for i in range(6) if i!=j]],True)/tot[k] for j in range(6)]; m=sum(jk)/6; se=(5/6*sum((x-m)**2 for x in jk))**.5; c=sig[k]/tot[k]; s=max(c,1e-6)/(1-c)/512
    print(f'  {k} bundles agree {c:+.3f} +- {se:.3f} | signal share of the push at 300 lives {300*s/(1+300*s):.2f}, 2048 {2048*s/(1+2048*s):.2f}, 8192 {8192*s/(1+8192*s):.2f}'+('' if k=='G' or min(sig['G'],sig[k])<=0 else f" | averaged lesson against G's {inner(R6['G'],X,False)/(sig['G']*sig[k])**.5:+.2f}"))
