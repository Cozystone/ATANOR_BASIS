import torch
S=torch.load('signal_map.pt'); F=S['old']['sq']; used=F>0; eps=F[used].mean()*.01
vp=lambda k:(S[k]['var']+S['old']['var'])/8+(.5*(S[k]['m']+S['old']['m']))**2
aF=used/(F+eps)
for k in '7ck':
    ab=(S[k]['A']*S[k]['B'])[used]; kF=float((ab/vp(k).sqrt()[used]).sum()/(aF[used]*ab).sum()); n=int(used.sum()); rho=(n/float((vp(k)[used]*aF[used]**2).sum()))**.5
    print(k,'kappa of F for Adam speed 1: %.3e'%kF,'| length-matched rho %.3e'%rho,'| so speed-matched F walks %.2f of the length Adam walks'%(kF/rho))
print('eps %.3e, median F %.3e, 1%% %.3e, 99%% %.3e, used %d'%(eps,F[used].median(),F[used][::5].quantile(.01),F[used][::5].quantile(.99),used.sum()))
