"""What does the new memory do inside an infant? In room G: how much it writes (gate), how much it keeps, how big what the sheet already says is beside what it is asked to say, and pre's size (the correction only works fully if 2 g |pre|^2 is near 1).   python corrlook.py CHECKPOINT NET"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F
from infant2 import K
torch.set_num_threads(5); f,net=sys.argv[1:3]; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}; n=600
Z=F.live(net,p,[{'G':n}],torch.Generator().manual_seed(6),harm=torch.ones(1),act=True); look,rest,felt,sound=Z[:4]; al=Z[8][0]
x=torch.cat([look.flatten(3),sound,rest,felt],3)[0].transpose(0,1); H=176
y=torch.gru(x.transpose(0,1),torch.zeros(1,n,H),[p[f'cell.{q}_l0'][0] for q in ('weight_ih','weight_hh','bias_ih','bias_hh')],True,1,0.,False,False,False)[0]
P=p['look.weight'].shape[1]; Y=y[None]; pre=torch.tanh(F.lin(p,'pre',torch.cat([y,x.transpose(0,1)],2)[None]))[0]/P**.5; g,keep=F.lin(p,'gate',Y)[0].sigmoid().unbind(2); post=torch.tanh(F.lin(p,'post',Y))[0]
S=torch.zeros(n,post.shape[2],P); said=[]
for t in range(64):
    r=pre[t].unsqueeze(1); s=torch.bmm(S,r.transpose(1,2))[:,:,0]; said.append(s); e=(post[t]-s) if net=='corr' else post[t]; S=S*keep[t][:,None,None]+2*g[t][:,None,None]*e[:,:,None]*r
said=torch.stack(said); m=al>0; q=lambda v: ' '.join(f'{float(v[a:b][m[a:b]].mean()):.2f}' for a,b in ((1,8),(8,24),(24,44)))
print(f"{f}: gate {q(g)} | keep {q(keep)} | |pre|^2 {q(pre.square().sum(2))} | step 2g|pre|^2 {q(2*g*pre.square().sum(2))} | already said / asked {q(said.norm(dim=2)/post.norm(dim=2))}")
