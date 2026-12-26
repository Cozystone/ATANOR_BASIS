"""room f, shape by shape: right share by quarter of a 256-look life, belly held; its wiped twin; alone, alive.  python tmp/famread.py N DICE FILE.."""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I, roomF
OP=1901858568; n,dice=int(ARG[0]),int(ARG[1]); F=ARG[2:]; M=len(F); p=Y.J.load(F); T=256; f=lambda x:' '.join('%.2f'%v for v in x.tolist())
with torch.no_grad():
    for k in range(8):
        z={}
        for how in ('held','wiped','alone'):
            c=torch.zeros(4,M,device=Y.DEV); a=torch.zeros(4,M,device=Y.DEV); last=[None]
            class Q(roomF.Wf):
                only=k
                def step(s,x): al=s.alive.clone(); r=super().step(x); j=(s.t-1)*4//T; c[j]+=(r[2]&al).view(M,-1).sum(1); a[j]+=al.view(M,-1).sum(1); last[0]=s.alive; return r
            I.WORLDS['now']=Q; Y.lives(p,[('now',n)],OP,dice+k,False,floors=(0. if how=='alone' else .2,),T=T,reset=how=='wiped'); z[how]=(c/a.clamp(min=1),last[0].view(M,-1).float().mean(1))
        h=z['held'][0]; print(f"{k} {roomF.NAMES[k]:9} {'HELD' if k in roomF.HELD else '    '} by quarter {f(h.mean(1))} | last by birth {f(h[3])} | wiped {f(z['wiped'][0][3])} | alone alive {f(z['alone'][1])}",flush=True)
