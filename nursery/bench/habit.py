"""Is what a brain gained in the field learning within the life, or one habit?  The same brain with its memory wiped at every look, how often it goes when full and when low, and a bodiless rule that only goes or eats.   python bench/habit.py LIVES NAME=FILE[:COPY] .."""
import sys,os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, roomE_field as R, infant2 as I
E,DEV=Y.E,Y.DEV; n=int(ARG[0]); sd=[]; nm=[]
for x in ARG[1:]:
    a,f=x.split('='); b=torch.load(f.split('#')[0],weights_only=True,map_location='cpu'); 
    for m,d in (enumerate(b['brain']) if 'brain' in b else [(0,b)]):
        if '#' in f and str(m) not in f.split('#')[1].split(','): continue
        sd.append(E.one(d)); nm.append(f'{a}.{m}')
th=torch.stack(sd).to(DEV); M=len(sd); out={}
for reset in (False,True):
    keep=[]
    def watch(t,ws,a):
        if not keep: keep.append(ws[0])
    with torch.no_grad(): r=Y.lives(E.named(th),[('@',n)],1901858568,616161,True,T=256,watch=watch,reset=reset)['@']
    S={k:v.view(M,n).sum(1) for k,v in keep[0].stat.items()}; out[reset]=(r[1],S['full_go']/S['full'].clamp(min=1),S['low_go']/S['low'].clamp(min=1),S['took']/S['food'].clamp(min=1))
C='yIL892ADGHKNPRJm'
with torch.no_grad(): o=Y.lives(E.named(th),[(k,150) for k in C],1901858568,515002,True,floors=(.2,))
o=torch.stack([o[k][0] for k in C])
for m in range(M): a,b=out[False],out[True]; print(f'{nm[m]:14s} alive {a[0][m]:.2f} memory wiped {b[0][m]:.2f} | goes when full {a[1][m]:.2f} when low {a[2][m]:.2f} | takes food in view {a[3][m]:.2f} | childhood {o[:,m].mean():.2f} | lost most',' '.join(f'{C[j]}{float(o[j,m]-o[j,0]):+.2f}' for j in (o[:,m]-o[:,0]).argsort()[:4].tolist()),flush=True)
