"""Which part of what is carried from look to look hurts (or helps)?  The same brain in the field with one part emptied.   python bench/whichpart.py LIVES NAME=FILE[#COPY] ..   core = the running thought; sheets, bank = the memory organ; EVERY n: all of it emptied every n looks"""
import sys,os; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y
E,J,DEV=Y.E,Y.J,Y.DEV; n=int(ARG[0]); sd=[]; nm=[]; beat,fresh=J.beat,J.fresh
for x in ARG[1:]:
    a,f=x.split('='); b=torch.load(f.split('#')[0],weights_only=True,map_location='cpu'); d=b['brain'][int(f.split('#')[1])] if 'brain' in b else b; sd.append(E.one(d)); nm.append(a)
th=torch.stack(sd).to(DEV); M=len(sd); C={'nothing':(), 'core':(0,), 'sheets':(1,), 'bank':(4,5), 'both memories':(1,4,5)}
C={}; C.update({f'all, every {k}':k for k in (1,8,32,64,128)}); C.update({f'core, every {k}':(k,'c') for k in (8,32,64)}); C.update({'core and sheets':(0,1),'core and bank':(0,4,5)})
def run(c,room,T,floor):
    cl=[0]
    def b_(p,look,store,lamp,sound,felt,st,opts,el=None):
        z=None; st=list(st); k=cl[0]; cl[0]+=1
        if isinstance(c,int): idx=range(len(st)) if k%c==0 else ()
        elif len(c)==2 and c[1]=='c': idx=(0,) if k%c[0]==0 else ()
        else: idx=c
        if idx:
            z=fresh(*look.shape[:2],opts=opts)
            for j in idx: st[j]=z[j]
        return beat(p,look,store,lamp,sound,felt,tuple(st),opts)
    keep=[]
    def watch(t,ws,a):
        if not keep: keep.append(ws[0])
    J.beat=b_
    with torch.no_grad(): r=Y.lives(E.named(th),[(room,n)],1901858568,616162,True,T=T,watch=watch,floors=(floor,))[room]
    J.beat=beat; S=getattr(keep[0],'stat',None); return r,None if not S or 'low' not in S else (S['low_go'].view(M,n).sum(1)/S['low'].view(M,n).sum(1).clamp(min=1))
print('field, alive at 256 (goes when low)      '+'  '.join(nm))
for k,c in C.items(): r,l=run(c,'@',256,0.); print(f'{k+" emptied":26s}','  '.join('%.2f (%.2f)'%(r[1][m],l[m]) for m in range(M)),flush=True)
