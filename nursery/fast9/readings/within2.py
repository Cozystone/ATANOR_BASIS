"""room 2: does the being get better within one life?  among the living, belly held, by eighths.  python tmp/within2.py T,T N FILE.."""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I
OP=1901858568; F=ARG[2:]; M=len(F); p=Y.J.load(F); R=I.WORLDS['2']; n=int(ARG[1])
with torch.no_grad():
    for hid in (True, False):
        for T in map(int,ARG[0].split(',')):
            c=torch.zeros(8,M,device=Y.DEV); a=torch.zeros(8,M,device=Y.DEV)
            class Q(R):
                def step(s,x): al=s.alive.clone(); r=super().step(x); j=min(7,(s.t-1)*8//T); c[j]+=(r[2]&al).view(M,-1).sum(1); a[j]+=al.view(M,-1).sum(1); return r
            I.WORLDS['now']=Q; Y.lives(p,[('now',n)],OP,41,hid,floors=(.2,),T=T); z=c/a.clamp(min=1)
            print('held ' if hid else 'lived',T,'looks |',' '.join('%.2f'%v for v in z.mean(1).tolist()),'| last eighth by birth',' '.join('%.2f'%v for v in z[7].tolist()),flush=True)
