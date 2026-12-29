"""Hand-made players in the light world, before any child is reared: what a mindless mover gets, what one who knew everything would get.  No number is set by them: they are rulers.
python players.py [LIVES] [SECONDS]"""
import sys,time,math,torch
from light import *
B=int(sys.argv[1]) if len(sys.argv)>1 else 2048; N=int(float(sys.argv[2])/DT) if len(sys.argv)>2 else 1800
def swing(t,per,ph): return torch.sin(2*math.pi*(t*DT/per)+ph)
class Player:
    def __init__(s,w,kind,per=.9,size=1.):
        s.w,s.kind,s.per,s.size=w,kind,per,size; g=w.g; s.ph=torch.rand(w.B,16,device=w.dev,generator=g)*6.283; s.at=torch.zeros(w.B,dtype=torch.long,device=w.dev); s.hold=torch.zeros(w.B,device=w.dev); s.ear=torch.zeros(w.B,device=w.dev); s.quiet=torch.zeros(w.B,device=w.dev)
    def go(s,t):
        w=s.w; k=s.kind; sw=swing(t,s.per,s.ph)*s.size
        if k=='still': return sw*0
        if k=='lot': return torch.rand(w.B,16,device=w.dev,generator=w.g)*2-1
        if k=='all': return sw
        if k=='turn': return sw*(torch.arange(16,device=w.dev)==(t//15)%16)      # one joint after another, 2 s each
        if k=='limbs': return sw*(w.limb==((t//23)%w.nl)[:,None])      # one limb after another, 3 s each (knows its limbs)
        if k=='knows': return sw*w.part()      # told which limb is tied, and keeps still when the string is cut
        if k=='keep':      # knows its limbs; goes on with a limb while the bell answers, else takes the next; rests after a full fruitless round
            s.ear=.8*s.ear+.2*w.me; s.hold=s.hold+1; bad=(s.hold>18)&(s.ear<.25); s.quiet=torch.where(bad,s.quiet+1,torch.where(s.ear>=.25,torch.zeros_like(s.quiet),s.quiet)); s.at=torch.where(bad,(s.at+1)%w.nl,s.at); s.hold=torch.where(bad,torch.zeros_like(s.hold),s.hold); rest=(s.quiet>=2*w.nl)&(((t//230)%4)!=0); return sw*(w.limb==s.at[:,None])*(~rest)[:,None]
def run(kind,per=.9,size=1.,seed=7):
    w=Light(B,seed); w.start(); p=Player(w,kind,per,size); X=torch.zeros(6,device=w.dev)
    ph=torch.randint(0,15,(B,),device=w.dev)
    for t in range(N): w.mark((t+ph)%15==0); u=p.go(t); w.step(u,turn=t%8==0,ruler=True); ti=(w.tl>=0).float(); X+=torch.stack([(w.mine*ti).mean(),ti.mean(),((1-w.E)**2).mean(),w.E.mean(),w.go.mean(),(w.me*ti).mean()])
    a=X.tolist(); return a[0]/a[1],a[2]/N,a[3]/N,a[4]/N,a[5]/a[1],(a[0]-a[2])/N
if __name__=='__main__':
    t0=time.time(); print('player size period | own effect a look while tied, tiredness squared, strength left, effort, mobile | felt together')
    for k,ps in (('still',[(1,.9)]),('lot',[(1,.9),(.5,.9)]),('all',[(1,.9),(.5,.9),(.25,.9),(.1,.9)]),('limbs',[(1,.9),(.5,.9)]),('keep',[(1,.9),(.5,.9),(.25,.9)]),('knows',[(1,.6),(1,.9),(1,1.3),(.5,.9),(.5,1.3),(.25,.9),(.1,.9)])):
        for size,per in ps: r=run(k,per,size); print(f'{k:6s} {size:.2f} {per:.1f} | {r[0]:.3f} {r[1]:.3f} {r[2]:.2f} {r[3]:.3f} {r[4]:.2f} | {r[5]:+.3f}',flush=True)
    print('%.0f s'%(time.time()-t0))
