"""What goes wrong in the workshop field: of the tries with a full hand, how many repeat a pair (thing held, thing shut) that already failed in this life, how many come at the very next look, and how often a pair that worked is used again.   python bench/craftwhy.py LIVES FILE.."""
import sys,os; ARG=sys.argv[1:]; sys.path[:0]=[os.environ.get('NETDIR','fast9'),'.']; sys.argv=['x','-']
import torch, anyroom as Y, roomE_craft as R
E,DEV=Y.E,Y.DEV; n,F=int(ARG[0]),ARG[1:]; M=len(F); R.Wc.few=4; R.Wc.deep=0.; O=[]
class P(R.Wc):
    def start(s):
        super().start(); s.bad_=torch.zeros(s.n,R.KIND,R.KIND,dtype=torch.bool,device=DEV); s.good_=s.bad_.clone(); s.now=torch.full((s.n,),-9,device=DEV); s.c={k:torch.zeros(s.n,device=DEV) for k in ('tries','first','again_failed','at_once','worked_before','chance_known','used_known','hungry_tries','swap_after_fail','fails')}; O.append(s); s.lastfail=torch.zeros(s.n,dtype=torch.bool,device=DEV)
    def step(s,a):
        i=s.i; go=(a<3)&s.alive; c=a.clamp(max=2); k=s.kind[i,c]; h=s.hand; t=go&(k>=10)&(h>0); ok=t&s.opens[i,c]; fail=t&~ok; q=s.c; b=s.bad_[i,h,k]; g=s.good_[i,h,k]
        loose=go&(k>=5)&(k<=9); q['swap_after_fail']+=(s.lastfail&loose).float(); q['fails']+=fail.float()
        q['tries']+=t.float(); q['first']+=(t&~b&~g).float(); q['again_failed']+=(t&b).float(); q['at_once']+=(t&b&(s.now==s.t-1)).float(); q['worked_before']+=(t&g).float(); q['hungry_tries']+=(t&(s.store<.5)).float()
        s.bad_[i[fail],h[fail],k[fail]]=True; s.good_[i[ok],h[ok],k[ok]]=True; s.now=torch.where(fail,torch.full_like(s.now,s.t),s.now); s.lastfail=fail; return super().step(a)
Y.I.WORLDS['+']=P
for fl in (0.,.2):
    O.clear()
    with torch.no_grad(): Y.lives(E.named(E.load(F)),[('+',n)],1901858568,777102,True,floors=(fl,),T=256)
    q={k:v.view(M,n).sum(1) for k,v in O[0].c.items()}
    for m in range(M): T=max(1.,float(q['tries'][m])); print('kept fed' if fl else 'starving',F[m].split('/')[-1][:10],F[m][-13:-3],'tries a life %.1f'%(T/n),*(f"| {k} {float(q[k][m])/T:.2f}" for k in ('first','again_failed','at_once','worked_before','hungry_tries')),'| swaps right after a failure %.2f'%(float(q['swap_after_fail'][m])/max(1.,float(q['fails'][m]))),flush=True)
