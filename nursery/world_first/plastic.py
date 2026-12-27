"""A part that changes during life (12-28).  The child's connections stand still while it lives; only its state moves.  A simple learner given the very same life, through the child's own eye, beat it (.45 against .37; .53 when movements are carried through).  A person's connections change while living.
Here: from the look before and the look after, a small set of cells (phi, R of them) says what kind of change this was from where; the links from these cells to its own movements are made during the stay, by the plainest learning there is (least squares with a leak towards zero), from its own strokes only.  What is kept is two small tables (R x R and R x movements), never the past itself.  A new body begins with empty links.
What evolution would do, choosing the cells, is learnt over many lives: guess each stroke's movement from the strokes lived before it.
Given by the designer: the place of these cells, the rule by which their links change, a stroke of 16 looks.  No reward, no rule for any movement.
python plastic.py price CHILD LIVES_SEED STEPS NAME | exam NAME WANT_SEED..."""
import sys,time,pickle,torch,numpy as np,torch.nn as nn,torch.nn.functional as F; from strokes import Strokes; O='D:/ATANOR-experiments/world-first/out/'
class Links(nn.Module):
    def __init__(s,R=256,c=192):
        super().__init__(); s.inn=nn.Conv2d(576,c,1); s.pos=nn.Parameter(torch.randn(c,8,8)*.05); s.body=nn.ModuleList(nn.Sequential(nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,c,3,1,1),nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,c,3,1,1)) for _ in range(3)); s.out=nn.Sequential(nn.GELU(),nn.Conv2d(c,48,1),nn.Flatten(),nn.Linear(48*64,R)); s.leak=nn.Parameter(torch.tensor(0.)); s.sharp=nn.Parameter(torch.tensor(1.5)); s.R=R
    def phi(s,a,b):
        x=s.inn(torch.cat([a,b,(b-a)*2],1))+s.pos
        for l in s.body: x=x+l(x)
        return F.normalize(s.out(x).float(),dim=-1)*4
    def guess(s,P,J,Q,mask=None):
        """P: B n R strokes lived, J: B n their movements (0..4); Q: B q R -> B q 5"""
        B,n,R=P.shape; Y=F.one_hot(J,5).float()-.2; W=torch.ones(B,n,1,device=P.device) if mask is None else mask[...,None].float(); PW=P*W; one=torch.eye(R,device=P.device)*(s.leak.exp()+.02); T=torch.linalg.solve(PW.transpose(1,2)@P+one,PW.transpose(1,2)@Y); return Q@T*s.sharp.clamp(max=4).exp()
def eye(m,x):
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): x=x.cuda().float()/127.5-1; return m.eye.net[:9](torch.cat([x,x*0],3).permute(0,3,1,2)).float()
def child(nm): m=Strokes().cuda(); m.load_state_dict(torch.load(O+nm+'.pt',weights_only=True)); return m.eval().requires_grad_(False)
def strokes_of(D,lo,hi):      # stretches of one movement: (look before, last look, movement)
    r=[]; s=1
    while s<len(D):
        e=s
        while e+1<len(D) and D[e+1]==D[s] and e-s+1<hi: e+=1
        if e-s+1>=lo: r.append((s-1,e,D[s]))
        s=e+1
    return r
@torch.no_grad()
def exam(m,l,seed,tell=False):
    l.eval(); X=pickle.load(open(O+f'want_{seed}.pkl','rb')); R={k:[] for k in (15,30,60,999)}; by={}
    for E,A,D,five,BE,BA,nm in X:
        S=[q for q in strokes_of(D,4,16) if q[2] in five]; f=eye(m,torch.from_numpy(np.concatenate([E[[q[0] for q in S]],E[[q[1] for q in S]],E[-1:],BE[:,-1]]))); k=len(S)
        with torch.autocast('cuda',torch.bfloat16): P=l.phi(f[:k],f[k:2*k]); Q=l.phi(f[2*k:2*k+1].expand(5,-1,-1,-1),f[2*k+1:])
        J=torch.tensor([list(five).index(q[2]) for q in S],device='cuda')
        for n in R: r=(l.guess(P[None,-n:],J[None,-n:],Q[None])[0].argmax(1)==torch.arange(5,device='cuda')).float().mean().item(); R[n].append(r)
        by.setdefault(nm,[]).append(r)
    l.train(); return {k:round(float(np.mean(v)),3) for k,v in R.items()},{k:round(float(np.mean(v)),2) for k,v in sorted(by.items(),key=lambda z:-np.mean(z[1]))}
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.45); torch.manual_seed(0)
    if sys.argv[1]=='exam':
        c=torch.load(O+sys.argv[2]+'.pt'); l=Links().cuda(); l.load_state_dict(c['l']); m=child(c['child'])
        for s in sys.argv[3:]: print(s,*exam(m,l,s),flush=True)
        sys.exit()
    m=child(sys.argv[2]); z=np.load(O+f'lives_{sys.argv[3]}.npz'); Fr,J=torch.from_numpy(z['F']),torch.from_numpy(z['J']); W=z['W']; N=len(Fr); steps=int(sys.argv[4]); l=Links().cuda(); opt=torch.optim.AdamW(l.parameters(),3e-4,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(opt,6e-4,steps,pct_start=.1); t0=time.time(); av=[]; print('cells and links, weights that evolution chose: %.2f M'%(sum(p.numel() for p in l.parameters())/1e6),flush=True)
    for it in range(steps):
        i=torch.randint(N,(24,)); x=Fr[i]; j=J[i].cuda(); B,T=j.shape
        if it%2: x=x.flip(3)
        f=eye(m,x.flatten(0,1)).view(B,T+1,192,8,8); vis=((x[:,1:].int()-x[:,:-1].int()).abs().amax(-1)>40).flatten(2).sum(2).cuda()>=6
        with torch.autocast('cuda',torch.bfloat16): P=l.phi(f[:,:-1].flatten(0,1),f[:,1:].flatten(0,1)).view(B,T,-1)
        n=int(torch.randint(8,53,(1,))); g=l.guess(P[:,:n],j[:,:n],P[:,n:]); ok=vis[:,n:]; L=F.cross_entropy(g[ok],j[:,n:][ok]); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(l.parameters(),1.); opt.step(); sch.step(); av.append((L.item(),(g.argmax(2)==j[:,n:])[ok].float().mean().item()))
        if it%250==249: q=np.mean(av[-250:],0); print(f'{it+1} loss {q[0]:.3f} own strokes guessed {q[1]:.3f} leak {l.leak.exp().item():.2f} | {(it+1)/(time.time()-t0):.1f}/s',flush=True)
        if it%1000==999 or it==steps-1: print('   wanted moment, whole strokes, after 15 30 60 strokes:',*exam(m,l,7),flush=True); print('   restless life:',exam(m,l,6)[0],flush=True); torch.save(dict(l=l.state_dict(),child=sys.argv[2]),O+sys.argv[5]+'.pt')
