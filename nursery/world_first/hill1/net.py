"""One small net whose links change while it lives (blueprint v3, chapter 4).  In every layer what is active now is laid over the links as a pair (what it was, what came with it); how strongly it is laid on and how fast the old fades, the net itself sets each moment.  Units are a little sluggish, as nerve cells are: each keeps a fading trace of what it did in the last moments (half gone after .15 to 3 s), and what is laid over the links is made from the present and from this trace, so that what came a moment later can still be tied to what was done (eligibility traces; Klopf 1972, Sutton and Barto 1981, Bittner 2017).  No places, no copies, no count, no clock: the size is the same however long it lives, and what lies there blurs as more is laid over it.
Family: fast weights (Schmidhuber 1991, Schlag 2021), linear attention with gates (Yang 2023).  Lived one look at a time (step); reared on stretches of looks at once (forward), which gives the same numbers.
 lay    the links change
 still  the same net reared from the start with links that never change (a twin, never the child)
 gru    an ordinary recurrent net of about the same size (a ruler)
What it gives out: for every joint how far to move and how much to tremble, and what it foresees it will feel next.  Nothing else."""
import math,torch,torch.nn as nn,torch.nn.functional as F
DT=.132
def soft(x): return x/torch.sqrt(1+(x*x).mean(-1,keepdim=True))      # small things stay as they are, large things are held in
class Links(nn.Module):
    def __init__(s,h,heads,taus,trace=True):
        super().__init__(); s.n,s.d=heads,h//heads; s.ln=nn.LayerNorm(h); s.trace=trace; s.kqv=nn.Linear(h*(1+trace),3*h,bias=False); s.gate=nn.Linear(h*(1+trace),2*heads); s.slug=nn.Parameter(torch.logspace(math.log10(.15),math.log10(3),h)[torch.randperm(h)].log()); s.o=nn.Linear(h,h,bias=False); s.ln2=nn.LayerNorm(h); s.m=nn.Sequential(nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,h)); f=torch.exp(-math.log(2)*DT/torch.tensor(taus,dtype=torch.float32)); b=torch.sqrt(1-f*f).clamp(max=.98)
        with torch.no_grad(): s.gate.weight.mul_(.1); s.gate.bias.copy_(torch.cat([torch.log(f/(1-f)),torch.log(b/(1-b))])); s.o.weight.mul_(.5); s.m[2].weight.mul_(.5)
    def rho(s): return torch.exp(-math.log(2)*DT/s.slug.clamp(math.log(.1),math.log(3)).exp())
    def parts(s,y):
        k,q,v=[z.unflatten(-1,(s.n,s.d)) for z in s.kqv(y).chunk(3,-1)]; f,b=s.gate(y).chunk(2,-1); return F.normalize(k,dim=-1),F.normalize(q,dim=-1),v,F.logsigmoid(f),torch.sigmoid(b)
    def out(s,x,o): x=x+s.o(soft(o).flatten(-2)); return x+s.m(s.ln2(x))
    def step(s,x,S,hold=False,still=False):      # x: lives x h; S: lives x heads x d x (d links and one trace)
        y=s.ln(x); L,Y=S[...,:-1],S[...,-1]
        if s.trace: r=s.rho(); z=r*Y.flatten(1)+(1-r)*y; k,q,v,f,b=s.parts(torch.cat([y,2*z],-1)); Y=z.unflatten(1,(s.n,s.d))
        else: k,q,v,f,b=s.parts(y)
        if not(hold or still): L=torch.exp(f)[...,None,None]*L+(b[...,None]*v)[...,None]*k[...,None,:]
        return s.out(x,(L@q[...,None])[...,0]),S if hold else torch.cat([L,Y[...,None]],-1)
    def forward(s,x,S,still=False):      # x: lives x looks x h, all at once
        y=s.ln(x); L,Y=S[...,:-1],S[...,-1]; T=x.shape[1]
        if s.trace: r=s.rho(); i=torch.arange(T,device=x.device); g=(i[:,None]-i[None])[...,None]; K=torch.where(g>=0,(1-r)*r**g.clamp(min=0),0.); z=torch.einsum('tsh,bsh->bth',K,y)+r**(i[:,None]+1)*Y.flatten(1)[:,None]; k,q,v,f,b=s.parts(torch.cat([y,2*z],-1)); Y=z[:,-1].unflatten(1,(s.n,s.d))
        else: k,q,v,f,b=s.parts(y)
        if still: return s.out(x,(q.transpose(1,2)@L.mT).transpose(1,2)),torch.cat([L,Y[...,None]],-1)
        c=f.cumsum(1).transpose(1,2); W=torch.exp((c[...,:,None]-c[...,None,:]).clamp(max=0)).tril(); k,q,v=[z.transpose(1,2) for z in (k,q,v)]; b=b.transpose(1,2); o=((q@k.mT)*W*b[...,None,:])@v+torch.exp(c)[...,None]*(q@L.mT); e=torch.exp(c[...,-1:]-c)*b; L=torch.exp(c[...,-1])[...,None,None]*L+(v*e[...,None]).mT@k
        return s.out(x,o.transpose(1,2)),torch.cat([L,Y[...,None]],-1)
class Brain(nn.Module):
    def __init__(s,rule='lay',h=160,deep=3,heads=4,no=86,na=16,feel=70,low=.03,trace=1,ear=16):
        super().__init__(); s.rule,s.h,s.deep,s.heads,s.na,s.low=rule,h,deep,heads,na,math.log(low); s.inp=nn.Sequential(nn.Linear(no,h),nn.GELU(),nn.Linear(h,h)); taus=[torch.logspace(math.log10(.4),math.log10(120),heads).tolist() for _ in range(deep)]
        if rule in('lay','still'): s.t=nn.ModuleList(Links(h,heads,x,bool(trace)) for x in taus)
        else: s.t=nn.GRU(h,h,deep,batch_first=True)
        s.ln=nn.LayerNorm(h); s.move=nn.Linear(h,na); s.shake=nn.Linear(h,na); s.fore=nn.Sequential(nn.Linear(h+na,h),nn.GELU(),nn.Linear(h,feel+ear)); s.feel=feel
        with torch.no_grad(): s.move.weight.mul_(.05); s.move.bias.zero_(); s.shake.weight.mul_(.05); s.shake.bias.fill_(math.log(.4))
    def born(s,B,dev): return torch.zeros(B,s.deep,s.heads,s.h//s.heads,s.h//s.heads+1,device=dev) if s.rule!='gru' else torch.zeros(B,s.deep,s.h,device=dev)
    def acts(s,x): return torch.tanh(s.move(x)),s.shake(x).clamp(s.low,0.)      # how far (a posture), log of how much it trembles
    def step(s,o,S,hold=False):
        x=s.inp(o)
        if s.rule!='gru':
            R=[]
            for i,l in enumerate(s.t): x,Z=l.step(x,S[:,i],hold,s.rule=='still'); R.append(Z)
            S=torch.stack(R,1)
        else: y,Z=s.t(x[:,None],S.transpose(0,1).contiguous()); x=x+y[:,0]; S=S if hold else Z.transpose(0,1)
        x=s.ln(x); return x,*s.acts(x),S
    def forward(s,O,S):
        x=s.inp(O)
        if s.rule!='gru':
            R=[]
            for i,l in enumerate(s.t): x,Z=l(x,S[:,i],s.rule=='still'); R.append(Z)
            S=torch.stack(R,1)
        else: y,Z=s.t(x,S.transpose(0,1).contiguous()); x=x+y; S=Z.transpose(0,1)
        x=s.ln(x); return x,*s.acts(x),S
    def foresee(s,x,u): return s.fore(torch.cat([x,u],-1))[...,:s.feel]
    def both(s,x,u): z=s.fore(torch.cat([x,u],-1)); return z[...,:s.feel],z[...,s.feel:]      # what it foresees, and how far off it thinks it will be about the sound
if __name__=='__main__':
    torch.manual_seed(0)
    for rule in('lay','still','gru'):
        b=Brain(rule); print(rule,sum(p.numel() for p in b.parameters())); O=torch.randn(3,20,86); S0=b.born(3,'cpu'); x,m,l,S=b(O,S0); T=S0; R=[]
        for t in range(20): y,a,c,T=b.step(O[:,t],T); R.append(a)
        print(' same step by step and all at once:',(torch.stack(R,1)-m).abs().max().item(),(S-T).abs().max().item()); x2,m2,l2,S2=b(O[:,:9],S0); x3,m3,l3,S3=b(O[:,9:],S2); print(' and carried over a cut:',(torch.cat([m2,m3],1)-m).abs().max().item(),(S3-S).abs().max().item())
