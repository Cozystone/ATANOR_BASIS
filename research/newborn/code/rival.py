"""The small rival (maker's find of 12-30 23:38, put beside every sight number by na): a tiny net, five small layers shared by all places, simply handed the last two looks, both read again at the asked place, and how long the while is.  It lives inside a run, is taught by the very same questions of the very same hours, and hands nothing to the child: a ruler.  A brain that does not see further than this has not used its size."""
import copy, torch, torch.nn as nn, torch.nn.functional as F
from brain import restage, AHEAD
pic=lambda z:z.view(-1,5,4,4,3,4,4).permute(0,1,4,2,5,3,6).reshape(-1,5,3,16,16)
class Net(nn.Module):
    def __init__(s,W=96):
        super().__init__(); c=lambda a,b:nn.Conv2d(a,b,3,padding=1); s.i=c(6,W); s.b=nn.ModuleList(nn.Sequential(nn.GroupNorm(1,W),c(W,2*W),nn.GELU(),c(2*W,W)) for _ in range(5)); s.o=c(W,3); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias); s.pos=nn.Parameter(torch.zeros(5,W,16,16)); s.ring=nn.Parameter(torch.zeros(5,W,1,1)); s.when=nn.Parameter(torch.zeros(len(AHEAD),W,1,1)); s.keep=nn.Parameter(torch.ones(len(AHEAD),5,1,1,1)); s.usual=nn.Parameter(torch.full((5,3,16,16),.3))
    def forward(s,b,p,j):      # looks 0..1
        n=len(b); z=torch.cat([b,b-p],2).flatten(0,1)*2; h=s.i(z)+(s.ring+s.pos).repeat(n,1,1,1)+s.when[j].repeat_interleave(5,0)
        for q in s.b: h=h+q(h)
        return s.usual+(b-s.usual)*s.keep[j]+s.o(h).float().view(n,5,3,16,16)
class Rival:
    def __init__(s,dev,seed=0):
        with torch.random.fork_rng(devices=[dev] if dev!='cpu' else []): torch.manual_seed(seed); s.m=Net().to(dev)      # the child's own dice are not touched
        s.slow=copy.deepcopy(s.m).requires_grad_(False); s.opt=torch.optim.AdamW(s.m.parameters(),lr=2e-3,weight_decay=.01); s.u=0; s.dev=dev; s.dice=torch.Generator().manual_seed(seed)
    @staticmethod
    def two(x,g,c,last,t,q):
        """what it is handed: the look at t and the one before, both read again at q.  last: the last look of the stretch before (x, g) or None"""
        b=restage(x[:,t,:,:48],g[:,t],q)
        if t==0 and last is None: return b,b
        xp,gp=(x[:,t-1,:,:48],g[:,t-1]) if t else last; p=restage(xp,gp,q); return b,torch.where(c[:,t,None,None],b,p)
    def learn(s,b,p,y,j,w,left):      # left: what the mindless answer leaves open, ring by while (5, K), in (2 x)^2
        i=w.nonzero()[:,0]
        if len(i)<8: return
        i=i[torch.randperm(len(i),generator=s.dice)[:512].to(i.device)]; [z.update(lr=2e-3*min(1,(s.u+1)/50)) for z in s.opt.param_groups]; s.opt.zero_grad(set_to_none=True)      # 512 of a push's questions, 256 at a time: about a twentieth of the card
        for h in i.split(256):
            with torch.enable_grad():
                with torch.autocast('cuda',torch.bfloat16,enabled=s.dev!='cpu'): o=s.m(pic(b[h]),pic(p[h]),j[h])
                l=(4*((o.float()-pic(y[h]))**2).mean((2,3,4))/left.t()[j[h]]).mean()*len(h)/len(i)
            l.backward()
        nn.utils.clip_grad_norm_(s.m.parameters(),1.); s.opt.step(); s.u+=1
        with torch.no_grad(): torch._foreach_lerp_(list(s.slow.parameters()),list(s.m.parameters()),.02 if s.u>100 else .2)
    @torch.no_grad()
    def says(s,b,p,j): o=s.slow(pic(b),pic(p),torch.full((len(b),),j,device=b.device)).float(); return o.unfold(3,4,4).unfold(4,4,4).permute(0,1,3,4,2,5,6).reshape(len(b),80,48)
    def state(s): return dict(m=s.m.state_dict(),slow=s.slow.state_dict(),opt=s.opt.state_dict(),u=s.u)
    def load(s,o): s.m.load_state_dict(o['m']); s.slow.load_state_dict(o['slow']); s.opt.load_state_dict(o['opt']); s.u=o['u']
