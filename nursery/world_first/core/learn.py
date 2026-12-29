"""Can the core learn while it runs?  The world hums a rhythm at it for a while, then falls silent.  Does the core go on with that rhythm by itself, at
its own level, and for how long?
   p = tanh(W x)            what it would do by itself        y = tanh(W x + V s)     what it does with the world pushing
   level   : W,V <- W,V + eps (e I - y y') W,V                turning : W <- W + eta (y p' - p y') W
Rivals: same without turning; the ordinary way of learning (delta rule: W += eta (y-p) x') without the level keeping, and with each cell's level kept;
plain Hebb with each cell's level kept."""
import torch, math, sys
from core import dev,F,DT
def new(B,N,M,seed=0,w=.2,v=1.):
    g=torch.Generator(dev).manual_seed(seed); r=lambda *n:torch.randn(*n,generator=g,device=dev,dtype=F)
    return dict(x=.3*r(B,N),W=torch.eye(N,device=dev,dtype=F)+w*r(B,N,N),V=v*r(B,N,M),g=g)
def look(c,s,way,eta,e=.25,eps=.01,spark=1e-6):
    x,W,V=c['x'],c['W'],c['V']; r=lambda *n:torch.randn(*n,generator=c['g'],device=dev,dtype=F)
    a=torch.einsum('bij,bj->bi',W,x); p=torch.tanh(a); y=p if s is None else torch.tanh(a+torch.einsum('bij,bj->bi',V,s)); y=y+spark*r(*y.shape)
    mul=lambda u,v,A:u[:,:,None]*torch.einsum('bi,bij->bj',v,A)[:,None,:]
    if way in ('turn','still'):
        D=eps*(e*W-mul(y,y,W)); 
        if way=='turn' and s is not None: D=D+eta*(mul(y,p,W)-mul(p,y,W))
        c['V']=V+eps*(e*V-mul(y,y,V))
    else:
        D=0*W
        if s is not None: D=D+eta*((y-p)[:,:,None]*x[:,None,:] if way in ('delta','delta+cell') else y[:,:,None]*x[:,None,:])
        if way in ('delta+cell','hebb+cell'): q=eps*(e-y*y)[:,:,None]; D=D+q*W; c['V']=V+q*V
    c['W']=W+D+spark*r(*W.shape); c['x']=y; return c
def period(X):  # the strongest rhythm over all cells, in looks (fine: zero padding + parabola)
    B,T,N=X.shape; w=torch.hann_window(T,device=dev,dtype=F)[None,:,None]; n=8*T
    P=(torch.fft.rfft((X-X.mean(1,keepdim=True))*w,n=n,dim=1).abs()**2).sum(2); P[:, :8]=0; k=P[:,1:-1].argmax(1)+1; i=torch.arange(B,device=dev)
    a,b,c=(P[i,k-1]+1e-300).log(),(P[i,k]+1e-300).log(),(P[i,k+1]+1e-300).log(); d=.5*(a-c)/(a-2*b+c); return n/(k+d)
if __name__=='__main__':
    B=256; LISTEN=int(sys.argv[1]) if len(sys.argv)>1 else 3000
    g=torch.Generator(dev).manual_seed(9); P=torch.exp(torch.empty(B,device=dev,dtype=F).uniform_(math.log(6),math.log(60),generator=g)); f0=torch.rand(B,generator=g,device=dev,dtype=F)*6.283
    hum=lambda t:torch.stack([torch.cos(2*math.pi*t/P+f0),torch.sin(2*math.pi*t/P+f0)],1)
    print(f'{B} cores, each hears one rhythm of its own (a turn every 0.8 to 8 s) for {LISTEN*DT/60:.1f} min, then silence')
    for N in (2,4,8):
        for way,eta in (('still',0.),('turn',.003),('turn',.01),('turn',.03),('turn',.1),('delta',.01),('delta',.1),('delta+cell',.01),('delta+cell',.1),('hebb+cell',.01),('hebb+cell',.1)):
            c=new(B,N,2)
            for t in range(-3000,0): c=look(c,None,way if way in('turn','still') else 'delta+cell',0.)
            m=[]
            for t in range(LISTEN): c=look(c,hum(t),way,eta); m.append((c['x']**2).mean(1))
            m=torch.stack(m)[-1000:].mean(0); out=[]
            for skip in (0,4000,20000):
                for t in range(skip): c=look(c,None,way,eta)
                X=[]
                for t in range(1000): c=look(c,None,way,eta); X.append(c['x'])
                X=torch.stack(X,1); q=period(torch.nan_to_num(X)); ok=((q/P).log().abs()<.03); L=(X**2).mean((1,2)); out.append(f'{ok.double().mean():.0%} on the rhythm (level {L.median():.3f}, {L.min():.3f}..{L.max():.3f})')
            print(f'N {N} {way:10s} eta {eta:<5g}| while hearing: level {m.median():.3f} | after silence: at once {out[0]} | 9 min on {out[1]} | an hour on {out[2]}',flush=True)
