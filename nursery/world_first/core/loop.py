"""The small loop with content: N cells; what they do writes the links, and the links make what they do next.  No input at all.
   x <- tanh( G * (W x)/|W| - b r )     each cell answers what the links bring it, minus its own tiredness
   r <- r + (x - r)/tr                  tiredness
   ln G <- ln G + eps (e - x^2)         each cell keeps its own long-run liveliness
   W <- W + (x_now x_before^T - W)/tw   what followed what is written over the links (fading, overlaid; no slots, no counts)
Many copies at once on the card, to look at sizes and constants."""
import torch, math, sys
dev='cuda' if torch.cuda.is_available() else 'cpu'
def new(B,N,seed=0,spark=1e-3,dtype=torch.float32):
    g=torch.Generator(dev).manual_seed(seed); f=lambda *s:torch.randn(*s,generator=g,device=dev,dtype=dtype)
    return dict(x=spark*f(B,N),r=torch.zeros(B,N,device=dev,dtype=dtype),l=torch.zeros(B,N,device=dev,dtype=dtype),W=f(B,N,N)*1e-3)
def look(s,b=1.,tr=10.,eps=.01,e=.25,tw=50.,push=None,al=1.,off=(),shift=0.):
    x,r,l,W=s['x'],s['r'],s['l'],s['W']
    n=W.norm(dim=2,keepdim=True)+1e-20
    d=torch.exp(l)*((W/n)@x[:,:,None])[:,:,0]-(0. if 'tired' in off else b)*r
    if push is not None: d=d+push
    y=x+al*(torch.tanh(d)-x)
    s['r']=r+(x-r)/tr
    if 'gain' not in off: s['l']=l+eps*(e-x*x)
    if 'write' not in off: s['W']=W+(y[:,:,None]*x[:,None,:]-W)/tw
    s['x']=y; return s
def lyap(s,T,**k):  # how much a tiny difference grows in one look: 1 = each deed brings about exactly one deed
    a={i:v.clone() for i,v in s.items()}; d0=1e-4; c={i:v.clone() for i,v in s.items()}; c['x']=c['x']+d0*torch.nn.functional.normalize(torch.randn_like(c['x']),dim=1)
    L=0.; names=('x','r','l','W')
    for t in range(T):
        a=look(a,**k); c=look(c,**k)
        d=sum(((c[i]-a[i])**2).flatten(1).sum(1) for i in names).sqrt().clamp_min(1e-12)
        q=(d0/d); L=L+torch.log(1/q)
        for i in names: c[i]=a[i]+(c[i]-a[i])*q.view(-1,*[1]*(a[i].dim()-1))
    return torch.exp(L/T)
if __name__=='__main__':
    B=256
    print('N | mean square, least and most over 200-look stretches | cells pinned | gain | patterns: likeness to itself 200..400 looks ago (best shift) | rank | multiplies by')
    for kw in (dict(),dict(tw=10.),dict(tw=300.),dict(tr=30.),dict(b=2.),dict(e=.1),dict(e=.5),dict(eps=.05)):
        print(kw)
        for N in (1,2,3,4,8,16,32):
            s=new(B,N,dtype=torch.float64)
            for t in range(6000): s=look(s,**kw)
            R=[]
            for t in range(2000): s=look(s,**kw); R.append(s['x'])
            X=torch.stack(R,1)                                      # copies, looks, cells
            m=(X**2).mean(2).view(B,10,200).mean(2)
            Z=X/X.norm(dim=2,keepdim=True).clamp_min(1e-12); a=Z[:,-60:]
            best=torch.stack([(a*Z[:,-60-k:-k]).sum(2).mean(1) for k in range(200,400)],1).max(1)[0]
            C=torch.linalg.svdvals(X[:, -500:]); C=(C**2)/(C**2).sum(1,keepdim=True); rank=1/(C**2).sum(1)
            ly=lyap(s,500,**kw)
            print(f'{N:3d} | {m.mean():.3f} {m.min():.3f} {m.max():.3f} | {(X.abs()>.95).double().mean():.3f} | {torch.exp(s["l"]).mean():.2f} | {best.mean():.3f} (least {best.min():.3f}) | {rank.mean():.2f} | {ly.mean():.4f} ({ly.min():.4f}..{ly.max():.4f})',flush=True)
