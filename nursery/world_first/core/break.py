"""Try to break the core: take each line away, turn its constants, shove it, cut it."""
import torch, sys
from ring import *
B=128
def run(N,T0=20000,T=4000,**k):
    s=new(B,N,g0=k.pop('g0',1.),spark=k.pop('spark',1e-3))
    for t in range(T0): s=look(s,**k)
    return report(s,T,**k)[1],s
f=lambda q:f'level {q["level"]:.3f} ({q["lo"]:.3f}..{q["hi"]:.3f}) pinned {q["pinned"]:.3f} live {q["live"]:.2f} ({q["livemin"]:.2f}) again {q["again"]:.3f} wires {q["W"]:.2f}'
print('--- one line taken away (N=1,2,4,8)')
import ring
def notired(s,**k): s['r']=s['r']*0; s=look0(s,**k); s['r']=s['r']*0; return s
def nowire(s,**k): W=s['W']; s=look0(s,**k); s['W']=W; return s
look0=ring.look
for name,fn in (('whole',look0),('no tiredness',notired),('wires fixed at 0.8',nowire),('wires fixed at 1.2',nowire),('wires fixed at 3',nowire)):
    ring.look=fn; globals()['look']=fn
    for N in (1,2,4,8):
        g={'wires fixed at 0.8':.8,'wires fixed at 1.2':1.2,'wires fixed at 3':3.}.get(name,1.)
        try: q,s=run(N,T0=10000,g0=g); print(f'{name:20s} N {N}: {f(q)}',flush=True)
        except Exception as e: print(name,N,'broke:',str(e)[:80])
ring.look=look0; look=look0
print('--- its constants turned (N=4)')
for k in (dict(eps=.0003),dict(eps=.001),dict(eps=.003),dict(eps=.03),dict(eps=.1),dict(eps=.3),dict(e=.02),dict(e=.05),dict(e=.1),dict(e=.4),dict(e=.6),dict(e=.8),dict(tr=1.5),dict(tr=3.),dict(tr=30.),dict(tr=100.),dict(tr=1000.)):
    try: q,s=run(4,T0=40000 if k.get('eps',1)<.002 else 15000,**k); print(k,f(q),flush=True)
    except Exception as e: print(k,'broke:',str(e)[:80])
