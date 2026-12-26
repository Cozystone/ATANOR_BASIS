"""which rooms this brain never lived it already masters, by choosing and by knowing (C E S left alone)"""
import sys; F=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['tmp','fast9','.']; import foresee as Q
print(sorted(Q.I.WORLDS)); p=Q.E.named(Q.E.load(F))
for k in sorted(Q.I.WORLDS):
    if k in 'CESdtm': continue
    try: c,n=Q.read(p,k,1000,424243); print(k,'lived ' if k in Q.CHILD else 'UNLIVED','floor',Q.I.FLOOR.get(k),'| chooses',Q.f(c),'| knows',Q.f(n),flush=True)
    except Exception as x: print(k,'cannot be read:',type(x).__name__,str(x)[:90],flush=True)
