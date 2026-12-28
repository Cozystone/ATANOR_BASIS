"""Auditor H's fuller hand-written page beside the four births, on the exam already read (12-28).  No line."""
import pickle,numpy as np,longbrain as L
from longexam import share,over
H='D:/claude-tmp/claude/s/395610002517/scratchpad/audit_h/rival_'
K=pickle.load(open(L.O+'longexam_exam41.pkl','rb'))
for e in('exam41','exam413'):
    B,D,C=L.load((e,)); P=np.load(H+e+'.npz')['P']; w=[(b[:200].tobytes(),d[:200].tobytes()) for b,d in zip(B,D)]
    if e=='exam41': first={k:i for i,k in enumerate(w)}
    else: o=np.argsort([first[k] for k in w]); B,D,C,P=B[o],D[o],C[o],P[o]
    s=B[:,7::8,32:].astype(float).sum(2); Y=s[:,1:]-s[:,:-1]; print('\n'+e)
    for i,(p,m) in enumerate(zip(L.PH,L.spans(C))):
        h=share(P,Y,m); print(f'{p[0]:33s} H {1-h.mean():.3f}  '+'  '.join(f'{1-K[e][f"keeps {b}",i].mean():.3f} ({over(K[e][f"keeps {b}",i],h)[0]:+.3f}, {over(K[e][f"keeps {b}",i],h)[1]:+.1f})' for b in(11,12,13,14)))
