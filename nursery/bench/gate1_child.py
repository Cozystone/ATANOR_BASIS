"""Gate 1 with one brain: rooms A B C D G in the exam form, against the same brain with its memory wiped and the best score without the ability.   python bench/gate1_child.py SHEET LIVES FILE.."""
import sys; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, anyroom as Y; E,I=Y.E,Y.I; F=ARG[2:]; R='ABCDG'+'lz'; FL=dict(A=.61,B=.51,C=.34,D=0.,G=.5,l=.5,z=.5); OP=1901858568; n=int(ARG[1]); print('floors in the rooms',{k:I.FLOOR.get(k) for k in R})
with torch.no_grad():
    p=E.named(E.load(F)); go=lambda **k:{r:Y.lives(p,[(r,n)],OP,int(ARG[0]),True,**k)[r] for r in R}; a,w,f=go(floors=(.2,)),go(floors=(.2,),reset=True),go()
for m,x in enumerate(F):
    g={r:float(a[r][0][m])-max(float(w[r][0][m]),FL[r]) for r in R}; print(x[-13:-3],' '.join(f"| {r} {a[r][0][m]:.2f} wiped {w[r][0][m]:.2f} gap {g[r]:+.3f} alive {f[r][1][m]:.2f}" for r in R),'| gate 1',all(g[r]>=.15 for r in 'ABCDG'))
