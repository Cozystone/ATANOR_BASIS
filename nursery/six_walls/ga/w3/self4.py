# self3.py (ga, 12-30) : reads the S lines of cradle2 self.   Twins of one birth, one body, one brain, one world ; only their own dice differ.
import sys, collections, math; sys.stdout.reconfigure(encoding='utf-8'); R=[tuple(map(int,l.split()[1:])) for l in sys.stdin if l.startswith('S ')]; J=R[0][0]; N=(len(R[0])-6)//3; cop=sorted({r[2] for r in R}); days=sorted({r[3] for r in R}); L=days[-1]; C=len(cop)
X=collections.defaultdict(lambda:[[0]*N,[0]*N]); G={}
for r in R:
    b,c,d,s,h=r[1:6]; a,u,g=r[6:6+N],r[6+N:6+2*N],r[6+2*N:]
    for key in ((b,c,d,s,'all'),(b,c,d,s,h)):
        for k in range(N): X[key][0][k]+=a[k]; X[key][1][k]+=u[k]
    if s==0 and h==0: G[(b,c,d)]=g
P={k:[a/u if u else 0 for a,u in zip(*v)] for k,v in X.items()}; births=sorted({r[1] for r in R}); births=[b for b in births if all((b,c,L,2,1) in P for c in cop)]
def cen(get):
    o={}
    for b in births:
        v={c:get(b,c) for c in cop}; m=[sum(v[c][k] for c in cop)/C for k in range(N)]
        for c in cop: o[(b,c)]=[v[c][k]-m[k] for k in range(N)]
    return o
def corr(A,B,only=None):
    ks=[k for k in A if only is None or k[0]==only]; n=sum(x*y for k in ks for x,y in zip(A[k],B[k])); u=sum(x*x for k in ks for x in A[k]); v=sum(y*y for k in ks for y in B[k]); return n/math.sqrt(u*v) if u*v>0 else 0
pick=lambda d,s,h='all': cen(lambda b,c: P[(b,c,d,s,h)]); share=lambda d: cen(lambda b,c: [x/max(1,sum(G[(b,c,d)])) for x in G[(b,c,d)]]); D={d:pick(d,0) for d in days}; av=lambda v: sum(v)/len(v); sp=lambda A: math.sqrt(sum(x*x for v in A.values() for x in v)/len(births)/C)
print(f'J {J} kinds {N} births {len(births)} copies {C} | answers a day', ' '.join(f'{sum(sum(G[(b,c,d)]) for b in births for c in cop)/len(births)/C:.0f}' for d in days[1:]))
rel=[]; 
for d in days[1:]: r=corr(pick(d,0,0),pick(d,0,1)); rel.append(2*r/(1+r) if r>-1 else 0)
print('  how far apart the twins are, day by day:', ' '.join(f'{sp(D[d]):.2f}' for d in days), '| of that, not chance of measuring:', ' '.join(f'{x:.2f}' for x in rel))
kept=[corr(D[d],D[d+1]) for d in days[1:-1]]; pb=[av([corr(D[d],D[d+1],b) for d in days[1:-1]]) for b in births]
print('  A kept from one morning to the next:', ' '.join(f'{x:.2f}' for x in kept), f'| mean {av(kept):.2f} | births over 0: {sum(x>0 for x in pb)} of {len(pb)} | day 1 to {L}: {corr(D[1],D[L]):.2f}')
own=[corr(D[d],share(d)) for d in days[1:]]; print('  B foretold by what it itself played with the day before:', ' '.join(f'{x:.2f}' for x in own), f'| mean {av(own):.2f}')
W=pick(L,1); T=pick(L,2); nx=cen(lambda b,c: P[(b,cop[(cop.index(c)+1)%C],L,0,'all')]); print(f'  C toys wiped on the last evening: against itself {corr(D[L],W):.2f} (spread {sp(W):.2f})\n  D with the next twin\'s knowledge of toys: like that twin {corr(T,nx):.2f}, like itself {corr(T,D[L]):.2f} (two different twins, untouched: {corr(nx,D[L]):.2f})')
if any(k[3]==3 for k in P): Q=pick(L,3); print(f'  E with the next twin\'s knowledge of its body, its own of toys: like that twin {corr(Q,nx):.2f}, like itself {corr(Q,D[L]):.2f}')
fav=lambda b,c,d: max(range(N),key=lambda k:P[(b,c,d,0,'all')][k]); a=[fav(b,c,d)==fav(b,c,d+1) for b in births for c in cop for d in days[1:-1]]; o=[fav(b,c,d)==fav(b,e,d+1) for b in births for c in cop for e in cop if e!=c for d in days[1:-1]]
print(f'  its favourite is its favourite again the next morning {av(a):.2f} ; it is the favourite of another twin the next morning {av(o):.2f}')
