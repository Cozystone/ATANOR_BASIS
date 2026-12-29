# twin_sum.py (ga, 12-30) : reads the T lines of cradle2 twins.  One childhood, three yesterdays (only one toy answered), one morning (all three answer).
import sys, collections; sys.stdout.reconfigure(encoding='utf-8'); R=[tuple(map(int,l.split()[1:])) for l in sys.stdin if l.startswith('T ')]; J=R[0][0]; births=sorted({r[1] for r in R}); by=collections.defaultdict(list); f={}; tal={}
for r in R:
    (j,b,y,s,m,first,near,far,looks,child,got)=r[:11]; by[s].append((b,y,m,first,near,far,looks)); f[(b,y,s,m)]=first; c=list(r[11:14]); c[y]+=got; tal[(b,y)]=max(range(3),key=lambda k:c[k])==y
G={(r[1],r[2]):(r[9],r[10]) for r in R}; print(f'J {J} births {len(births)} | answers in childhood {sum(g[0] for g in G.values())/len(G):.0f}, yesterday {sum(g[1] for g in G.values())/len(G):.0f} | a mindless tally (go to the kind that answered most so far): {sum(tal.values())/len(tal):.3f}')
for s,name in ((0,'whole'),(1,'yesterday wiped'),(2,'whole, colours moved round')):
    x=[r for r in by[s] if r[3]>=0]; hit=sum(r[3]==r[1] for r in x)/len(x); B=[]
    for b in births: z=[r for r in x if r[0]==b]; B.append(sum(r[3]==r[1] for r in z)/max(1,len(z)))
    fr=[r for r in x if r[5]==r[1]]; al=[(f[(b,0,s,m)],f[(b,1,s,m)],f[(b,2,s,m)]) for b in births for m in sorted({r[2] for r in by[s]})]; lk=sorted(r[6] for r in x)
    print(f'  {name:27s} first = yesterday\'s {hit:.3f} (lot .333) | births over a half {sum(v>.5 for v in B)} of {len(B)}, lowest {min(B):.2f} | when it hangs farthest {sum(r[3]==r[1] for r in fr)/max(1,len(fr)):.2f} | first = nearest {sum(r[3]==r[4] for r in x)/len(x):.2f} | three alike {sum(a==b==c for a,b,c in al)/len(al):.2f} | nothing touched {1-len(x)/len(by[s]):.2f} | looks to first, median {lk[len(lk)//2]}')
k=[(f[(b,y,0,m)],f[(b,y,2,m)]) for (b,y,s,m) in f if s==0]; k=[(a,c) for a,c in k if a>=0 and c>=0]; print(f'  colours moved round: same colour {sum(a==c for a,c in k)/len(k):.2f}, same place {sum(a==(c+1)%3 for a,c in k)/len(k):.2f} (lot .33 each)')
