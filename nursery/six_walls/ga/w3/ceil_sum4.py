# ceil_sum4.py (ga, 12-30) : reads the C lines of cradle4 ceiling, any set of lives.   own (chooses what it likes) , lot (strokes by lot) , posture (postures by lot) , other (another baby's own commands) , place (imagines and goes like own, to places by lot) , toylot (the same, to one of the three hanging toys, by lot) , even (led by somebody who knows this body)
import sys, collections; sys.stdout.reconfigure(encoding='utf-8'); D=collections.defaultdict(dict); want=[int(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 else None
for l in sys.stdin:
    a=l.split()
    if a and a[0]=='C': D[(int(a[1]),int(a[4]))].setdefault(int(a[2]),{})[a[3]]=[float(x) for x in a[5:]]
for (J,t),B in sorted(D.items()):
    N=[k for k in ('own','lot','posture','other','place','toylot','even') if any(k in v for v in B.values())]; B={k:v for k,v in B.items() if len(v)==len(N)}; n=len(B)
    if not n or (want and t not in want): continue
    m=lambda k,i: sum(v[k][i] for v in B.values())/n; win=lambda k,i=0,o='own': sum(v[o][i]<v[k][i] for v in B.values()); P=lambda i,f: ' '.join(f'{k} {m(k,i):{f}}' for k in N)
    print(f'J {J:2d} looks {t:5d} n {n} | hand there, eyes shut: {P(0,".3f")} | own better than', ' '.join(f'{k} {win(k)}' for k in N if k not in ('own','even')), f'| twice {P(1,".2f")} | answers {P(2,".0f")}')
