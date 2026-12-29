# dead_sum.py (ga, 12-30) : reads the D lines of cradle6 dead
import sys; sys.stdout.reconfigure(encoding='utf-8'); R=[tuple(map(int,l.split()[1:])) for l in sys.stdin if l.startswith('D ')]; V=sorted({r[3] for r in R}); n=len({r[1] for r in R}); print(f'  births {n} | its favourite was gone to first in {sum(r[7] for r in R)/len(R)/48:.2f} of the evening rooms')
for br,nm in ((0,'the favourite answers on'),(1,'the favourite is dead')):
    f=lambda v: [r for r in R if r[2]==br and r[3]==v]; print(f'  {nm:26s} its hand comes to the favourite first, room by room:', ' '.join(f'{sum(r[5]==r[4] for r in f(v))/max(1,sum(r[5]>=0 for r in f(v))):.2f}' for v in V), '| answers from the two others a room:', ' '.join(f'{sum(r[6] for r in f(v))/n:.1f}' for v in V))
