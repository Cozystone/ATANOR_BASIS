"""Over-ripening gauge. For every infant with a kept record and every room: has right on never-reared forms (hidden) fallen from its best, while right on reared forms (met) has not? Means of three exams, so one noisy exam does not count.   python overripe.py"""
import json,glob,os
rows=[];n=0;done=set()
for f in sorted(set(glob.glob('out/inf*.json')+glob.glob('out/keep/inf*.json'))):
    if os.path.basename(f) in done: continue
    done.add(os.path.basename(f))
    try: H=json.load(open(f))
    except Exception: continue
    if not isinstance(H,list) or len(H)<6 or 'met' not in H[-1] or 'hidden' not in H[-1]: continue
    for k in H[-1]['hidden']:
        h=[e['hidden'].get(k) for e in H]; m=[e['met'].get(k) for e in H]
        if None in h or None in m: continue
        n+=1; a=lambda v,i:sum(v[i-2:i+1])/3; I=range(2,len(h)); b=max(I,key=lambda i:a(h,i)); L=len(h)-1
        dh,dm=a(h,L)-a(h,b),a(m,L)-a(m,b)
        rows.append((os.path.basename(f)[3:-5],k,H[b]['u'],H[L]['u'],a(h,b),a(h,L),a(m,b),a(m,L),dh,dm))
R=[r for r in rows if r[8]<=-.05 and r[9]>=-.02]; F=[r for r in rows if r[8]<=-.05 and r[9]<-.02]
print('infant-room records',n,'| over-ripe (unseen fell .05+, familiar held)',len(R),'| both fell',len(F))
for r in sorted(R,key=lambda r:r[8])[:14]: print(f"{r[0]:32s} {r[1]} best at u{r[2]:<5d} now u{r[3]:<5d} unseen {r[4]:.2f}->{r[5]:.2f} familiar {r[6]:.2f}->{r[7]:.2f}")
from collections import Counter; print('over-ripe by room',Counter(r[1] for r in R)); print('both fell by room',Counter(r[1] for r in F))
