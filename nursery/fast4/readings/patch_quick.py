# 12-25 07:05: part of the childhood is lived at four looks a second for the whole 64 seconds (256 looks).  Lives of 64 uneven looks never showed an infant what it costs to forget a little at every look
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
patch('rear.py', [
 ("def shares(j):\n", "QUICK, Q_LOOKS = int(S.get('quick', 0)), 256      # quick=4 in the first line: every fourth update the infants live a quarter as many lives, but at four looks a second for the whole 64 seconds\ndef shares(j, n=n):\n"),
 ("q[j['rooms'][0]] += n - sum(q.values()); return q", "q[j['rooms'][0]] += n - sum(q.values()); return q\ndef quick_rooms(): return rooms([shares(j, n * 64 // Q_LOOKS) for j in JOBS]) if QUICK else None"),
 ("plan = [shares(j) for j in JOBS]; kinds = rooms(plan); t0 = time.time()", "plan = [shares(j) for j in JOBS]; kinds, kindsQ = rooms(plan), quick_rooms(); t0 = time.time()"),
 ("plan = [shares(j) for j in JOBS]; kinds = rooms(plan)\n", "plan = [shares(j) for j in JOBS]; kinds, kindsQ = rooms(plan), quick_rooms()\n"),
 ("Z = live(th, kinds, (dice * 1000003 + u) & 0x7fffffff, harm=harm, hunger=hunger, opts=opts, form=now, con=CON, uneven=UNEVEN, gap=0., runs=RUNS_);", "swift = QUICK and u % QUICK == 0; Z = live(th, kindsQ if swift else kinds, (dice * 1000003 + u) & 0x7fffffff, harm=harm, hunger=hunger, opts=opts, form=now, con=CON, **(dict(gap=.25, span=64., T=Q_LOOKS) if swift else dict(uneven=UNEVEN, gap=0., runs=RUNS_)));"),
])
patch('t26.py', [
 ("rooms([{k: 7 for k in KINDS}] * M), 9, opts=opts, **(dict(", "rooms([{k: 3 if os.environ.get('QUICK') else 7 for k in KINDS}] * M), 9, opts=opts, **(dict(gap=.25, span=64., T=256) if os.environ.get('QUICK') else dict("),
])
