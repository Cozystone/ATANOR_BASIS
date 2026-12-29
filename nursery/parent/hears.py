"""Does it not hear, or does it hear and see no reason to come?  (12-30)  At home a call moves no food, so coming tells little.  Here: how its leaning to each thing shifts at the very look at which a word is called, against the looks just before.  Door only.   python parent/hears.py N"""
import json, random, sys, time, urllib.request as U
random.seed(int(time.time())); T = ['red', 'blue', 'yellow']; G = lambda: json.loads(U.urlopen('http://127.0.0.1:8786/state?since=999999', timeout=5).read())
def do(act, thing=None): U.urlopen(U.Request('http://127.0.0.1:8786/do', json.dumps({'who': 'claude', 'act': act, 'thing': thing}).encode(), {'Content-Type': 'application/json'}), timeout=5).read()
def lean(s): return {**{c: s['lean'][s['order'].index(c)] for c in T}, 'rest': s['lean'][3]}
N = int(sys.argv[1]); rows = []
for t in [t for _ in range(N // 3) for t in random.sample(T, 3)]:
    b = G(); do('call', t); t0 = time.time(); hit = None
    while time.time() - t0 < 2.6:
        s = G()
        if s['call'] and s['looks'] != b['looks'] and s['said']: hit = s; break
        time.sleep(.12)
    if hit: rows.append((t, lean(b), lean(hit), hit['went'], hit['feeds'], hit['belly']))
    time.sleep(3)
print(time.strftime('%F %H:%M:%S'), 'calls caught', len(rows), 'of', N, '| food', rows[-1][4], 'belly', sorted(r[5] for r in rows)[len(rows) // 2])
for c in T:
    q = [r for r in rows if r[0] == c]; o = [r for r in rows if r[0] != c]; m = lambda x: sum(x) / max(len(x), 1)
    print(f'{c:7s} leaning to it when IT is called {m([r[2][c] for r in q]):.3f} | when another is called {m([r[2][c] for r in o]):.3f} | in the look before {m([r[1][c] for r in rows]):.3f} | went there {sum(r[3] == c for r in q)}/{len(q)}')
print('rest', f"called {sum(r[2]['rest'] for r in rows) / len(rows):.3f} before {sum(r[1]['rest'] for r in rows) / len(rows):.3f}")
