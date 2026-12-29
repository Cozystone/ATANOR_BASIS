"""A visit (12-30): I come to the child at home through its door only (words, calls, food), nothing in its brain is touched.  First I call as things stand after three days alone, then I say the names, then I call again, then the food moves about and I call once more.
python parent/visit.py"""
import json, random, time, urllib.request as U
random.seed(int(time.time())); T = ['red', 'blue', 'yellow']; G = lambda n=0: json.loads(U.urlopen(f'http://127.0.0.1:8786/state?since={n}', timeout=5).read())
def do(act, thing=None): U.urlopen(U.Request('http://127.0.0.1:8786/do', json.dumps({'who': 'claude', 'act': act, 'thing': thing}).encode(), {'Content-Type': 'application/json'}), timeout=5).read()
def calls(n, name):
    a = G()['next']; seq = [t for _ in range(n // 3) for t in random.sample(T, 3)]
    for t in seq: do('call', t); time.sleep(4)
    e = [x for x in G(a)['log'] if x['kind'] == 'call']; by = {t: [x['right'] for x in e if x['thing'] == t] for t in T}; went = {t: sum(x['went'] == t for x in e) for t in T + ['rest']}
    print(time.strftime('%H:%M:%S'), name, 'came to what was called', sum(x['right'] for x in e), 'of', len(e), {t: f'{sum(v)}/{len(v)}' for t, v in by.items()}, 'went to', went, flush=True)
s = G(); print(time.strftime('%F %H:%M:%S'), 'looks lived', s['looks'], 'food is', s['feeds'], 'belly', s['belly'], flush=True)
calls(24, 'as it is after three days alone |')
for _ in range(3):
    for t in random.sample(T, 3): do('name', t); time.sleep(3)
calls(24, 'after I said each name three times |')
for t in ['red', 'blue', 'yellow', 'red', 'blue', 'yellow']: do('feed', t); time.sleep(25)
calls(24, 'after the food had moved about |')
