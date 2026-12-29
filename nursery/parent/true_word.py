"""True words only (12-30, asked for by the colleague of body and life).  In the rooms it grew up in a call meant: the food is now THIS.  At home I had called things that were not food, so the word was empty.  Here the food moves to another thing and at once its true name is called (half of the times it only moves, silently): does the word bring the child there at once?   Door only.   python parent/true_word.py N"""
import json, random, sys, time, urllib.request as U
random.seed(int(time.time())); T = ['red', 'blue', 'yellow']; G = lambda: json.loads(U.urlopen('http://127.0.0.1:8786/state?since=999999', timeout=5).read())
def do(act, thing=None): U.urlopen(U.Request('http://127.0.0.1:8786/do', json.dumps({'who': 'claude', 'act': act, 'thing': thing}).encode(), {'Content-Type': 'application/json'}), timeout=5).read()
N = int(sys.argv[1]); plan = [i % 2 == 0 for i in range(N)]; random.shuffle(plan); R = {True: [], False: []}; order = []
for word in plan:
    s = G(); x = random.choice([t for t in T if t != s['feeds']]); do('feed', x)
    if word: do('call', x)
    seen, first, found, k0 = set(), None, None, None; t0 = time.time()
    while time.time() - t0 < 9:
        s = G()
        if s['feeds'] == x and s['looks'] not in seen:
            seen.add(s['looks']); k0 = k0 or s['looks']
            if first is None: first = s['went']
            if s['went'] == x and found is None: found = s['looks'] - k0
        time.sleep(.1)
    R[word].append((x, first, found)); order.append((word, x, first, found))
print(time.strftime('%F %H:%M:%S'), 'food moved', N, 'times')
for w, nm in ((True, 'with its true name called'), (False, 'moved silently')):
    q = R[w]; print(f'{nm:28s} went there at that very look {sum(f == x for x, f, _ in q)}/{len(q)} | looks until it found it: {sorted(99 if d is None else d for *_, d in q)}', {t: f'{sum(f == x for x, f, _ in q if x == t)}/{sum(x == t for x, *_ in q)}' for t in T})
