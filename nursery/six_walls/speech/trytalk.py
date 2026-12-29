"""Try the trial home by its door only (a copy of the life, port 8841): move the food, let her find it, cover it, take her in arms, listen."""
import json, sys, time, urllib.request as U
P = 'http://127.0.0.1:8841'
def do(act, thing=None, on=None): r = U.Request(P + '/do', json.dumps(dict(who='claude', act=act, thing=thing, on=on)).encode(), {'Content-Type': 'application/json'}); return U.urlopen(r, timeout=5).read()[:200]
def state(since=0): return json.loads(U.urlopen(P + f'/state?since={since}', timeout=5).read())
s = state(); nx = s['next']; feed = sys.argv[1]; hide = sys.argv[2] == 'cover'
do('feed', feed); time.sleep(32); s = state(nx); print('before arms: went', s['went'], 'ate', s['ate'], 'feeds', s['feeds'], 'belly', s['belly'])
if hide: do('cover', feed)
do('hold', on=True); t0 = time.time(); seen = set()
while time.time() - t0 < 26:
    s = state(nx)
    for e in s['log']:
        if e['kind'] in ('says', 'give', 'cover', 'hold') and e['n'] not in seen: seen.add(e['n']); print(f"{time.time() - t0:5.1f}s", {k: v for k, v in e.items() if k not in ('n', 'at')}, 'pictured' if s['pictured'] else '', 'belly', s['belly'], flush=True)
    time.sleep(.5)
do('give', feed); time.sleep(3); s = state(nx); print('after giving', feed, ': ate', s['ate'], 'belly', s['belly'], [(e['kind'], e.get('fed')) for e in s['log'] if e['kind'] == 'give']); do('hold', on=False)
if hide: do('cover', feed)
