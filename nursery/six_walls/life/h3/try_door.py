# comes to the door of a copy at 8798 in the middle of an outing, and looks whether it is at home at that very look; then opens the page only
import json, time, urllib.request as U; at = 'http://127.0.0.1:8798'; get = lambda n=0: json.loads(U.urlopen(f'{at}/state?since={n}', timeout=20).read()); do = lambda **q: U.urlopen(U.Request(at + '/do', json.dumps(q).encode(), {'Content-Type': 'application/json'}), timeout=20).read()
def outing(): 
    for _ in range(4000):
        s = get()
        if s.get('away'): return s
        time.sleep(.01)
    raise SystemExit('never went out')
for k in range(6):
    s = outing(); thing = ['red', 'blue', 'yellow'][k % 3]; do(who='claude', act='feed', thing=thing); do(who='claude', act='call', thing=thing); n = s['next']
    for _ in range(400):
        q = get(n); L = [x for x in q['log'] if x['kind'] in ('fetched home', 'call', 'feed')]
        if any(x['kind'] == 'call' for x in L): break
        time.sleep(.01)
    print(k, 'out in room', s['room'], 'at look', s['looks'], '| then', [(x['kind'], x.get('thing'), x.get('went'), x.get('right')) for x in L], '| away now', q['away'], 'looks', q['looks']); time.sleep(.5)
s = outing(); U.urlopen(at + '/', timeout=20).read(); time.sleep(.3); q = get(s['next']); print('page opened while out in', s['room'], '->', [x['kind'] for x in q['log']][:3], 'away now', q['away'])
for bad in ('{"act":"feed","thing":"green"}', '{"act":"nothing"}', '[1]', 'no json'):
    try: print(bad, U.urlopen(U.Request(at + '/do', bad.encode(), {'Content-Type': 'application/json'}), timeout=20).status)
    except Exception as x: print(bad, '->', x)
try: print(U.urlopen(U.Request(at + '/do', b'{"act":"feed","thing":"red"}', {'Content-Type': 'application/json', 'Origin': 'http://elsewhere.example'}), timeout=20).status)
except Exception as x: print('from another page ->', x)
time.sleep(1); q = get(); print('still living:', q['looks'], q['belly'], 'took', q['took'])
