"""Claude's own way into the child's room.  python parent/meet.py            look only
python parent/meet.py feed:blue call:blue wait:4 swap ...      do these one after another in the child's own time, telling what it did"""
import sys, json, time, urllib.request as U
B = 'http://127.0.0.1:8786'; get = lambda n=0: json.loads(U.urlopen(f'{B}/state?since={n}', timeout=5).read())
def do(act, thing=None, **k): U.urlopen(U.Request(B + '/do', json.dumps({'who': 'claude', 'act': act, 'thing': thing, **k}).encode(), {'Content-Type': 'application/json'}), timeout=5).read()
def show(s): print(f"{s['at']} look {s['looks']} belly {s['belly']:.2f} | {(s['by'] + ': ' + s['said'] + ('!' if s['call'] else '')) if s['said'] else '...':18s} | goes for {s['went']:6s} {'ate' if s['ate'] else '':3s} | " + ' '.join(f'{c} {x:.2f}' for c, x in zip(s['order'] + ['rest'], s['lean'])), flush=True)
s = get(); show(s); n, last = s['next'], s['looks']
def beat(k=1):
    global last
    for _ in range(k):
        while True:
            q = get()
            if q['looks'] != last: last = q['looks']; show(q); break
            time.sleep(.1)
for c in sys.argv[1:]:
    act, _, x = c.partition(':')
    if act == 'wait': beat(int(x))
    elif act in ('feed', 'swap'): do(act, x or None); time.sleep(.05)
    elif act == 'habit': do('habit', on=x == 'on')
    else: do(act, x); beat(2 if act == 'call' else 1)
print('calls here so far:', [(e['who'], e['word'], '->', e['went'], 'right' if e['right'] else '') for e in get(n)['log'] if e['kind'] == 'call'])
