"""the last part of the keeper's test on the COPY home (8798 only): HOLD, true calls by a visitor, HOLD taken away, a call without HOLD, STOP"""
import json, os, time, urllib.request, random
HERE = os.path.dirname(os.path.abspath(__file__)); U = 'http://127.0.0.1:8798'; T = ['red', 'blue', 'yellow']; H = os.path.join(HERE, 'HOLD')
def state(n=10 ** 9):
    with urllib.request.urlopen(U + f'/state?since={n}', timeout=3) as r: return json.loads(r.read())
def do(act, thing):
    with urllib.request.urlopen(urllib.request.Request(U + '/do', json.dumps({'who': 'claude', 'act': act, 'thing': thing}).encode(), {'Content-Type': 'application/json'}), timeout=3) as r: r.read()
moves = lambda: sum('"kind": "move"' in l for l in open(os.path.join(HERE, 'keeper_8798.jsonl'), encoding='utf-8'))
def visit(k):
    ok = 0
    for i in range(k):
        s = state(); n0 = s['next']; new = random.choice([t for t in T if t != s['feeds']]); do('feed', new); do('call', new); time.sleep(1.2); log = [x for x in state(n0)['log'] if x['kind'] == 'call' and x['thing'] == new]; ok += bool(log and log[0]['right'])
    return ok
open(H, 'w').close(); time.sleep(2.5); m0, n0 = moves(), state()['next']; time.sleep(8); m1, n1 = moves(), state()['next']; print('HOLD for 80 looks: moves by the keeper', m1 - m0, ', things noted at the door', n1 - n0)
print('a visitor under HOLD: called truly 20 times, went there at that very look', visit(20), ', moves by the keeper meanwhile', moves() - m1)
os.remove(H); m2 = moves(); s = state(); t0, L0, n0 = time.time(), s['looks'], s['next']
while time.time() - t0 < 40:
    f = [x for x in state(n0)['log'] if x['kind'] == 'feed']
    if f: break
    time.sleep(.05)
print('HOLD taken away: the next move of food comes after', state()['looks'] - L0, 'looks (never before 60 from the last word)')
print('a visitor without HOLD, calls every 12 looks: right', visit(10), 'of 10')
open(os.path.join(HERE, 'STOP'), 'w').close(); time.sleep(3); n1 = state()['next']; time.sleep(8); s = state(); print('STOP: things noted at the door in the next 80 looks', s['next'] - n1, '| food stays on', s['feeds'], '| belly', s['belly'], '| went', s['went'])
