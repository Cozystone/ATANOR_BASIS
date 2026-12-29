"""The trial home by its door only (a copy of the life, port 8841, FAST=1 or in real time): is the mouth of speech_mouth.py true at home?   python trytalk.py HOLDINGS [SECONDS_A_LOOK]
Every holding: the food is moved, she has forty looks to find it, then she is taken in arms with nobody handing over (twelve looks), then the program that hears hands over what the sound comes near to (twelve looks), then down.
Counts: calls a look in arms (belly under .4 / over .7) and within reach, the word understood by the page's ear, is it the food, what came of it; after a gift: is her own act 'kept still'."""
import json, sys, time, urllib.request as U
P, N, D = 'http://127.0.0.1:8841', int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else .02
def do(act, thing=None, on=None): r = U.Request(P + '/do', json.dumps(dict(who='claude', act=act, thing=thing, on=on)).encode(), {'Content-Type': 'application/json'}); return U.urlopen(r, timeout=5).read()
def state(since=0): return json.loads(U.urlopen(P + f'/state?since={since}', timeout=5).read())
def until(k):      # wait until k more looks were lived
    a = state()['looks']
    while state()['looks'] < a + k: time.sleep(D)
C = dict(arms=0, said=0, reach=0, saidreach=0, low=0, saidlow=0, full=0, saidfull=0, food=0, other=0, unknown=0, given=0, fed=0, first=0, firstfood=0); s = state(); print('looks', s['looks'], 'belly', s['belly'], 'six', s.get('six')); COL = ['red', 'blue', 'yellow']; done = -1
def watch(k, held):
    global done
    a = state()['looks']; first = True
    while True:
        s = state()
        if s['looks'] > done:      # (looks that went by between two questions are not counted)
            done = s['looks']; said = bool(s['calls'])
            if s['held']: C['arms'] += 1; C['said'] += said; C['low'] += s['belly'] < .4; C['saidlow'] += said and s['belly'] < .4; C['full'] += s['belly'] > .7; C['saidfull'] += said and s['belly'] > .7
            else: C['reach'] += 1; C['saidreach'] += said
            if said and s['held']:
                q = 'unknown' if s['calls'] == '?' else 'food' if COL[['moloo', 'keeto', 'bola'].index(s['calls'])] == s['feeds'] else 'other'; C[q] += 1
                if first: C['first'] += 1; C['firstfood'] += q == 'food'; first = False
        if s['looks'] >= a + k: return
        time.sleep(D)
for h in range(N):
    s = state(); do('feed', [c for c in COL if c != s['feeds']][h % 2]); watch(40, False); n0 = state()['next']; do('hold', on=True); watch(12, True); do('answer', on=True); watch(12, True); do('answer', on=False); do('hold', on=False); g = [e for e in state(n0)['log'] if e['kind'] == 'give']; C['given'] += len(g); C['fed'] += sum(e['fed'] for e in g)
r = lambda a, b: round(C[a] / max(C[b], 1), 2); s = state(); print(f"{N} holdings | calls a look in arms {r('said', 'arms')} (belly under .4 {r('saidlow', 'low')}, over .7 {r('saidfull', 'full')}), within reach {r('saidreach', 'reach')} | words in arms: the food {C['food']}, another {C['other']}, not understood {C['unknown']} | first word of a holding is the food {C['firstfood']} of {C['first']} | handed over by the program that hears {C['given']}, food {C['fed']} | six now {s.get('six')} | looks seen {C['arms'] + C['reach']}")
