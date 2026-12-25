"""The lines of the first official run in the world of lands (gate 5, second half), written before its infants were born (E31, 12-25).
   python fast5/judge/verdict5.py DIR_700 DIR_800      each folder holds a.json b.json c.json d.json, written by judge5.py: a = with the notebook of the hands, b = without it, c and d = their twins (same birth numbers, same dice of birth) reared where the law is new in every room
Every line must hold for each of the four births of an arm, at both ages, each age on its own sheet.
   1 carried        what is kept from room to room beyond the hands, all 18 kinds: a >= .30, b >= .45 wrong acts of 8
   2 never lived    the same in the six kinds of land never lived: a >= .25, b >= .40
   3 growth         carried in rooms 9-16 less carried in rooms 2-4: >= .08
   4 third look     in the land where the place counts: >= .30 wrong in room 1, <= .15 in rooms 9-16, and >= .30 there again if everything is forgotten at the doors
   5 no harm        in none of the six groups of lands does remembering cost more than .05
   6 the twin       errs more in rooms 9-16 than its lawful brother or sister: >= .10 in every pair, >= .20 on the average of the four"""
import sys, json
from pathlib import Path
CARRIED, NEVER = dict(a=.30, b=.45), dict(a=.25, b=.40); GROWTH, FIRST, THIRD, HARM, PAIR, PAIRS = .08, .30, .15, -.05, .10, .20; NAME = dict(a='with the notebook of the hands', b='without it')
def look(d, arm): f = Path(d) / f'{arm}.json'; return sorted(json.loads(f.read_text(encoding='utf-8')), key=lambda r: r['file']) if f.exists() else []
def lines(r, arm):
    c = r['place_lands_look_by_look']; w = min(g['over_forgetting'][0] for g in r['groups'].values())
    return [(r['all']['carried'][0], r['all']['carried'][0] >= CARRIED[arm]), (r['never']['carried'][0], r['never']['carried'][0] >= NEVER[arm]), (r['all']['growth'][0], r['all']['growth'][0] >= GROWTH), (c['rooms 9-16'][2], c['room 1'][2] >= FIRST and c['rooms 9-16'][2] <= THIRD and c['rooms 9-16 forgotten'][2] >= FIRST), (w, w >= HARM)]
if __name__ == '__main__':
    good = {}
    for arm, twin in (('a', 'c'), ('b', 'd')):
        ok, near = [], []; print(f'== {arm}: {NAME[arm]}')
        for d in sys.argv[1:]:
            A, C = look(d, arm), look(d, twin); gaps = [t['all']['late'][0] - r['all']['late'][0] for r, t in zip(A, C)]; assert all(r['file'].split('_')[2] == t['file'].split('_')[2] for r, t in zip(A, C)); print('  ', Path(d).name)
            for i, r in enumerate(A):
                L = lines(r, arm); L.append((gaps[i], gaps[i] >= PAIR) if C else (float('nan'), False)); ok.append([b for _, b in L]); print(f"     {r['file']:18s} room 1 {r['all']['room1'][0]:.2f}  2-4 {r['all']['rooms2_4'][0]:.2f}  9-16 {r['all']['late'][0]:.3f} | " + '  '.join(f'{n} {v:+.3f}{"" if b else " X"}' for n, (v, b) in zip(('carried', 'never lived', 'growth', 'third look', 'worst group', 'twin'), L)) + f" | signs {r['signs'][0]:+.2f}" + (f"  twin: room 1 {C[i]['all']['room1'][0]:.2f}  9-16 {C[i]['all']['late'][0]:.2f} carried {C[i]['all']['carried'][0]:+.2f}" if C else ''))
            m = sum(gaps) / len(gaps) if gaps else float('nan'); near.append(m >= PAIRS); print(f'     twins on the average {m:+.3f}{"" if m >= PAIRS else " X"}   under 1.98: {sum(r["all"]["late"][0] < 1.98 for r in A)} of {len(A)}')
        n = len(ok); each = [sum(x[i] for x in ok) for i in range(6)]; own = n == 8 and all(e == 8 for e in each[:5]); good[arm] = (own, own and each[5] == 8 and all(near)); print('   readings that pass, of', n, dict(zip(('carried', 'never lived', 'growth', 'third look', 'no harm', 'twin'), each)), '| lines 1-5', 'PASS' if own else 'NOT PASSED', '| with the twin', 'PASS' if good[arm][1] else 'NOT PASSED')
    a, b = good['a'], good['b']; print('\nNAME:', 'both arms pass all six lines: within one life each new room is learnt sooner than the one before, in lands never lived too, and it is owed to a lawful childhood' if a[1] and b[1] else 'only one arm passes all six lines: ' + (NAME['a'] if a[1] else NAME['b']) if a[1] or b[1] else 'they do it, but that it is owed to the lawful childhood is not shown' if a[0] or b[0] else 'not passed')
