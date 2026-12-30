"""kb11_read.py: what teaches the eye that makes her live better, and does she live better by finding more or by touching less in vain ?   (last eight of sixteen homes ; less the still eye)"""
import json, sys, os, numpy as np; D = 'WORK/na_check/'; BB = ('4286', '4283', '4284', '4285'); f = lambda v: ' '.join('%+.3f' % x for x in v); g = lambda v: ' '.join('%.2f' % x for x in v)
for sd, h in (('9311', '.1'), ('9312', '.1'), ('9311', '0')):
    Z = {b: json.load(open(p)) for b in BB for p in [f'{D}kb11_{b}_{sd}_h{h}.json'] if os.path.exists(p)}
    if len(Z) < 4: continue
    W = Z['4286']['ways']; mid = 8; a = lambda b, k: np.array(Z[b][k])[mid:].mean(0); r = lambda b, x, y: np.array(Z[b][x])[mid:].sum(0) / np.array(Z[b][y])[mid:].sum(0); q = lambda k, w, s_: [k(b)[W.index(w)] - k(b)[W.index(s_)] for b in BB]
    print(f'dice {sd}, a wrong touch takes {h} | births 4286 4283 4284 4285'); print(f"{'way':34s} | whole, less the still eye | share of the ceiling | food in view: taken | not in view: lies still | same kind at the door")
    for w in W:
        s_ = 'note names' if w.startswith('note') else 'names'; d = np.array(q(lambda b: a(b, 'bel'), w, s_)); c = np.array(q(lambda b: a(b, 'bel'), 'names true', 'names')); res = {b: np.array(Z[b]['res'])[mid:, 2][:, :, W.index(w)].sum((0, 2)) for b in BB}
        print(f"{w:34s} | {f(d)} | {g(d / c) if not w.startswith('note') else ' ' * 19} | {g([r(b, 'hitv', 'inv')[W.index(w)] for b in BB])} | {g([r(b, 'reso', 'out')[W.index(w)] for b in BB])} | {g([res[b][0] / (res[b][0] + res[b][1]) for b in BB])}   (whole {g([a(b, 'bel')[W.index(w)] for b in BB])})")
