"""both sets of dice put together: which verdicts of the rule "no more than .05 below the own score at one look a second" stand (two standard errors from the line) and which are still open; and N's ruler over both
   python both.py slow5_1500_1225.json slow5_1500_77.json"""
import sys, os, json
import slow5 as S
from slow5 import torch
FILES = sys.argv[1:]; J = [json.load(open(os.path.join(S.HERE, f))) for f in FILES]; C = J[0]['cells']; n = J[0]['n']; SHOW = {'0.5': '2/s', '0.25': '4/s', 'u': 'uneven'}; short = lambda q: q.replace('g3b_ADGHKNPR_', '').replace('_u2000', ''); assert all(set(j['cells']) == set(C) and j['n'] == n and j['brains'] == J[0]['brains'] for j in J)
def cell(q, key):
    h, a, r = [], [], []
    for k, f in enumerate(FILES):
        hit, ask, x = S.perlife(f, q, key); h.append(hit); a.append(ask)
        if x is not None: x[:, 0] += k * len(hit); r.append(x)
    return torch.cat(h), torch.cat(a), torch.cat(r) if r else None
print(f'{len(FILES)} sets of dice together: {len(FILES) * n} lives a cell (G {len(FILES) * 4 * n}). Change from the own score at 1/s (standard error)'); tally = {}
for q in C:
    for p in SHOW:
        s = []
        for room in 'ADGHKPR':
            (h1, a1, _), (h2, a2, _) = cell(q, f'{room} 1'), cell(q, f'{room} {p}'); s1, s2 = h1.sum() / a1.sum(), h2.sum() / a2.sum(); x = (h2 - s2 * a2) / a2.sum() - (h1 - s1 * a1) / a1.sum(); d, e = float(s2 - s1), float((len(x) / (len(x) - 1) * (x ** 2).sum()).sqrt())
            v = 'falls' if d + 2 * e < -.05 else 'holds' if d - 2 * e > -.05 else 'open'; tally.setdefault((q, p), {}).setdefault(v, []).append(room + (f' {d:+.3f} ({e:.3f})' if v == 'open' else '')); s.append(f'{room} {d:+.3f}')
        t = tally[q, p]; r = cell(q, f'N {p}')[2]; mid, se = S.middle((r[:, 1] - 1).abs(), r[:, 0], len(FILES) * n); w = cell(q, f'N {p} wiped')[2]; wm = float((w[:, 1] - 1).abs().median())
        print(f'{short(q):10s} {SHOW[p]:6s} | falls: {" ".join(t.get("falls", [])) or "-":14s} | open: {", ".join(t.get("open", [])) or "-":38s} | N timing {mid:.3f} ({se:.3f}) {"above" if mid - 2 * se > .12 else "within" if mid + 2 * se < .12 else "at"} .12, wiped {wm:.2f} | ' + ' '.join(s), flush=True)
print('N timing at 1/s:', ' '.join(f'{short(q)} {float((cell(q, "N 1")[2][:, 1] - 1).abs().median()):.3f}' for q in C))
