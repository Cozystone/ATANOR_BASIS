"""ga's clause of line 24 with my dice: V = whole(led to the others four times, names heard) - whole(led to the food), life by life ; glass-day brain less no-glass-day brain, the same dice ; and as a share of what was still to be won (1 - whole when led to the food)"""
import sys, glob, numpy as np; D = 'WORK/na_check/'; se = lambda x: x.std(ddof=1) / len(x) ** .5
def get(h, b, w, s): Z = np.load(D + f'na24_{h}_{b}_{w}_{s}.npz', allow_pickle=True); return {str(x).replace('recall ear one news2', '').strip() or 'free': Z['wh'][k] for k, x in enumerate(Z['ways'])}
for h, d0 in (('his', 7411), ('mine', 7421)):
    r = []
    for k, b in enumerate(('4286', '4283', '4284', '4285')):
        try: G, N = get(h, b, 'glass', d0 + k), get(h, b, 'none', d0 + k)
        except FileNotFoundError: continue
        vg, vn = G['oth4'] - G['food'], N['oth4'] - N['food']; d = vg - vn; sh = lambda g: (g['oth4'].mean() - g['food'].mean()) / (1 - g['food'].mean()); r.append(d.mean())
        print(f"{h:4s} {b} | V glass day {vg.mean():+.3f} (+-{se(vg):.3f}), no glass {vn.mean():+.3f} (+-{se(vn):.3f}), more by {d.mean():+.3f} (+-{se(d):.3f}) | of what was left to win {sh(G):.2f} , {sh(N):.2f} | touched, no name (less free): {(G['oth4 dumb'] - G['free']).mean():+.3f} {(N['oth4 dumb'] - N['free']).mean():+.3f} | whole free {G['free'].mean():.3f} {N['free'].mean():.3f}, led to food {G['food'].mean():.3f} {N['food'].mean():.3f}, to the others {G['oth4'].mean():.3f} {N['oth4'].mean():.3f}")
    if r: print(f'{h}: more by, mean {np.mean(r):+.3f} ; over .02 in {sum(x > .02 for x in r)} of {len(r)}')
