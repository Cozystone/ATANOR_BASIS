"""Reads what walk_homes.py has written down (numpy only: no torch, no door).   python walk_read.py FILE.pt [NAMES of laws: 1|0]      (seat na, 12-30 09:45, before anybody has lived in many houses)
   A glass stands over the food.  It ends when she opens it the way this house wants, or the food moves on because her hand was elsewhere, or after 60 looks by itself.
   COST of a glass = looks from its fall until she has opened it herself ; 60 if she did not open it herself, however it ended.   (until 09:54 counted from the first slip of her hand: whoever sleeps nine looks after every meal had them opened for nothing ; ga, 09:53)
   FIRST HOUR         cost of glasses 1 to 24 where the house keeps its law ; every law weighs the same            (short is easy)
   INSIDE THE HOUSE   cost of the first two glasses -> of glasses 17 to 24 ; how much it has come down (+-), where the house keeps its law and where it is dealt anew     (09:57, asked for by the lead: what she enters with, and what living there brings, apart)
   USE OF THE HOUSE   cost where the law is dealt anew at every glass, less cost where the house keeps it ; law by law, glasses 7 to 24     (0: whoever always does the same, however well)"""
import sys, zipfile, pickle, numpy as np
TY = dict(FloatStorage=np.float32, DoubleStorage=np.float64, LongStorage=np.int64, IntStorage=np.int32, BoolStorage=np.bool_, HalfStorage=np.float16); G, LONG = 40, 60.
def load(f):
    z = zipfile.ZipFile(f); top = [x for x in z.namelist() if x.endswith('/data.pkl')][0][:-9]
    class U(pickle.Unpickler):
        def find_class(s, m, n):
            if n == '_rebuild_tensor_v2': return lambda st, off, size, stride, *a: (np.lib.stride_tricks.as_strided(st[off:], size, [x * st.itemsize for x in stride]).copy() if len(size) else st[off])
            if m == 'torch' and n in TY: return TY[n]
            if m == 'collections' and n == 'OrderedDict': return dict
            raise pickle.UnpicklingError(m + '.' + n)
        def persistent_load(s, pid): return np.frombuffer(z.read(f'{top}/data/{pid[2]}'), dtype=pid[1])
    return U(z.open(top + '/data.pkl')).load()
class Walk:
    def __init__(s, f): s.d = load(f); s.BR, s.N, s.act = s.d['brains'], s.d['lives'], s.d['act']; s.n, s.acts = 2 * s.N, sorted(set(s.act.tolist()))
    def cost(s, b, dealt, lo, hi):      # law x life: mean cost of the glasses lo..hi, nan where a life had none of that law ; and the share she opened
        C, O = [], []
        for o in s.d['out']:
            r = slice(b * s.n + dealt * s.N, b * s.n + dealt * s.N + s.N); x, c, sh, ow = np.minimum(o['stood' if 'stood' in o else 'wait'][r].astype(float), LONG), o['which'][r], o['shuts'][r], o['own'][r] > 0; j = np.arange(G)[None]; q = (j >= lo) & (j < hi) & (j < sh[:, None] - 1) & (c >= 0); a_ = s.act[np.clip(c, 0, None)]; x = np.where(ow, x, LONG)
            m = [q & (a_ == u) for u in s.acts]; C.append(np.stack([np.where(k.any(1), (x * k).sum(1) / np.maximum(k.sum(1), 1), np.nan) for k in m])); O.append(np.stack([np.where(k.any(1), (ow * k).sum(1) / np.maximum(k.sum(1), 1), np.nan) for k in m]))
        return np.concatenate(C, 1), np.concatenate(O, 1)
    def first(s, b): c, o = s.cost(b, 0, 0, 24); return np.nanmean(c, 1), var(c), np.nanmean(o, 1)
    def use(s, b): k, ko = s.cost(b, 0, 6, 24); d, do = s.cost(b, 1, 6, 24); return np.nanmean(d, 1) - np.nanmean(k, 1), var(k) + var(d), np.nanmean(ko, 1) - np.nanmean(do, 1)
def after(w, b):      # what her hand does just after it has first slid off a glass, by the law of the last glass she lived through ; one act laws p and q only.   (inside a house, kept, glasses 7 to 24) and (at the first glass of a house entered from another): chance to try the same thing again after a pushing house less after a house that wants peace.  A habit gives 0, whatever it is ; one who remembers more than 0
    P, Q = [1], [2]; inn, new = ([], []), ([], []); prev = None
    for o in w.d['out']:
        r = slice(b * w.n, b * w.n + w.N); x, c, sh = o['nxt'][r], w.act[np.clip(o['which'][r], 0, None)], o['shuts'][r]; law = w.act[o['house'][r]]; j = np.arange(G)[None]; q = (j >= 6) & (j < 24) & (j < sh[:, None] - 1) & (x >= 0)
        for z, S in ((0, P), (1, Q)):
            m = q & np.isin(law, S)[:, None]; inn[z].extend(((x == 1) & m).sum(1)[m.any(1)] / m.sum(1)[m.any(1)])
            if prev is not None: m = np.isin(prev, S) & (x[:, 0] >= 0) & (sh > 0); new[z].extend((x[m, 0] == 1).astype(float))
        prev = law
    d = lambda a: (np.mean(a[0]) - np.mean(a[1]), (np.var(a[0]) / len(a[0]) + np.var(a[1]) / len(a[1])) ** .5) if len(a[0]) > 3 and len(a[1]) > 3 else (float('nan'),) * 2
    return d(inn), d(new)
def down(w, b, dealt): x, y = w.cost(b, dealt, 0, 2)[0], w.cost(b, dealt, 16, 24)[0]; d = x - y; return np.nanmean(x, 1).mean(), np.nanmean(y, 1).mean(), np.nanmean(d, 1).mean(), var(d).sum() ** .5 / len(w.acts)
var = lambda x: np.array([np.nanvar(y, ddof=1) / max(1, (~np.isnan(y)).sum()) for y in x]); s1 = lambda x, q='%.1f': ' '.join(q % v for v in x)
def read(f, names=True, say=print):
    w = Walk(f); R = []; av = lambda b, k, x: np.mean([o[x][..., b * w.n + k * w.N: b * w.n + k * w.N + w.N].mean() for o in w.d['out']]); say('brain | FIRST HOUR, looks a glass costs (+-)' + (' ; by law' if names else '') + ' | she opens | USE OF THE HOUSE, looks (+-)' + (' ; by law' if names else '') + ' ; in glasses opened | INSIDE THE HOUSE: first two -> 17 to 24, down by (+-) ; dealt: down by (+-) | whole kept, dealt | words a look' + (' | TRIES AGAIN after a pushing house less after a house of peace: inside (+-) ; at the first glass of the next house (+-)' if names and 'nxt' in w.d['out'][0] else ''))
    for b, name in enumerate(w.BR):
        e, ve, op = w.first(b); u, vu, ou = w.use(b); i, z = down(w, b, 0), down(w, b, 1); k = len(w.acts); R.append((name, e.mean(), ve.sum() ** .5 / k, u.mean(), vu.sum() ** .5 / k, int((u > 0).sum()), k)); say(f"{name[-24:]:24s} | {e.mean():5.1f} (+-{R[-1][2]:.1f})" + (f' ; {s1(e)}' if names else '') + f' | {op.mean():.2f} | {u.mean():+5.1f} (+-{R[-1][4]:.1f})' + (f" ; {s1(u, '%+.1f')}" if names else '') + f" ; above 0 in {R[-1][5]} of {k} ; {ou.mean():+.3f} | {i[0]:.1f} -> {i[1]:.1f}, {i[2]:+.1f} (+-{i[3]:.1f}) ; {z[2]:+.1f} (+-{z[3]:.1f}) | {av(b, 0, 'whole'):.3f} {av(b, 1, 'whole'):.3f} | {av(b, 0, 'say'):.3f}" + ((lambda t: f' | {t[0][0]:+.3f} (+-{t[0][1]:.3f}) ; {t[1][0]:+.3f} (+-{t[1][1]:.3f})')(after(w, b)) if names and 'nxt' in w.d['out'][0] else ''))
    return R
if __name__ == '__main__': read(sys.argv[1], sys.argv[2] != '0' if len(sys.argv) > 2 else True)
