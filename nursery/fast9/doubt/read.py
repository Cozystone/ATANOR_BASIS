"""the project's own readings over any being: imports strict.py, lines.py, led.py, clockN.py from fast9 as they stand; only `engine` is the stand-in of this folder"""
import os, sys, math, time
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import engine as E
from engine import torch, Pl, S5, live, rooms, RECORD, HID, GREEDY, ANSWER, WIPE, SILENT, SWAPPED, DEV
_a, sys.argv = sys.argv, ['x', '100', '0', '0', 'none']
import lines as LN
S = LN.S; LD = LN.LD
import clockN as CK
sys.argv = _a; os.chdir(HERE); torch.set_num_threads(int(os.environ.get('THREADS', 6)))
f_ = S.f_


class Infant:
    """a grown practice infant, through the slow judge's net"""
    timed = True
    def __init__(s, n, file=None, opts=None, off=0): s.p, s.o, s.n = (Pl.load([file]) if isinstance(file, str) else file), opts & ~off, n; s.taste = bool(opts & Pl.TASTE); s.i = torch.arange(n); s.wipe()
    def wipe(s): s.st = Pl.fresh(1, s.n, opts=s.o); s.a = None
    def show(s, x): return x
    @torch.no_grad()
    def act(s, x, el):
        x = s.show(x)
        if s.a is not None and s.o & 1: led = s.st[3].view(s.n, 4, 4); al = x[:, 42:46].sum(1) > 0; led[s.i[al], s.a[al]] = x[al, 42:46]      # where each of its own acts led last
        w, _, _, s.st = Pl.beat(s.p, x[:, :24].view(1, s.n, 3, 8), x[:, 32][None], x[:, 33][None], x[:, 24:32][None], x[:, 34:51][None], s.st, s.o, el[None]); s.a = w[0].argmax(1); s.w = w[0]; return s.a


GIFTS = {**{b: 18352385 for b in range(4271, 4275)}, **{b: 18353409 for b in range(4275, 4279)}, **{b: 18353417 for b in range(4279, 4283)}, **{b: 18615561 for b in range(4283, 4287)}}
def infant(b, cls=Infant, off=0, **k): p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt')]); return lambda n: cls(n, p, GIFTS[b], off, **k)
def err(p, n): return math.sqrt(max(p * (1 - p), 1e-9) / max(1, n))
def ex(b, k, n, seed, extra=0, floor=.2): return [z[0] if z.dim() > 1 and len(z) == 1 else z for z in S.lives([b], k, n, seed, extra, floor)[:5]]
def by_life(ok, q):
    """right share of the beats q, and its standard error with the life as the unit"""
    h, k = (ok & q).sum(0).double(), q.sum(0).double(); r = float(h.sum() / k.sum().clamp(min=1)); n = len(h); return r, float((n / (n - 1) * ((h - r * k) ** 2).sum()).sqrt() / k.sum().clamp(min=1)), int(k.sum())
def right(b, k, n, seed, floor=.2, flags=0):
    e = live([b], rooms([{k: n}]), seed, HID | GREEDY | flags, floor=0. if k == 'H' else floor)[6][0]; h, q = e[:, 0].double(), e[:, 1].double(); r = float(h.sum() / q.sum()); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())


def room_K(b, n, seed):
    X, a, al, ok, pr = ex(b, 'K', n, seed); at = S.lives([b], 'K', n, seed, ANSWER)[1][0]; q = S.room_K(X, a, al, ok, pr, at); r, s, _ = by_life(ok, pr)
    return dict(K=(r, s), Ks=(q[0], None), Kworst=(S.room_K.worst, None), K2=(S.room_K.two, None), hit=(q[1], None), false=(q[2], None))
def room_R(b, n, seed):
    X, a, al, ok, pr = ex(b, 'R', n, seed); at = S.lives([b], 'R', n, seed, ANSWER)[1][0]; r4 = S.room_R4(X, ok, pr, at); lamp = X[..., 33] > .5; sw = torch.zeros_like(pr); sw[1:] = lamp[1:] != lamp[:-1]; se = [by_life(ok, pr & sw & (lamp == l) & ((at == 3) == q))[1] for l in (True, False) for q in (True, False)]; r, s, _ = by_life(ok, pr)
    j = min(range(4), key=lambda z: r4[z]); return dict(R=(r, s), R4=(r4[j], se[j]), cells=([round(x, 3) for x in r4], None))
def room_P(b, n, seed):
    X, a, al, ok, pr = ex(b, 'P', n, seed); S.room_P.truth = S.lives([b], 'P', n, seed, ANSWER)[1][0]; q = S.room_P(X, a, al, ok, pr); r, s, k = by_life(ok, pr); return dict(P=(r, s), Pn=(q[0], None), P2=(q[1], None), line_fails=(q[2], None))
def room_D(b, n, seed, h=1.): q = LN.room_D2([b], n, seed, 0, h); return dict(D=(q[0], None), D3=(q[1], err(q[1], n)), F=(q[2], None))
def room_H(b, n, seed): q = S.room_H([b], n, seed); return dict(H=(q[2], None), H1=(min(q[0]), None), H2=(min(S.room_H.fam), None), H2cells=([round(x, 3) for x in S.room_H.fam], None), asked=(S.room_H.asked, None))
def room_N(b, n, seed):
    q = S.room_N([b], n, seed); s = seed * 10 + ord('N'); fed = live([b], rooms([{'N': n}]), s, HID | GREEDY, floor=.2)[6].view(-1, 8); fl = live([b], rooms([{'N': n}]), s, HID | GREEDY | ANSWER, floor=.2)[6].view(-1, 8); r, e = by_life_n(fed)
    return dict(N=(r, e), Nmark=(float(fed[:, 0].sum() / fl[:, 1].sum()), None), N1=(q[0], None), asks=(q[1], None), by_time=(q[2], None))
def by_life_n(e): h, q = e[:, 0].double(), e[:, 1].double(); r = float(h.sum() / q.sum()); n = len(h); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())
def clock(b, n, seed, wipe=True):
    o = torch.zeros(1, dtype=torch.int32); a = CK.clock([b], o, n, seed); w = CK.clock([b], o, n, seed, flags=WIPE) if wipe else None; g = lambda z: [round(float(x), 3) for x in z[0, :, 0]]; return dict(clock=(g(a), None), wiped=(g(w) if wipe else None, None), first=([[round(float(x), 2) for x in a[0, j, 1:4]] for j in range(4)], None), meals=([round(float(x), 1) for x in a[0, :, 4]], None))
class FakeJ:
    """what led.py needs of the judge's net, filled by a hand-written being that gives wishes"""
    DEV, K, D, W, A = 'cpu', 3, 8, 8, 4; felt_of = staticmethod(Pl.felt_of)
    def __init__(s, maker): s.maker = maker
    def fresh(s, M, n, opts=0): return s.maker(n)
    def beat(s, p, look, store, lamp, sound, felt, st, op): x = torch.cat([look[0].flatten(1), sound[0], store[0][:, None], lamp[0][:, None], felt[0]], 1).float(); return st.wish(x)[None], None, None, st
def led(b, n, seed, pairs=((6, [(1, 3), (1, 4), (2, 4)]), (8, [(2, 4), (3, 5), (2, 5)])), **k):
    keep = LD.J; LD.J = FakeJ(b); out = {}
    for m, pp in pairs: q = LD.led({'where': [0]}, 0, n, seed + m, m, pp, **k)[0]; out[f'L{m}'] = (float(q.mean()), .5 / math.sqrt(n)); out[f'L{m}pairs'] = ([round(float(x), 3) for x in q], None)
    LD.J = keep; return out
def say(name, d): print(f'{name:58s}', ' '.join(f"{k} {v[0]:.3f}" + (f"({v[1]:.4f})" if v[1] is not None else '') if isinstance(v[0], float) else f"{k} {v[0]}" for k, v in d.items()), flush=True)
