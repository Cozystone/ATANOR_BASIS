"""Tools of the leak hunter (12-25).  Imports the fast nursery untouched, and builds a second copy of life.cu with switches for tests (cache in this folder, nothing is written elsewhere).
switches xs (one number a birth):
   2      a bite is felt as strong as if its look had lasted a time drawn at random (.25 .. 2 s, log-even), whatever its real length
   4      the gates are told a random time instead of the time gone by
   8      the gates are told 1 always
   16     room N: after every meal the belly empties at a rate drawn anew, .5 .. 1.5 of the ordinary one (the food ripens as before)
   1<<21  with 16: the rate is drawn from 0 .. 2 of the ordinary one
   32     the setting stamped on the second sheet loses the look of what stood beside the thing (or, at rest, of all things)
   64     the setting stamped on the second sheet loses the lamp and the sound of the last look
   128    the infant sees a belly of .5 always (what it feels stays)
   256    what is felt at every look other than a bite is made of the change of the belly itself (.. by the second), so that it says nothing of how full the belly is
   512    the setting stamped on the second sheet loses the place of the thing
   1024   what is felt (x[50]) is blanked, always
   4096   room N: the belly is shown as it stood right after the last meal (at birth .5) until the next one, and hunger is felt as a belly so full would feel it: nothing outside its own core tells how long ago the meal was
   8192   room N: the shown belly is off by an amount drawn at every meal (-.2 .. .2), the feeling is not
   (xs >> 22) & 7   room N: the look in which a bite is taken lasts .25 (1), .5 (2), 1 (3) or 2 (4) seconds whatever the pace of the others: the food's clock starts at the next look either way
   1<<25  room N: nothing changes place while the infant waits (a new order only after a meal): no visible beat of the seconds
   1<<26  room N: a new order at every look, however short: the visible beat is that of the looks, not of the seconds
   1<<27  the exam's words are half said in half of the scenes' lives, as in this rearing (half=.5)
   1<<28  the exam too takes .01 of the belly a second for grasping at an empty place, as the lived rooms do
   1<<29  the core and both sheets are emptied before every look, but the designer's notebooks stay: the map of the acts, which acts were tried, and what stood beside the last thing (lamp and sound with it)
Every run is recorded: X, act, DT, felt, marks; HR: the core as it is handed on to the next look."""
import os, sys
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.dont_write_bytecode = True
from pathlib import Path
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; MINE = Path(NUR) / 'tmp/g3doubt/leaks'
sys.path[:0] = [NUR, NUR + '/fast4']; _a, sys.argv = sys.argv, sys.argv[:1]; os.chdir(NUR)
import torch, rt, engine as E
from engine import *
sys.argv = _a
FILES = {b: f'out/snap/tp_ADGHKNPR_{b}_u600.pt' for b in range(4271, 4287)}
GIFT = {**{b: 18352385 for b in range(4271, 4275)}, **{b: 18353409 for b in range(4275, 4279)}, **{b: 18353417 for b in range(4279, 4283)}, **{b: 18615561 for b in range(4283, 4287)}}
STRONG, TIMING = 16777216, 256
HAIR = 1e-3


def swap(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:80]); return s.replace(a, b)


def source():
    s = (Path(NUR) / 'fast4/life.cu').read_text()
    s = swap(s, 'float* end, float* DTS, float* FE) {', 'float* end, float* DTS, float* FE, const int* xsw, float* HR, float* EX) {')
    s = swap(s, 'for (int i = 0; i < 17; i++) x[34 + i] = felt[i];\n', 'for (int i = 0; i < 17; i++) x[34 + i] = felt[i]; int xs = xsw[m]; if (xs & 128) x[32] = .5f; if (xs & 1024) x[50] = 0.f; if (t == 0) g2.born(seed ^ 0x5bd1e995u, id + 777777); if ((xs & 4096) && kd == RN) x[32] = heldb; if ((xs & 8192) && kd == RN) x[32] = fminf(fmaxf(x[32] + off_, 0.f), 1.f);\n')
    s = swap(s, 'float right = 0, asked = 0,', 'Rng g2; float heldb = .5f, off_ = 0.f; float right = 0, asked = 0,')
    s = swap(s, 'if (op & STRONG) feel = r / dt;', 'float store0 = x[32]; if (op & STRONG) feel = r / dt; bool bit_ = kd == RN && wd.clock == 0.f; if ((xs & 2) && bit_) feel = r / (.25f * expf(2.0794415416798357f * g2.f())); if ((xs & 256) && !bit_) feel = al ? (wd.store - was_store) / dt : 0.f; if ((xs & 4096) && kd == RN && !bit_) feel = al ? (wd.store - was_store) / dt * (2.f - 2.f * heldb) : 0.f; if (bit_) { heldb = wd.store; if (xs & 8192) off_ = .4f * g2.f() - .2f; } if ((xs & 16) && bit_) wd.drain = .02f * (xs & (1 << 21) ? 2.f * g2.f() : .5f + g2.f());')
    s = swap(s, 'int e; bool rt, pr, al; bool mw = false;', 'int e; bool rt, pr, al; bool mw = false; float was_store = wd.store, was_drain = wd.drain; int st_was = wd.st;')
    s = swap(s, 'last[i] = wd.look[i]; el = dt;', 'last[i] = wd.look[i]; el = xs & 4 ? .25f * expf(2.0794415416798357f * g2.f()) : xs & 8 ? 1.f : dt;')
    s = swap(s, 'for (int i = 0; i < W; i++) around[D + K + 1 + i] = soundwas[i]; }\n  }\n', 'for (int i = 0; i < W; i++) around[D + K + 1 + i] = soundwas[i]; }\n    if (xs & 32) for (int i = 0; i < D; i++) around[i] = 0; if (xs & 512) for (int i = 0; i < K; i++) around[D + i] = 0; if (xs & 64) for (int i = D + K; i < XU; i++) around[i] = 0;\n    if (flags & RECORD) { EX[rec] = kd == RA ? (float)st_was : was_drain; if (xs & (1 << 20)) for (int i = 0; i < H; i++) HR[rec * H + i] = h[i]; }\n  }\n')
    s = swap(s, 'World wd; int kd = kinds[id];', 'World wd; wd.xs = xsw[m]; wd.fed_ = false; int kd = kinds[id];')
    s = swap(s, '  int kind, t, sec, pend,', '  int xs; bool fed_; int kind, t, sec, pend,')
    s = swap(s, 'if (!fresh) { probe = false; if (kind == RN) ripen(); return; }', 'if (!fresh && !(kind == RN && (xs >> 26 & 1))) { probe = false; if (kind == RN) ripen(); return; }')
    s = swap(s, 'case RN: { perm3(g, o); for (int j = 0; j < K; j++) { put(j, b + o[j] * D); if (o[j] == 0) food = j; v[j] = -.06f; } probe = false; ripen(); } break;', 'case RN: { if (!(xs >> 25 & 1) || old < 0 || fed_) { perm3(g, o); for (int j = 0; j < K; j++) { put(j, b + o[j] * D); if (o[j] == 0) food = j; v[j] = -.06f; } } fed_ = false; probe = false; ripen(); } break;')
    s = swap(s, 'lump = true; clock = 0.f; bad = false; }', 'lump = true; clock = 0.f; bad = false; fed_ = true; }')
    s = swap(s, 'halves = hid ? 0 :', 'halves = hid ? (xs >> 27 & 1 ? 8 : 0) :')
    s = swap(s, 'float ripe_ = kd == RN ? wd.clock / wd.m : 0.f, now_ = wd.now;', 'if (kd == RN && (xs >> 22 & 7) && wd.clock >= wd.m - EP && wd.wire[a] == wd.food) dt = .125f * (1 << (xs >> 22 & 7)); float ripe_ = kd == RN ? wd.clock / wd.m : 0.f, now_ = wd.now;')
    s = swap(s, 'if (!hid && form3 && e < K && !busy)', 'if (hid && (xs >> 28 & 1) && e < K && !busy) { bool nil = true; for (int i = 0; i < D; i++) nil &= look[e * D + i] == 0.f; if (nil) dv -= .01f * dt; } if (!hid && form3 && e < K && !busy)')
    s = swap(s, 'if (flags & WIPE) { for', 'if (xs >> 29 & 1) { for (int i = 0; i < H; i++) h[i] = 0; for (int i = 0; i < Q * P; i++) S[i] = S2[i] = 0; } if (flags & WIPE) { for')
    return s


_x = []
def kernel():
    if not _x:
        old, rt.CACHE = rt.CACHE, MINE / 'cache'; rt.CACHE.mkdir(exist_ok=True); _x.append(rt.build(source())); rt.CACHE = old
    return _x[0]


@torch.no_grad()
def livex(th, kinds, seed, flags=RECORD | HID | GREEDY, floor=.2, gap=1., span=64., T=64, opts=None, xs=0, state=False, form=None, hunger=None, uneven=None, harm=None):
    """engine.live with my kernel.  xs: a number or one a birth.  -> dict"""
    M = len(th); N = len(kinds); n = N // M; e = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=DEV); w = pack(th); rec = bool(flags & RECORD)
    harm = torch.ones(M, device=DEV) if harm is None else harm; hunger = torch.ones(M, 9, device=DEV) if hunger is None else hunger; form = torch.zeros(M, 4, dtype=torch.int32, device=DEV) if form is None else form; z = torch.zeros(M, device=DEV); uneven = z if uneven is None else uneven
    xs = torch.full((M,), int(xs), dtype=torch.int32, device=DEV) if not torch.is_tensor(xs) else xs.to(DEV).int(); xs = xs | ((1 << 20) if state else 0)
    X, LP, VAL, RW, DT, FE, EX = e(M, T, n, NX) if rec else e(1), *[e(M, T, n) if rec else e(1) for _ in range(6)]; a, mk = e(M, T, n, t=torch.uint8), torch.zeros(M, T, n, dtype=torch.uint8, device=DEV); hand = e(M, T, n, t=torch.uint8) if rec else e(1, t=torch.uint8); end = e(M, n, 8); HR = e(M, T, n, H) if state else e(1)
    kernel().life(N, N, n, w, AT, STRIDE, kinds, harm, hunger, floor, flags, seed & 0x7fffffff, FIRM, opts, form, TF, TI, TN, T, uneven, z, z, float(gap), float(span), X, a, LP, VAL, RW, mk, hand, end, DT, FE, xs, HR, EX, block=128)
    return dict(X=X, a=a, LP=LP, V=VAL, R=RW, mk=mk, end=end, hand=hand, DT=DT, FE=FE, EX=EX, H=HR)


PACES = {'1': (1., 64), '2': (.5, 128), '4': (.25, 256), 'u': (-1., 168)}


def brains(bs): return load([FILES[b] for b in bs]), torch.tensor([GIFT[b] for b in bs], dtype=torch.int32, device=DEV)
