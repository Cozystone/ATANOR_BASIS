"""A stand-in for fast9/engine.py on the processor (role: the cheater, 12-25; moved from fast4 to fast9 before the births of the second judgement: the net of fast9, and an infant with the taste is given the taste).  Whoever is handed in as `th` (a list with one maker of beings) lives in the rooms of the independent judge
(tmp/g3sec/judge/slow5.py, with the mended rule for a bite), and sees only the 51 numbers an infant sees.  The project's reading code (strict.py, lines.py, clockN.py, paces.py) imports THIS as `engine` and stays untouched.
A being is a class: being(n).act(x) -> n acts, x = n x 51: look 24, sound 8, belly, lamp, felt 17 (look of the thing touched 8, place reached 4, act 4, feeling x 10).  wipe(): forget everything (called before every look by the wiped twin)."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); NUR = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[1:1] = [os.path.join(NUR, 'fast9')]
for q in (NUR, os.path.join(NUR, 'tmp', 'g3sec', 'judge'), os.path.join(NUR, 'tmp')):
    if q not in sys.path: sys.path.append(q)
import torch
import plain_5; assert os.path.basename(os.path.dirname(os.path.abspath(plain_5.__file__))) == 'fast9'
_argv, sys.argv = sys.argv, sys.argv[:1] + ['-']
import g3sec_by_second as BS, slow5 as S5
sys.argv = _argv
torch.set_num_threads(6); BS.BY[0] = True      # a bite is felt by the second, as for the judged infants
import plain_5 as Pl; assert BS.S.Pl is Pl
DEV, K, D, A, W, L = 'cpu', 3, 8, 4, 8, 64
KINDS = 'ADGHKNPRU'; HID, GREEDY, WIPE, RECORD, SILENT, SWAPPED, ANSWER, DICE, TIMING = 1, 2, 4, 8, 16, 32, 64, 128, 256
HAIR, LIFE = S5.HAIR, S5.LIFE; SEEN = [0]; AFTER = [None]; HUSH = [False]; BURN = [None]      # BURN = (second, times): from that second on the body burns so many times as fast (a test of this folder, not of the project)


def rooms(plan): return plan
def pack(th): return None
def load(files): return files


class Oracle:
    """the one who knows: used only to draw up the answer sheet, as the flag ANSWER does"""


@torch.no_grad()
def live(th, kinds, seed, flags=RECORD, harm=None, hunger=None, floor=0., T=L, packed=None, opts=None, form=None, con=None, uneven=None, gap=1., span=0., runs=None, meets=None):
    out = [one(b, *next(iter(p.items())), seed, flags, 1. if hunger is None else float(hunger[m if len(hunger) > 1 else 0, KINDS.index(next(iter(p)))]), floor, T, gap) for m, (b, p) in enumerate(zip(th, kinds))]
    return tuple(None if z[0] is None else torch.stack(z) for z in zip(*out))


def one(maker, room, n, seed, flags, hunger, floor, T, gap):
    pace = 'u' if gap < 0 else float(gap); g, gd = torch.Generator().manual_seed(seed & 0x7fffffff), torch.Generator().manual_seed((seed & 0x7fffffff) + 777777); S5.I.WH.say = 'true'; S5.SecH.say = 'silent' if flags & SILENT else 'swapped' if flags & SWAPPED else 'true'
    w = S5.ROOMS[room](n, g, floor); w.drain = w.drain * hunger; base = w.drain; i = torch.arange(n); being = None if flags & ANSWER else maker(n); felt = torch.zeros(n, 17); c = torch.zeros(n, dtype=torch.double); el = torch.ones(n)
    rec = bool(flags & RECORD); X = torch.zeros(T, n, 51) if rec else None; acts, mk, ph, V, R, DT = torch.zeros(T, n, dtype=torch.uint8), torch.zeros(T, n, dtype=torch.uint8), torch.zeros(T, n), torch.zeros(T, n), torch.zeros(T, n), torch.zeros(T, n); end = torch.zeros(n, 8); gsum, gcnt = torch.zeros(n, 12), torch.zeros(n, 12)
    for t in range(T):
        on = c + HAIR < LIFE
        if not bool(on.any()): break
        d = S5.gaps(pace, n, gd)
        if BURN[0]: w.drain = base * torch.where(c + HAIR >= BURN[0][0], BURN[0][1], 1.).float()
        w.sense(c, on); al = w.alive & on; look, store = w.look, w.store.clone(); x = torch.cat([look.flatten(1), w.sound, store[:, None], w.lamp.float()[:, None], felt], 1).float()
        if flags & ANSWER:
            if room == 'N': w.best = torch.where(w.since >= w.tau, w.food, K)
            a = w.best.clone()
            if room == 'D': a = (w.wire == w.best[:, None]).long().argmax(1)
        else:
            if flags & WIPE: being.wipe()
            a = being.act(x) if not getattr(being, 'timed', False) else being.act(x, el)
        if room == 'N': ph[t] = (w.since / w.tau).float(); food = w.food.clone(); late = (c >= 24 - HAIR) if not BURN[0] else (c - w.since >= BURN[0][0] - HAIR)
        if room == 'G':
            real = look.abs().sum(2) > 1e-6; who = ((look[:, :, None] - w.base[:, None]).abs().sum(3)).argmin(2); good, bad = w.v.argmax(1), w.v.argmin(1); mean = gsum / gcnt.clamp(min=1); mw = w.probe & w.fresh & al & (mean[i, who[i, good]] < mean[i, who[i, bad]])
        r, e, hit, ask = w.step(a, d, on); ok = hit if room == 'N' else (e == w.best)
        if room == 'N': V[t] = (e == food).float() + 2. * late.float()
        if room == 'G': q = e.clamp(max=2); t_ = (e < 3) & real[i, q]; gsum[i[t_], who[i, q][t_]] += (w.v[i, q] * d)[t_]; gcnt[i[t_], who[i, q][t_]] += d[t_]; end[:, 4] += mw & ok; end[:, 5] += mw
        if rec: X[t] = x
        acts[t] = a.to(torch.uint8); mk[t] = (al.to(torch.uint8) | (ok.to(torch.uint8) << 1) | ((ask & al).to(torch.uint8) << 2)); R[t] = r; DT[t] = d; end[:, 0] += hit; end[:, 1] += ask; end[:, 2] += ask & (a < 3); end[:, 3] = w.alive.float()
        sv = w.savour if getattr(being, 'taste', False) else r; sv = torch.where((sv > 0) & HUSH[0], torch.full_like(sv, .4), sv); felt = Pl.felt_of(look, e, a, sv, al.float()); c = c + d.double(); el = d
    if AFTER[0]: AFTER[0](being, w, felt, el)      # asked of a copy when the life is over
    SEEN[0] = w; S5.SecH.say = 'true'
    return X, acts, ph if flags & TIMING else None, V if flags & TIMING else None, R, mk, end, None, DT, None
