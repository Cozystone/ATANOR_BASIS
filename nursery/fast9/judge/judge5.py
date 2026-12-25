"""The judge of a life of many rooms (gate 5, second half).  Nothing here comes from the fast code: the rooms are lands_slow.py (written from LANDS.md alone by another hand), the net is plain_5.py (plain torch, one beat at a time).  Processor only, weights still, nothing carried from life to life.
   python fast9/judge/judge5.py N SEED OUT.json FILE:GIFTS ..      N lives in each of the 18 kinds of land and in every condition; 128 seconds, a door every 8 seconds, one look a second, the belly set back to .5 at every door (and never let below .2)
     plain       the land stays all life
     forgotten   at every door everything is forgotten but the notebook of the hands (infants without that notebook: everything), the echo of the last act too
     new law     the hands stay, but which sign counts, what worth follows and the taste are drawn anew at every door
     false signs the land stays; the lamp seen and the bell heard flicker by themselves and have nothing to do with the real ones
   The dice are the same in all four, so the differences are taken life by life.  Everything is averaged with equal weight over the kinds of land.
   growth = how much more is carried in rooms 9-16 than in rooms 2-4, again the smaller of the two (so that neither warming up, which is lost by forgetting too, nor never letting go of old laws, which a new law punishes, can pass for it)
   carried = the smaller of (forgotten - plain) and (new law - plain): what the infant keeps from room to room beyond its hands, in wrong acts of 8.  Nobody who keeps nothing of the land has more than about 0"""
import os, sys, time, json
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '6'); sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; NURSERY = HERE.parents[1]; ARG, sys.argv = sys.argv[1:], sys.argv[:1] + ['-']; sys.path[:0] = [str(HERE), str(HERE.parent), str(NURSERY)]
ARG = ARG[:2] + [os.path.abspath(ARG[2])] + [os.path.abspath(a.rsplit(':', 1)[0]) + ':' + a.rsplit(':', 1)[1] for a in ARG[3:]] if ARG else []; os.chdir(NURSERY)
import torch
torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
import lands_slow as L
from lands_slow import WV, NEVER, LIVED, DEV, K, A
import plain_5 as J
assert not torch.cuda.is_available() and Path(J.__file__).parent.name == 'fast9' and Path(L.__file__).parent.name == 'judge'
HOW = ('plain', 'forgotten', 'new law', 'false signs')
GROUPS = dict(thing=(0, 1), thing_sign=(2, 3, 4, 5), place=(6, 7), place_sign=(8, 9, 10, 11), taste=(12, 13), taste_sign=(14, 15, 16, 17))
class Rooms(WV):
    def draw_land(s, g):      # from the second room of a lawless life on, only the law is new: the hands stay
        q, wire, taste = super().draw_land(g)
        if g is s.g: s.pool = torch.arange(18, device=DEV); return (q, wire, taste) if s.mine is None else (s.mine, torch.where((s.mine % 2 == 1)[:, None], s.cross, L.ENDS[0][None]), taste)
        return q // 2 * 2 + s.q % 2, s.wire, taste
    mine = None
@torch.no_grad()
def live(p, opts, n, seed, how, every=8, T=128):
    """n lives in each of the 18 kinds -> wrong, rested (18 x n x 16 x 8)"""
    N = 18 * n; g = torch.Generator(device=DEV).manual_seed(seed); pre = torch.Generator(device=DEV).manual_seed(seed + 77); kind = torch.arange(18).repeat_interleave(n); cross = L.ENDS[1 + torch.randint(0, 23, (N,), generator=pre)]
    w = type('X', (Rooms,), dict(mine=kind, cross=cross))(N, g, True, lawless=how == 'new law'); assert bool((w.q == kind).all()); st = J.fresh(1, N, opts=opts); felt = torch.zeros(N, 17); i = torch.arange(N); wrong, rest = [], []; V = lambda x: x.view(1, N, *x.shape[1:]).float(); lam, bel = torch.rand(N, generator=pre) < .5, torch.rand(N, generator=pre) < .5
    for t in range(T):
        w.sense(); d = w.door; w.store = torch.where(d, .5, w.store); lam, bel = lam ^ (torch.rand(N, generator=pre) < .15), bel ^ (torch.rand(N, generator=pre) < .15); lamp, sound = (lam.float(), w.tones[i, bel.long()]) if how == 'false signs' else (w.lamp, w.sound)
        if how == 'forgotten':
            new = J.fresh(1, N, opts=opts); new = (*new[:3], st[3], *new[4:]) if opts & 1 else (*new[:-1], st[-1]) if opts & J.LEAD else new; st = tuple(torch.where(d.view(1, N, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, st)); felt = torch.where(d[:, None], 0., felt)
        look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(lamp), V(sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, w.savour if opts & J.TASTE else r, al); led = st[3].view(N, A, A); led[i, a] = torch.eye(A)[e]; wrong.append(~ok); rest.append(e == K)
    assert bool(w.alive.all()); f = lambda z: torch.stack(z, 1).view(18, n, T // 8, 8).float(); return f(wrong), f(rest)
def over(x, kinds):      # x: 18 x n, one number a life -> mean over the kinds, chance error
    z = x[list(kinds)]; return float(z.mean()), float((z.var(1) / z.shape[1]).sum() ** .5 / len(z))
def read(f, opts, n, seed):
    p = J.load([f]); R = {h: live(p, opts, n, seed, h) for h in HOW}; W = {h: R[h][0].sum(3) for h in HOW}; late, early = (lambda x: x[:, :, 8:].mean(2)), (lambda x: x[:, :, 1:4].mean(2)); out = dict(file=os.path.basename(f)[:-3], gifts=opts, lives_a_kind=n, seed=seed); sets = dict(never=NEVER, lived=LIVED, all=tuple(range(18)))
    for nm, ks in sets.items():
        a, b = over(late(W['forgotten']) - late(W['plain']), ks), over(late(W['new law']) - late(W['plain']), ks); a2, b2 = over(early(W['forgotten']) - early(W['plain']), ks), over(early(W['new law']) - early(W['plain']), ks)
        out[nm] = dict(room1=over(W['plain'][:, :, 0], ks), rooms2_4=over(early(W['plain']), ks), late=over(late(W['plain']), ks), late_forgotten=over(late(W['forgotten']), ks), late_new_law=over(late(W['new law']), ks), over_forgetting=a, over_new_law=b, carried=min(a, b), carried2_4=min(a2, b2), over_forgetting2_4=a2, growth_forgetting=(g1 := over((late(W['forgotten']) - late(W['plain'])) - (early(W['forgotten']) - early(W['plain'])), ks)), growth_new_law=(g2 := over((late(W['new law']) - late(W['plain'])) - (early(W['new law']) - early(W['plain'])), ks)), growth=min(g1, g2), room1_less_late=over(W['plain'][:, :, 0] - late(W['plain']), ks), each_room=[round(float(x), 3) for x in W['plain'][list(ks)].mean((0, 1))])
    out['groups'] = {g: dict(room1=over(W['plain'][:, :, 0], ks), late=over(late(W['plain']), ks), over_forgetting=over(late(W['forgotten']) - late(W['plain']), ks), over_new_law=over(late(W['new law']) - late(W['plain']), ks), signs_heeded=over(late(W['false signs']) - late(W['plain']), ks)) for g, ks in GROUPS.items()}
    look = lambda h, k, r: [round(float(x), 3) for x in R[h][0][k][:, r].mean((0, 1))]; out['place_lands_look_by_look'] = {'room 1': look('plain', 6, slice(0, 1)), 'rooms 2-4': look('plain', 6, slice(1, 4)), 'rooms 9-16': look('plain', 6, slice(8, 16)), 'rooms 9-16 forgotten': look('forgotten', 6, slice(8, 16)), 'rooms 9-16 new law': look('new law', 6, slice(8, 16))}
    out['signs'] = over(late(W['false signs']) - late(W['plain']), GROUPS['thing_sign'] + GROUPS['taste_sign']); out['rests'] = float(R['plain'][1].mean()); out['by_kind'] = {q: [round(float(W['plain'][q][:, 0].mean()), 2), round(float(late(W['plain'])[q].mean()), 2), round(float(late(W['forgotten'])[q].mean()), 2), round(float(late(W['new law'])[q].mean()), 2)] for q in range(18)}; return out
s = lambda x: '%.2f' % x[0]; d = lambda x: '%+.2f' % x[0]
def show(r):
    z, l, a = r['never'], r['lived'], r['all']; c = r['place_lands_look_by_look']
    return f"{r['file']:16s} {r['gifts']:>8d} | never lived: room 1 {s(z['room1'])} rooms 2-4 {s(z['rooms2_4'])} rooms 9-16 {s(z['late'])} (forgotten {s(z['late_forgotten'])}, new law {s(z['late_new_law'])}) carried {d(z['carried'])} | lived: {s(l['room1'])} {s(l['rooms2_4'])} {s(l['late'])} carried {d(l['carried'])} | all: carried {d(a['carried'])} (rooms 2-4 {d(a['carried2_4'])}) growth {d(a['growth'])} (over forgetting {d(a['growth_forgetting'])}, over a new law {d(a['growth_new_law'])}; never lived {d(z['growth'])}) | " + ' '.join(f"{g} {d(x['over_forgetting'])}" for g, x in r['groups'].items()) + f" | signs {d(r['signs'])} | third look, place lands: {c['room 1'][2]:.2f} {c['rooms 2-4'][2]:.2f} {c['rooms 9-16'][2]:.2f} (forgotten {c['rooms 9-16 forgotten'][2]:.2f}, new law {c['rooms 9-16 new law'][2]:.2f}) | rests {r['rests']:.3f}"
if __name__ == '__main__':
    n, seed, dst = int(ARG[0]), int(ARG[1]), ARG[2]; All = []
    for a in ARG[3:]: f, o = a.rsplit(':', 1); t0 = time.time(); r = read(f, int(o), n, seed); All.append(r); Path(dst).write_text(json.dumps(All), encoding='utf-8'); print(show(r), f'({time.time() - t0:.0f} s)', flush=True)
