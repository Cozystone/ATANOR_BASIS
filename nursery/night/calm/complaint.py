"""(lead, 12-30 06:24) What does the lesson 'what will this touch feel like' complain about?  Brain still, nothing learnt, processor only.
The home child's brain lives at home (its own memory, belly .05 a look) and, for comparison, in rooms of childhood and in new kinds (visits of 64 looks, uncut).  At every look: what it foretold for the act it did (f), what came (ten times the savour), and what was touched.
Read: the error by what was touched ; how much of the squared error is only a mean by kind of touch, one number each (what a last layer could mend by itself without the thought being moved) ; the rest.
python night/calm/complaint.py LIVES LOOKS SEED"""
import sys, os; ARG = sys.argv[1:]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', 'WORK/life_home/rooms']; sys.argv = ['x', '-']
import torch, numpy as np; torch.set_num_threads(int(os.environ.get('THREADS', 4))); torch.set_grad_enabled(False)
import plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, home_room as H
N, LOOKS, SEED = [int(x) for x in ARG]; OP = 1901858568; P = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False)
def live(kinds, home, warm=0):
    g = torch.Generator().manual_seed(SEED); torch.manual_seed(SEED); st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']) if home else J.fresh(1, N, opts=OP); store = torch.full((N,), float(Z['store']) if home else .5); felt = Z['felt'].float().reshape(1, -1).repeat(N, 1) if home else torch.zeros(N, 17); out = []; t = 0; v = 0
    while t < LOOKS:
        k = kinds[v % len(kinds)]; w = I.WORLDS[k](N, g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store.clone(); v += 1
        if hasattr(w, 'came'):
            w.came(torch.arange(N))
            if v == 1: w.role[:], w.o[:], w.mean[:], w.heard[:] = Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard'])
        for _ in range(64):
            w.sense(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(N); al = w.alive.float(); sto = w.store.float(); lg, val, fo, st = J.beat(P, look[None], sto[None], lamp[None], snd[None], felt[None], st, OP); lp = lg.reshape(N, 4).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N,), -1)
            r, e, ok, pr, _ = w.step(a); s = (w.savour if hasattr(w, 'savour') else r).float(); f = fo.reshape(N, 4).gather(1, a[:, None])[:, 0]; out.append(torch.stack([f, 10 * s, a.float(), e.float(), sto, st[0][0].norm(dim=1), (e == best).float()], 1)); felt = J.felt_of(look, e, a, s, al); t += 1
        store = w.store.float()
    return torch.stack(out, 1)
print('what the foretelling of a touch gets wrong ; f: foretold for the act done, came: ten times what the body got', flush=True)
for name, kinds, home in (('at home, its own memory', '^', True), ('childhood', 'yIL892ADGHKNPRJm', False), ('new: k', 'k', False), ('new: p', 'p', False), ('new: l', 'l', False), ('new: w', 'w', False)):
    q = live(kinds, home).reshape(-1, 7); f, c, a, e, sto = q[:, :5].T; er = f - c; tot = float((er ** 2).mean()); kind = torch.where(e == 3, 3, torch.where(c > .05, 0, torch.where(c < -.05, 2, 1))); rows = []
    ex = torch.zeros_like(er)
    for j, nm in enumerate(('fed', 'nothing', 'hurt', 'still')):
        m = kind == j
        if m.any(): ex[m] = er[m].mean(); rows.append(f'{nm} {float(m.float().mean()):.2f}: foretold {float(f[m].mean()):+.2f} came {float(c[m].mean()):+.2f} error {float(er[m].mean()):+.2f} +-{float(er[m].std()):.2f}')
    # what one straight line in what it foretold itself could mend (a scale and a shift of the last layer)
    A_ = torch.stack([f, torch.ones_like(f)], 1); b_ = torch.linalg.lstsq(A_, c[:, None]).solution; lin_ = float(((A_ @ b_)[:, 0] - c).pow(2).mean())
    print(f'{name:26s} mean square {tot:.3f} | its own mean only (one number) {float(er.mean() ** 2) / tot:.2f} of it | a scale and a shift of the foretelling would leave {lin_ / tot:.2f} (scale {float(b_[0]):.2f}, shift {float(b_[1]):+.2f}) | ' + ' ; '.join(rows), flush=True)
