"""critic: what does a childhood of 300 updates look like from inside?  Childhood rooms (5 to 11 s, twelve lived kinds), hunger 1.6 as reared, one look a second, 108 s (= 128 looks of .84 s on the average), strongest wish.  Half of the lives held at .2 or more.
 stake: how much more a right act would feel than a wrong one, at the belly it had (x 10, as felt).   python childhood.py N SEED FILE:GIFTS .."""
import sys; from infants import *
@torch.no_grad()
def child(p, opts, n, seed, hunger, secs=108):
    g = torch.Generator(device=DEV).manual_seed(seed); w = WVH(n, g, False, hunger=hunger); st = J.fresh(1, n, opts=opts); felt = torch.zeros(n, 17); i = torch.arange(n); V = lambda x: x.view(1, n, *x.shape[1:]).float(); wh = lambda s: 1 - (1 - s.clamp(0, 1)) ** 2; ok_, al_, room, stake, bel = [], [], [], [], []
    for t in range(secs):
        w.sense(); al = w.alive.float(); lg, _, _, st = J.beat(p, V(w.look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts, el=None); a = lg.reshape(n, A).argmax(1); s = w.store; d = .05 * hunger; up, dn = torch.maximum(s + .15 - d, w.floor), torch.maximum(s - .075 - d, w.floor); stake.append(10 * (wh(up) - wh(dn))); bel.append(s); al_.append(w.alive.clone()); room.append(w.room.clone())
        look = w.look; r, e, ok, pr, _ = w.step(a); ok_.append(ok); felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A)[e[on]]
    return [torch.stack(x, 1) for x in (ok_, al_, room, stake, bel)], w.fed
n, seed = int(sys.argv[1]), int(sys.argv[2])
for a in sys.argv[3:]:
    f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; p = J.load([f])
    for hunger in (1.6,):
        (ok, al, room, stake, bel), fed = child(p, int(gifts), n, seed, hunger); m = al; un = ~fed; late = room >= 9; f1 = lambda x, z: float(x[z].float().mean())
        print(f'{os.path.basename(f)[:-3]:16s} hunger {hunger}: wrong of 8 {8 * (1 - f1(ok, m)):.2f} | not held: alive at 32 s {float(al[un][:, 31].float().mean()):.2f}, 64 s {float(al[un][:, 63].float().mean()):.2f}, 108 s {float(al[un][:, -1].float().mean()):.2f} | share of all lived seconds that lie in room 9 or later {float((m & late).sum() / m.sum()):.2f}, of these in held lives {float((m & late & fed[:, None]).sum() / (m & late).sum()):.2f} | belly {f1(bel, m):.2f}, at .95 or more {f1(bel >= .95, m):.2f}, at the floor .2 {f1((bel < .201) & fed[:, None], m):.2f} | stake: belly under .35 {f1(stake, m & (bel < .35) & ~(fed[:, None] & (bel < .29))):.2f}, .35-.65 {f1(stake, m & (bel >= .35) & (bel < .65)):.2f}, .65-.9 {f1(stake, m & (bel >= .65) & (bel < .9)):.2f}, over .9 {f1(stake, m & (bel >= .9)):.2f}', flush=True)
