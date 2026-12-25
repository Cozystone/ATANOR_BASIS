"""critic: is a new room really LEARNT faster?  Share wrong at look 1, 2 .. 8 of a room: room 1 | rooms 2-4 | rooms 9-16 | rooms 9-16 with the law new at every door (hands stay) | rooms 9-16 of the same life wiped at the doors.  Straight-handed lands only (nothing to be learnt about the hands), belly .5 at every door.
   python within_room.py N SEED FILE:GIFTS .."""
import sys; from infants import *
@torch.no_grad()
def curve(p, opts, n, seed, how, kinds):
    g = torch.Generator(device=DEV).manual_seed(seed); w = WVH(n, g, True, only=kinds, lawless=False); w.stay = True
    if how == 'newlaw': w.lawless = True; w.pool = torch.arange(0, 18, 2)
    st = J.fresh(1, n, opts=opts); felt = torch.zeros(n, 17); i = torch.arange(n); wrong, qs = [], []; V = lambda x: x.view(1, n, *x.shape[1:]).float()
    for t in range(128):
        w.sense(); w.store = torch.where(w.door, .5, w.store); qs.append(w.q.clone())
        if how == 'wiped':
            new = J.fresh(1, n, opts=opts); d = w.door.view(1, n); new = new[:3] + ((st[3],) if opts & 1 else (new[3],)); st = tuple(torch.where(d.view(1, n, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, st)); felt = torch.where(w.door[:, None], 0., felt)
        look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts, el=None); a = lg.reshape(n, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A)[e[on]]; wrong.append(~ok)
    return torch.stack(wrong, 1).view(n, 16, 8).float(), torch.stack(qs, 1).view(n, 16, 8)
row = lambda x: ' '.join('%.2f' % float(v) for v in x)
n, seed = int(sys.argv[1]), int(sys.argv[2])
for a in sys.argv[3:]:
    f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; p = J.load([f]); print('\n==', os.path.basename(f)[:-3], gifts)
    for nm, ks in (('place, no sign', [6]), ('thing, no sign', [0]), ('all nine straight lands', list(range(0, 18, 2)))):
        x, _ = curve(p, int(gifts), n, seed, 'plain', ks); z, _ = curve(p, int(gifts), n, seed, 'wiped', ks); y, qy = curve(p, int(gifts), 3 * n, seed, 'newlaw', ks if len(ks) > 1 else list(range(0, 18, 2))); m = torch.isin(qy[:, 8:, 0], torch.tensor(ks))
        print(f'  {nm:24s} room 1 {row(x[:, 0].mean(0))} | 2-4 {row(x[:, 1:4].mean((0, 1)))} | 9-16 {row(x[:, 8:].mean((0, 1)))} | law new {row(y[:, 8:][m].mean(0))} | wiped {row(z[:, 8:].mean((0, 1)))}', flush=True)
