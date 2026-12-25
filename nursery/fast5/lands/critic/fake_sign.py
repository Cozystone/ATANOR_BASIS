"""critic: does an infant heed the lamp and the bell?  The same lives twice: once as they are, once the infant sees a lamp and hears a bell that flicker by themselves and have nothing to do with the real ones.  Exam form, belly .5 at every door, straight and crossed hands alike.
   python fake_sign.py N SEED FILE:GIFTS .."""
import sys; from infants import *
@torch.no_grad()
def live3(p, opts, n, seed, fake):
    g = torch.Generator(device=DEV).manual_seed(seed); w = WVH(n, g, True, only=list(range(18))); q = w.q.clone(); st = J.fresh(1, n, opts=opts); felt = torch.zeros(n, 17); i = torch.arange(n); wrong = []; V = lambda x: x.view(1, n, *x.shape[1:]).float(); h = torch.Generator().manual_seed(seed + 9); fl, fb = torch.rand(n, generator=h) < .5, torch.rand(n, generator=h) < .5
    for t in range(128):
        w.sense(); w.store = torch.where(w.door, .5, w.store); fl = fl ^ (torch.rand(n, generator=h) < .15); fb = fb ^ (torch.rand(n, generator=h) < .15); lamp, sound = (fl.float(), w.tones[i, fb.long()]) if fake else (w.lamp, w.sound)
        look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(lamp), V(sound), V(felt), st, opts, el=None); a = lg.reshape(n, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A)[e[on]]; wrong.append(~ok)
    return torch.stack(wrong, 1).view(n, 16, 8).float().sum(2)[:, 8:].mean(1), q
n, seed = int(sys.argv[1]), int(sys.argv[2])
for a in sys.argv[3:]:
    f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; p = J.load([f]); (x, q), (y, _) = live3(p, int(gifts), n, seed, False), live3(p, int(gifts), n, seed, True); print(f'{os.path.basename(f)[:-3]:18s} rooms 9-16, false signs less true signs (above 0: the signs are heeded):', ' | '.join(f'{nm} {pm((y - x)[torch.isin(q, torch.tensor(ks))])}' for nm, ks in (('no sign', (0, 1, 6, 7, 12, 13)), ('thing+sign', (2, 3, 4, 5)), ('place+sign', (8, 9, 10, 11)), ('taste+sign', (14, 15, 16, 17)))), flush=True)
