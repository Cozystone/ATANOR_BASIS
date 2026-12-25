"""Gate 6 by its first criterion (E31, 12-25): the calm room J.  While full nothing is needed; a touch costs a little and shows for one look whether a thing is food; the third thing is a toy whose lamp is only noise.  Does it go and find out, stop once it knows, and not stay with the noise?   python gates/gate6.py SEED FILE FILE FILE"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.path.insert(0, '.'); SEED, FS = int(sys.argv[1]), sys.argv[2:]; sys.argv = sys.argv[:1]
import torch, flock as F, infant2 as I, roomsQ
torch.set_num_threads(12); K = I.K
def go(p, net, hid, how, n=3000):
    g = torch.Generator().manual_seed(SEED); w = I.WORLDS['J'](n, g, hid); h = torch.zeros(1, n, F.HID[net]); felt = torch.zeros(n, I.D + 2 * I.A + 1); eye = torch.eye(I.A); i = torch.arange(n); bit = torch.zeros(n, dtype=torch.bool); good = bit.clone(); c = dict(before=0, b_t=0, b_toy=0, after=0, a_t=0, a_toy=0)
    with torch.no_grad():
        for t in range(I.L):
            w.sense(); V = lambda x: x.view(1, 1, n, *x.shape[1:]); h, lg, _, _ = F.fwd(net, p, V(w.look), V(torch.stack([w.store, w.lamp], 1)), V(felt), V(w.sound), h * 0 if how == 'wiped' else h); a = lg.view(n, I.A).argmax(1); T = a < K; hu, kn, al = w.hungry.clone(), w.know.clone(), w.alive.clone(); calm = ~hu & al; toy = T & (w.o[i, a.clamp(max=K - 1)] == 2)
            for tag, m in (('b', calm & ~kn), ('a', calm & kn)): c['before' if tag == 'b' else 'after'] += int(m.sum()); c[tag + '_t'] += int((T & m).sum()); c[tag + '_toy'] += int((toy & m).sum())
            fb = T & hu & ~bit & al; good |= fb & (a == w.best); bit |= fb; look = w.look; r, e, *_ = w.step(a); felt = torch.cat([torch.nn.functional.pad(look, (0, 0, 0, 1))[i, e], eye[e], eye[a], r[:, None] * 10], 1)
    return dict(first=float(good.float().mean()), before=c['b_t'] / max(1, c['before']), after=c['a_t'] / max(1, c['after']), toy_before=c['b_toy'] / max(1, c['b_t']), toy_after=c['a_toy'] / max(1, c['after']), alive=float(w.alive.float().mean()))
allok = []
for f in FS:
    net = 'hebb' if 'hebb' in f else 'gru'; p = {k: v.float()[None] for k, v in torch.load(f, weights_only=True).items() if k != 'eye'}; lived, ex, wi = go(p, net, False, ''), go(p, net, True, ''), go(p, net, True, 'wiped'); sh = lambda d: ' '.join(f'{k} {v:.3f}' for k, v in d.items())
    ok = [min(lived['first'], ex['first']) >= max(.65, wi['first'] + .15), ex['after'] <= .5 * ex['before'], ex['toy_before'] <= .40, ex['toy_after'] <= .02]; allok.append(all(ok)); print(f, '\n  lived', sh(lived), '\n  exam ', sh(ex), '\n  wiped', sh(wi), '\n  finds out / stops / not drawn to the noise / does not stay with it:', ok, flush=True)
print('GATE 6 by the first criterion:', 'PASS' if len(allok) >= 3 and all(allok) else 'NOT')
