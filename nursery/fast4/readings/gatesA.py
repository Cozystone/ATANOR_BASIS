# how long do the sheets keep, how firmly are they written, and what does the second sheet say of the thing just eaten?   python tmp/g3lead/gatesA.py N SEED ROOM FILE:OPTS ..
import sys, os; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast4'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']; _c = os.getcwd()
import torch, plain_5 as J
from plain_5 import I, DEV, A, L, lin
n, seed, room = int(ARGS[0]), int(ARGS[1]), ARGS[2]
for x in ARGS[3:]:
    f, o = x.rsplit(':', 1); o = int(o); p = J.load([os.path.join(_c, f)]); g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = 0. if room == 'H' else .2; w = I.WORLDS[room](n, g, True); V = lambda y: y.view(1, n, *y.shape[1:]).float(); st = J.fresh(1, n, opts=o); felt = torch.zeros(n, 17, device=DEV); G, Kp = [], []; i = torch.arange(n, device=DEV)
    with torch.no_grad():
        for t in range(L):
            w.sense(); look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, o); a = lg.reshape(n, A).argmax(1); gg, kk = lin(p, 'gate', st[0]).sigmoid().unbind(2); r, e, ok, pr, _ = w.step(a); on = felt[:, 8 + 3] < .5
            if t > 8: G.append((2 * gg[0])[(al > 0)]); Kp.append(kk[0][(al > 0)])
            felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); led[i[al > 0], a[al > 0]] = torch.eye(A, device=DEV)[e[al > 0]]
    I.Base.floor = 0.; G, Kp = torch.cat(G), torch.cat(Kp); q = lambda z: ' '.join('%.3f' % float(z.quantile(v)) for v in (.1, .5, .9)); print(room, f.split('/')[-1][:-3], o, '| written (0..2) 10/50/90%', q(G), '| kept a beat 10/50/90%', q(Kp), '| half gone after %.1f beats' % (float(torch.log(torch.tensor(.5))) / float(Kp.clamp(1e-6, .999999).log().mean())), flush=True)
