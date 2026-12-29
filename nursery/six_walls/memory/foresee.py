"""(seat 기억, 12-30 07:10, wall 6; processor only) Does she foresee better than she acts?  J.beat says at every look what each of the four acts would feel like (fo).  'No act ever listens to that foresight, it is a scaffold of the rearing' (lead, kept_engine.py), and what a day teaches comes nearly all through the lessons of worth and of feeling, hardly through the surprise of an act (steady_check.txt: .6 % of its push comes again).
So: at every look the exam asks about, had she to take one of the three things: the one she leans to (policy) ; the one she foresees to feel best ; both together (leaning + B x foresight).   If foresight knows more than the hand does, the hand can be taught by it: a teacher she has with her, without waiting for luck.
python foresee.py KINDS LIVES SHEET FILE[:copies] ..      environment as the brains lived"""
import sys, os; ARG = sys.argv[1:]; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 3))); torch.set_grad_enabled(False); OP, A, DEV = gift.OP, I.A, I.DEV; KINDS, N, SHEET = ARG[0], int(ARG[1]), int(ARG[2]); BETA = (0., .1, .3, 1., 3., 1e6); assert not set(KINDS) & set('CESc7z'); base = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'])
def brains(f):
    f, *c = f.split(':'); z = torch.load(f, map_location='cpu', weights_only=False)
    if not isinstance(z, list): p = J.load([f]); p['bank.trust'][:, 0] = float(np.log(.3)); return [(os.path.basename(f)[-12:-3], p)]
    out = []
    for i in ([int(x) for x in c[0].split(',')] if c else range(len(z))): p = {k: (z[i][k][None].float().clone() if k in z[i] else v.clone()) for k, v in base.items()}; p['bank.trust'][:, 0] = float(np.log(.3)); out.append((os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f)[:-3] + f':{i}', p))
    return out
for f in ARG[3:]:
    for name, p in brains(f):
        say = []
        for k in KINDS:
            g = torch.Generator(device=DEV).manual_seed(SHEET + ord(k)); w = I.WORLDS[k](N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; V = lambda x: x.view(1, N, *x.shape[1:]).float(); st = J.fresh(1, N, opts=OP); felt = torch.zeros(N, 17); S = torch.zeros(len(BETA) + 3); fl = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N)
            for t in range(64):
                w.sense(); al = w.alive.float(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8); lg, _, fo, st = J.beat(p, V(look), V(w.store.float()), V(fl(w.lamp)), V(snd), V(felt), st, OP); lg, fo = lg.reshape(N, A), fo.reshape(N, A); a = lg.argmax(1); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N,), 3); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A).expand(N, A); lp = lg.log_softmax(1)
                r, e, ok, pr, _ = w.step(a); pr = pr.float(); on = pr * (best < 3).float()
                for i, b in enumerate(BETA): q = (lp + b * fo) if b < 1e5 else fo; S[i] += ((W.gather(1, q.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0] == best).float() * on).sum()
                S[-3] += on.sum(); S[-2] += (ok.float() * pr).sum(); S[-1] += pr.sum(); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
            say.append((S[:len(BETA)] / S[-3]).tolist() + [float(S[-2] / S[-1])])
        m = torch.tensor(say); print(f'{name:16s} | ' + ' | '.join(f'{k} right %.2f  leaning %.2f  +.1 %.2f  +.3 %.2f  +1 %.2f  +3 %.2f  foresight alone %.2f' % (x[-1], *x[:-1]) for k, x in zip(KINDS, say)) + ' | mean: leaning %.3f  +.1 %.3f  +.3 %.3f  +1 %.3f  +3 %.3f  foresight %.3f' % tuple(m[:, :-1].mean(0).tolist()), flush=True)
