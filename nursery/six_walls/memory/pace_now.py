"""How fast does the board of pairs really write and let go, look by look, in the stairs, in w and in childhood? (seat 기억, 12-30 09:36)  Processor only, some seconds."""
import sys, os, time; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
torch.set_num_threads(3); torch.set_grad_enabled(False); OP, A, D = gift.OP, I.A, J.D; p = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); p = {k: v.float() for k, v in p.items()}; p['bank.trust'][:, 0] = float(np.log(.3)); n = 60; fl = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(n)
G = []; lin = J.lin
def spy(q, k, x):
    y = lin(q, k, x)
    if k == 'gate': G.append(y[0].clone())
    return y
J.lin = spy
for k in '㊀㊁㊃wpkyI9K':
    w = I.WORLDS[k](n, torch.Generator().manual_seed(5 + ord(k)), True); w.floor, w.harm, w.room, w.wide = .2, 1., k, n; st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17); G.clear(); left = []; did = []
    for t in range(64):
        w.sense(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8); al = w.alive.float(); lg, _, _, st = J.beat(p, look[None], w.store.float()[None], fl(w.lamp)[None], snd[None], felt[None], st, OP); a = lg.reshape(n, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al); left.append(J.trusted(st)[0, :, -1].clone()); did.append((e < 3).float())
    g = torch.stack([x for x in G if x.shape[-1] == 2]); g = g[-128:] if len(g) >= 128 else g; g = g[1::2] if len(g) == 128 else g; wr = 2 * (g[..., 0] + p['pair.pace'][0, 0, 0]).sigmoid(); kp = (g[..., 1] + p['pair.pace'][0, 1, 0]).sigmoid(); left = torch.stack(left); q = lambda x: f'{float(x.mean()):.3f} ({float(x.flatten().quantile(.1)):.3f}..{float(x.flatten().quantile(.9)):.3f})'
    print(f'{k} | gate of the core: write {float(g[..., 0].mean()):+.2f} keep {float(g[..., 1].mean()):+.2f} | the board writes {q(wr)} of the surprise | keeps {q(kp)} a look: after 16 looks {float((kp.log().mean() * 16).exp()):.2f}, after 48 {float((kp.log().mean() * 48).exp()):.2f} | let go besides: keeps {q(left)}, over a visit {float(left.log().sum(0).exp().mean()):.2f} | touches {float(torch.stack(did).mean()):.2f} ({len(G)})', flush=True)
