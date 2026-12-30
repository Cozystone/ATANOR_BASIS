"""why_rest.py LIVES KINDS [BIRTH]   (seat 기억, 12-30 09:52 ; the lead's question of 09:47)   WHY DOES SHE REST IN THE STAIRS: because her belly is full, or because she does not know?   Processor, links as born.
1  as she lives: how often she rests, by how full she is and by whether she would pick rightly if she had to (she does not know that ; we do)
2  by hand: what she FEELS of her belly is held at one height for the whole visit (the room goes on as it goes): rests, and what she knows in the second half (had she to pick).  If the resting goes when she feels hungry, it is the belly ; if it stays, it is not knowing."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', 'night/strict']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 3))); torch.set_grad_enabled(False); OP, A, D = gift.OP, I.A, J.D; N, KINDS, BIRTH = int(ARG[0]), ARG[1], ARG[2] if len(ARG) > 2 else '4286'; assert not set(KINDS) & set('CESlzc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲㊆㊇㊈㊉㊊㊋㊌㊍㊎㊏㊐㊑㊒')
f = f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt' if BIRTH.isdigit() else BIRTH.split(':')[0]
if BIRTH.isdigit(): p = J.load([f])
else: import own_cpu, two_counts as T2; own_cpu.mend(T2); z = torch.load(f, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([f]); p = T2.E.named(z[[int(BIRTH.split(':')[1])]])
p = {k: v.float() for k, v in p.items()}; p['bank.trust'][:, 0] = float(np.log(.3)); fl = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N)
def live(k, hold=None):
    w = I.WORLDS[k](N, torch.Generator().manual_seed(515190 + ord(k)), True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; st = J.fresh(1, N, opts=OP); felt = torch.zeros(N, 17); Z = []
    for t in range(64):
        w.sense(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8); al = w.alive.float(); b = w.store.float(); lg, _, _, st = J.beat(p, look[None], (b if hold is None else torch.full_like(b, hold))[None], fl(w.lamp)[None], snd[None], felt[None], st, OP); lg = lg.reshape(N, A); a = lg.argmax(1); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N,), 3); wire = w.wire.clone() if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A).expand(N, A); pick = wire.gather(1, lg.masked_fill(wire == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al); Z.append(torch.stack([b, (wire.gather(1, a[:, None])[:, 0] == 3).float(), (pick == best).float(), (best < 3).float() * al, torch.full_like(b, t), pr.float()], 1))
    return torch.stack(Z)      # looks lives (belly, rests, would be right, there is a good one, look, asked)
t0 = time.time(); print('birth', BIRTH, 'lives', N, flush=True); m = lambda x, o: float((x * o).sum() / o.sum()) if float(o.sum()) > 20 else float('nan')
for k in KINDS:
    Z = live(k); b, rest, right, on, t, ask = Z.unbind(2); q = on * ask; cuts = [(0, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.01)]
    print(f'{k} as she lives: rests {m(rest, on):.2f} (looks 1-16 {m(rest, on * (t < 16)):.2f}, 17-32 {m(rest, on * (t >= 16) * (t < 32)):.2f}, 33-64 {m(rest, on * (t >= 32)):.2f}) | would be right {m(right, q):.3f}\n   by belly: ' + ' | '.join(f'{lo:.2f}-{hi if hi <= 1 else 1:.2f}: {m(on * (b >= lo) * (b < hi), on):.2f} of the looks, rests {m(rest, on * (b >= lo) * (b < hi)):.2f} (when she would be right {m(rest, right * on * (b >= lo) * (b < hi)):.2f}, wrong {m(rest, (1 - right) * on * (b >= lo) * (b < hi)):.2f})' for lo, hi in cuts), flush=True)
    out = []
    for h in (.3, .6, .8, .9, 1.): Z = live(k, h); b, rest, right, on, t, ask = Z.unbind(2); out.append(f'feels {h:.1f}: rests {m(rest, on):.2f}, right {m(right, on * ask):.3f}')
    print('   by hand: ' + ' | '.join(out) + f'   ({time.time() - t0:.0f} s)', flush=True)
