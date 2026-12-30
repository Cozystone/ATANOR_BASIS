"""trust_price.py STEPS N BIRTH OUT KINDS;KINDS;..  [ASKED]     (seat 기억, 12-30 09:32 ; the lead's question of 09:18)   WHAT ARE THE FORTY-NINE NUMBERS WORTH THAT SAY HOW SHE LEARNS?   Processor only.
bank.trust (17), bank.old (2), pair.trust (10): how much every voice of her memory is believed, and how sharply those are heard that foretold well.  pair.pace (20): how fast the board of pairs writes and lets go.  Thirty of them were never taught: put in by hand with the board, all alike.  All of them stand still while she lives.
A ceiling, not a way of growing up: every other link stands still, and only these are fitted, with a teacher who knows the right thing (cross entropy at the looks the exam asks about, had she to take one of the three), on fresh visits without end.  If even so nothing is gained, the door is not here.
One copy for every list of kinds (';' between them), all fitted side by side ; every visit begins with an empty mind, the acts are drawn from her own chances.  KINDS/a fits only the habit (whom she believes before anything is known: bank.trust but its first, bank.old, pair.trust), KINDS/b only the sharpness (bank.trust's first number: how quickly the voice that foretold well is heard above the others), KINDS/c only the pace of writing (pair.pace) ; the lead and na, 09:26.   Asked afterwards on other sheets: NEW every visit from an empty mind ; ON eight visits of the kind in a row, from the third on.
The voices' belief is cut out of the slope in plain_5.as_one (.detach()) ; here the same function without the cut."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 6))); OP, A, D = gift.OP, I.A, J.D; STEPS, N, BIRTH, OUT, MIX = int(ARG[0]), int(ARG[1]), ARG[2], ARG[3], ARG[4].split(';'); ASKED = ARG[5] if len(ARG) > 5 else 'wp㊁㊃㊅㊀'; CHILD = 'yIL892ADGHKNPRJm'; assert not set(''.join(x.split('/')[0] for x in MIX if x != 'childhood') + ASKED) & set('CESlzc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲'); PART = [x.split('/')[1] if '/' in x else 'abc' for x in MIX]; TITLE = MIX[:]; MIX = [CHILD if x == 'childhood' else x.replace('+', CHILD) for x in (y.split('/')[0] for y in MIX)]
NAMES = ('bank.trust', 'bank.old', 'pair.trust', 'pair.pace'); RATE = float(os.environ.get('RATE', .03)); GROUPS = int(os.environ.get('GROUPS', 4)); fl = lambda a, n: a.float() if torch.is_tensor(a) else torch.zeros(n); base = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt']); base['bank.trust'][:, 0] = float(np.log(.3))
def as_one(p, Lr, Fe):      # plain_5.as_one without the cut at its end
    ln = torch.cat([p['bank.trust'][:, None, 1:], p['pair.trust'][:, None]], 2); s = p['bank.trust'][:, None, :1].exp(); own = (-p['bank.old'][:, None, :1].exp() * Lr[..., :16] + ln[..., :16]).softmax(2); z = torch.cat([ln - s * Fe[..., :J.GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., J.GV:]], 2).softmax(2); return torch.cat([z[..., :16] + z[..., J.GV:] * own, z[..., 16:J.GV]], 2), own
cut = J.as_one; REST = [0.]      # how often she rested at the looks the exam asks about, in the visit just gone (na, 09:25: taught not to rest, the stairs rise by .04 of themselves ; so what rises must be read beside this)
def visit(p, W, st, felt, draw=None):      # W: for every copy a list of rooms, all together n lives ; draw: a Generator, the acts are drawn from her own chances ; None: what she leans to most.  -> loss, right, asked, state, felt
    M = len(W); n = sum(x.wide for x in W[0]); NN = M * n; flat = [x for w in W for x in w]; q = lambda x: x.view(M, n, *x.shape[1:]); loss = hit = tot = still = 0.
    for t in range(64):
        for x in flat: x.sense()
        look = torch.cat([x.look.float() for x in flat]); snd = torch.cat([x.sound.float() if torch.is_tensor(x.sound) else torch.zeros(x.wide, 8) for x in flat]); lamp, bl, al = torch.cat([fl(x.lamp, x.wide) for x in flat]), torch.cat([x.store.float() for x in flat]), torch.cat([x.alive.float() for x in flat]); lg, _, _, st = J.beat(p, q(look), q(bl), q(lamp), q(snd), q(felt), st, OP); lg = lg.reshape(NN, A); a = lg.detach().argmax(1) if draw is None else torch.multinomial(lg.detach().softmax(1), 1, generator=draw)[:, 0]; r_, e_, b_, w_, o_ = [], [], [], [], []; i = 0
        for x in flat: b_.append(x.best.clone() if torch.is_tensor(getattr(x, 'best', None)) else torch.full((x.wide,), 3)); w_.append(x.wire.clone() if torch.is_tensor(getattr(x, 'wire', None)) else torch.arange(A).expand(x.wide, A)); r, e, ok, pr, _ = x.step(a[i:i + x.wide]); i += x.wide; o_.append(pr.float()); r_.append((x.savour if hasattr(x, 'savour') else r).float()); e_.append(e)
        best, wire = torch.cat(b_), torch.cat(w_); on = torch.cat(o_) * (best < 3).float(); could = lg.masked_fill(wire == 3, -1e9).log_softmax(1); right = (wire == best[:, None]) & (wire != 3); on = on * right.any(1).float(); loss = loss - (torch.logsumexp(could.masked_fill(~right, -1e9), 1).clamp(min=-12) * on).view(M, n).sum(1); hit = hit + ((wire.gather(1, could.argmax(1, keepdim=True))[:, 0] == best).float() * on).view(M, n).sum(1); tot = tot + on.view(M, n).sum(1); still = still + ((wire.gather(1, a[:, None])[:, 0] == 3).float() * on).view(M, n).sum(1); felt = J.felt_of(look, torch.cat(e_), a, torch.cat(r_), al)
    REST[0] = still; return loss, hit, tot, st, felt
def room(k, n, seed): x = I.WORLDS[k](n, torch.Generator().manual_seed(seed), True); x.floor, x.harm, x.room, x.wide = .2, 1., k, n; return x
@torch.no_grad()
def ask(p, kinds, n, visits, sheet, on=True):      # every copy meets the same rooms
    M = len(p['bank.trust']); new = lambda: (J.fresh(M, n, opts=OP), torch.zeros(M * n, 17)); out = {}; REST_ = out['rests'] = {}
    for k in kinds:
        go = lambda st, felt, v: visit(p, [[room(k, n, sheet + 1000 * ord(k) + v)] for _ in range(M)], st, felt); h, t, r = 0., 0., 0.
        for v in range(2, visits): _, a, b, _, _ = go(*new(), v); h, t, r = h + a, t + b, r + REST[0]
        out[k, 'new'] = h / t; REST_[k, 'new'] = r / t
        if on:
            s, h, t, r = new(), 0., 0., 0.
            for v in range(visits):
                _, a, b, *s = go(*s, v)
                if v > 1: h, t, r = h + a, t + b, r + REST[0]
            out[k, 'on'] = h / t; REST_[k, 'on'] = r / t
    return out
def table(p, say): t0 = time.time(); z = ask(p, ASKED, int(os.environ.get('ASKLIVES', 120)), 8, 515190); c = ask(p, CHILD, int(os.environ.get('CHILDLIVES', 60)), 5, 515150, False); c_ = torch.stack([c[k, 'new'] for k in CHILD]).nan_to_num(0.); print(f'-- {say} ({time.time() - t0:.0f} s)', flush=True); [print(f'   {k} {w:3s} ' + ' '.join(f'{float(x):.3f}' for x in z[k, w]) + ' | rests ' + ' '.join(f'{float(x):.2f}' for x in z['rests'][k, w]), flush=True) for k in ASKED for w in ('new', 'on')]; print('   childhood ' + ' '.join(f'{float(x):.3f}' for x in c_.mean(0)), flush=True); return z, c_
M = len(MIX); p = {k: v.float().expand(M, *v.shape[1:]).clone() for k, v in base.items()}; p1 = {k: v.float() for k, v in base.items()}
print(time.strftime('%m-%d %H:%M'), 'birth', BIRTH, 'fitted in', TITLE, 'steps', STEPS, 'visits a step', N, 'rate', RATE, flush=True); torch.set_grad_enabled(False); b0, c0 = table(p1, 'as born')
MASK = {k: torch.zeros_like(p[k]) for k in NAMES}
for m, x in enumerate(PART):
    if 'a' in x: MASK['bank.trust'][m, 1:], MASK['bank.old'][m], MASK['pair.trust'][m] = 1., 1., 1.
    if 'b' in x: MASK['bank.trust'][m, 0] = 1.
    if 'c' in x: MASK['pair.pace'][m] = 1.
J.as_one = as_one; phi = {k: p[k].clone().requires_grad_() for k in NAMES}; opt = torch.optim.Adam(list(phi.values()), lr=RATE); g = torch.Generator().manual_seed(int(BIRTH) + 9); t0 = time.time(); said = []
for u in range(STEPS):
    torch.set_grad_enabled(True); W = [[room(x[(u * GROUPS + j) % len(x)], N // GROUPS, 7000000 + u * 100 + j) for j in range(GROUPS)] for x in MIX]; loss, h, t, _, _ = visit({**p, **phi}, W, J.fresh(M, N, opts=OP), torch.zeros(M * N, 17), g); (loss / t.clamp(min=1)).sum().backward(); torch.set_grad_enabled(False)
    for k, v in phi.items(): v.grad.nan_to_num_(0., 0., 0.); v.grad *= MASK[k]; n_ = v.grad.flatten(1).norm(dim=1).view(-1, *[1] * (v.dim() - 1)); v.grad *= (1. / (n_ + 1e-6)).clamp(max=1.)
    opt.step(); opt.zero_grad(); said.append((loss / t.clamp(min=1), h / t.clamp(min=1)))
    if u in (0, 4) or (u + 1) % 40 == 0: k_ = said[-40:]; print(f'   step {u + 1}: miss ' + ' '.join(f'{float(x):.3f}' for x in torch.stack([a for a, _ in k_]).nanmean(0)) + ' | right ' + ' '.join(f'{float(x):.3f}' for x in torch.stack([b for _, b in k_]).nanmean(0)) + f' | {time.time() - t0:.0f} s', flush=True)
J.as_one = cut; q = {**p, **{k: v.detach() for k, v in phi.items()}}; torch.save([{k: v[m].detach().clone() for k, v in phi.items()} for m in range(M)], OUT); b1, c1 = table(q, 'fitted')
print('== gained over birth, a column for every list of kinds:', ' | '.join(TITLE))
for k in ASKED: print(f'   {k} ' + ' | '.join(f'{w} ' + ' '.join(f'{float(x - b0[k, w][0]):+.3f}' for x in b1[k, w]) for w in ('new', 'on')))
d = c1 - c0; print('   childhood ' + ' '.join(f'{float(x):+.3f}' for x in d.mean(0)) + ' | worst ' + ' '.join(CHILD[int(d[:, m].argmin())] + f'{float(d[:, m].min()):+.2f}' for m in range(M)))
f2 = lambda v: ' '.join(f'{float(x):+.2f}' for x in v)
for m in range(M): print(f'   what became of them in {TITLE[m]}: how sharp {float(q["bank.trust"][m, 0]):+.2f} (born {float(p["bank.trust"][m, 0]):+.2f}) | old self {f2(q["bank.old"][m])} (born {f2(p["bank.old"][m])}) | sheets moved {f2((q["bank.trust"] - p["bank.trust"])[m, 1:])} | pairs {" ".join(J.PAT)}: believed {f2(q["pair.trust"][m])} ; write {f2(q["pair.pace"][m, 0])} ; keep {f2(q["pair.pace"][m, 1])}')
print(time.strftime('%m-%d %H:%M'), 'END', flush=True)
