"""teacher_price.py STEPS N BIRTH OUT "KINDS>LEFT/teacher;.."     (seat 기억, 12-30 10:20)   PRICE FIRST: CAN THIS BRAIN GET THE LAW OF THE STAIRS AT ALL, and how good must the teacher be?   Processor only ; not a way of growing up.
best_mind.py: who knows what a stair is, is right at .86 of looks 9-16 and at all of 33-64 in a stair never seen.  Living (stair768, 512 visits) taught the kind lived in (up to .96) and nothing of the others.  Two suspicions: the brain cannot hold the law, or the lesson says too little (one touch, good or not, and only as far as some ten looks ahead).
Every copy goes among five stairs, by lot, each visit from an empty mind, its acts drawn from its own chances ; every link moves but the forty-nine (Adam), through all 64 looks ; the sixth stair is only asked.      What it is told at every look (cross entropy, had she to take one of the three):
   /truth   which thing is the good one there.  The ceiling: a parent who knows everything.
   /later   what SHE HERSELF says at that look when she goes through the same visit once more, with all in mind that the first time left her ; and where she touched, what really came of it.  Nobody else's word: the second time teaches the first.
   KINDS = "many": every kind stairs_orders.py makes out of the open companies of clues, but those of the company left out (18 kinds instead of five): is it the NUMBER of kinds?
Asked on another sheet while she FEELS hungry (.3), had she to pick: looks 9-16 and 33-64, the stair left out and the mean of the five lived in, after so many visits."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
sys.path.append('../memory_seat'); import stairs_orders as SO
torch.set_num_threads(int(os.environ.get('TH', 6))); OP, A, D = gift.OP, I.A, J.D; STEPS, N, BIRTH, OUT = int(ARG[0]), int(ARG[1]), ARG[2], ARG[3]; ARMS = [(x.split('>')[0] if x.split('>')[0] != 'many' else SO.without(x.split('>')[1].split('/')[0]), x.split('>')[1].split('/')[0], x.split('/')[1]) for x in ARG[4].split(';')]; M = len(ARMS); SEEN = '㊀㊁㊂㊃㊄㊅'; assert all(set(a + b) <= set(SO.ALL + 'wprk') for a, b, _ in ARMS)
RATE, GROUPS, LIVES = float(os.environ.get('RATE', 5e-4)), int(os.environ.get('GROUPS', 4)), int(os.environ.get('ASKLIVES', 150)); READ = [int(x) for x in os.environ.get('READ', '24,72,160,240').split(',')]; fl = lambda a, n: a.float() if torch.is_tensor(a) else torch.zeros(n); base = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt']); base = {k: v.float() for k, v in base.items()}; base['bank.trust'][:, 0] = float(np.log(.3)); STILL = ('bank.trust', 'bank.old', 'pair.trust', 'pair.pace'); LATER = torch.tensor([t == 'later' for _, _, t in ARMS])
def room(k, n, seed): x = I.WORLDS[k](n, torch.Generator().manual_seed(seed), True); x.floor, x.harm, x.room, x.wide = .2, 1., k, n; return x
def visit(p, W, draw=None, hungry=None, teach=False):      # W: for every copy a list of rooms, all together n lives -> loss a copy, hits and looks (looks 9-16, 33-64)
    m = len(W); n = sum(x.wide for x in W[0]); Q = m * n; flat = [x for w in W for x in w]; q = lambda x: x.view(m, n, *x.shape[1:]); st, felt = J.fresh(m, n, opts=OP), torch.zeros(Q, 17); G = torch.zeros(4, m); book, says, loss = [], [], 0.
    for t in range(64):
        for x in flat: x.sense()
        look = torch.cat([x.look.float() for x in flat]); snd = torch.cat([x.sound.float() if torch.is_tensor(x.sound) else torch.zeros(x.wide, 8) for x in flat]); lamp, bl, al = torch.cat([fl(x.lamp, x.wide) for x in flat]), torch.cat([x.store.float() for x in flat]), torch.cat([x.alive.float() for x in flat]); bl = bl if hungry is None else torch.full_like(bl, hungry); see = (q(look), q(bl), q(lamp), q(snd), q(felt)); lg, _, _, st = J.beat(p, *see, st, OP); lg = lg.reshape(Q, A); a = lg.detach().argmax(1) if draw is None else torch.multinomial(lg.detach().softmax(1), 1, generator=draw)[:, 0]; b_, w_, e_, r_ = [], [], [], []; i = 0
        for x in flat: b_.append(x.best.clone() if torch.is_tensor(getattr(x, 'best', None)) else torch.full((x.wide,), 3)); w_.append(x.wire.clone() if torch.is_tensor(getattr(x, 'wire', None)) else torch.arange(A).expand(x.wide, A)); r, e, ok, pr, _ = x.step(a[i:i + x.wide]); i += x.wide; r_.append((x.savour if hasattr(x, 'savour') else r).float()); e_.append(e)
        best, wire, came, e = torch.cat(b_), torch.cat(w_), torch.cat(r_), torch.cat(e_); on = (best < 3).float() * al; rest = wire == 3; could = lg.masked_fill(rest, -1e9).log_softmax(1); hit = (wire.gather(1, could.detach().argmax(1, keepdim=True))[:, 0] == best).float() * on; z = 0 if 8 <= t < 16 else 2 if t >= 32 else None
        if z is not None: G[z] += q(hit).sum(1); G[z + 1] += q(on).sum(1)
        if teach: truth = ((wire == best[:, None]) & ~rest).float(); book.append((see, a, came, e, rest, truth, on)); says.append(could)
        felt = J.felt_of(look, e, a, came, al)
    if teach and not bool(LATER.any()): aims = [b_[5] for b_ in book]
    elif teach:
        with torch.no_grad():      # once more through the same visit, with all in mind that the first time left her
            p0, st2 = {k: v.detach() for k, v in p.items()}, tuple(x.detach() for x in st); aims = []
            for t, (see, a, came, e, rest, truth, on) in enumerate(book):
                if t == 0: see = (*see[:4], q(felt))
                lg, _, _, st2 = J.beat(p0, *see, st2, OP); w = lg.reshape(Q, A).masked_fill(rest, -1e9).softmax(1); one = torch.nn.functional.one_hot(a, A).float(); touched = (e < 3).float()[:, None]; good = (came > 0).float()[:, None]; w = torch.where(touched * good > 0, one, torch.where(touched > 0, w * (1 - one), w)); w = w / w.sum(1, keepdim=True).clamp(min=1e-6); aims.append(torch.where(LATER[:, None].expand(m, n).reshape(-1)[:, None], w, truth))
    if teach:
        tot = 0.
        for could, w, (_, _, _, _, _, truth, on) in zip(says, aims, book): on = on * (w.sum(1) > .5).float(); loss = loss - q((could.clamp(min=-12) * w).sum(1) * on).sum(1); tot = tot + q(on).sum(1)
        loss = loss / tot.clamp(min=1); G = torch.cat([G, torch.stack([sum(q(((w * tr).sum(1)) * o).sum(1) for w, (*_, tr, o) in zip(aims, book)), sum(q(o).sum(1) for *_, o in book)])])      # how much of what the teacher says is true
    return loss, G
@torch.no_grad()
def ask(p, say):
    z = {k: visit(p, [[room(k, LIVES, 515190 + 1000 * ord(k))] for _ in range(M)], None, .3)[1] for k in SEEN}; R = torch.stack([torch.stack([z[k][0] / z[k][1], z[k][2] / z[k][3]]) for k in SEEN])      # kinds, 2, copies
    if ask.base is None: ask.base = R
    d = R - ask.base; out = []
    for m, (ks, left, t) in enumerate(ARMS): i, j = SEEN.index(left), [SEEN.index(k) for k in ks if k in SEEN]; out.append(f'{left}/{t}/{len(ks)} kinds {R[i, 0, m]:.2f}>{R[i, 1, m]:.3f} ({d[i, 0, m]:+.3f}>{d[i, 1, m]:+.3f}) five {R[j, 0, m].mean():.2f}>{R[j, 1, m].mean():.3f} ({d[j, 1, m].mean():+.3f})')
    print(f'{time.strftime("%H:%M")} {say}: the stair left out, looks 9-16 > 33-64 (over birth) and the five lived in | ' + ' | '.join(out), flush=True)
ask.base = None; p = {k: v.expand(M, *v.shape[1:]).clone() for k, v in base.items()}; phi = {k: v.requires_grad_() for k, v in p.items() if k not in STILL and v.is_floating_point()}; print(time.strftime('%m-%d %H:%M'), 'birth', BIRTH, 'arms', ARMS, 'steps', STEPS, 'visits a step', N, 'rate', RATE, 'links that move', sum(v[0].numel() for v in phi.values()), flush=True); ask({k: v.detach() for k, v in p.items()}, 'at birth'); opt = torch.optim.Adam(list(phi.values()), lr=RATE); g = torch.Generator().manual_seed(int(BIRTH) + 9); t0 = time.time(); said = []
for u in range(STEPS):
    W = [[room(ks[(u * GROUPS + j) % len(ks)], N // GROUPS, 7000000 + u * 100 + j) for j in range(GROUPS)] for ks, _, _ in ARMS]; loss, G = visit({**p, **phi}, W, g, None, True); loss.sum().backward()
    for v in phi.values():
        if v.grad is None: v.grad = torch.zeros_like(v)
        v.grad.nan_to_num_(0., 0., 0.)
    n_ = torch.stack([v.grad.flatten(1).square().sum(1) for v in phi.values()]).sum(0).sqrt(); [v.grad.mul_((1. / (n_ + 1e-6)).clamp(max=1.).view(-1, *[1] * (v.dim() - 1))) for v in phi.values()]; opt.step(); opt.zero_grad(); said.append(torch.cat([loss.detach()[None], (G[0] / G[1])[None], (G[2] / G[3])[None], (G[4] / G[5])[None]]))
    if u == 0 or u + 1 in READ or (u + 1) % 40 == 0: k_ = torch.stack(said[-24:]).mean(0); print(f'   step {u + 1} ({(u + 1) * N} visits): loss {" ".join("%.3f" % x for x in k_[0])} | right while learning, looks 9-16 {" ".join("%.2f" % x for x in k_[1])}, 33-64 {" ".join("%.2f" % x for x in k_[2])} | of what the teacher says is true {" ".join("%.2f" % x for x in k_[3])} | {time.time() - t0:.0f} s', flush=True)
    if u + 1 in READ: ask({k: v.detach() for k, v in {**p, **phi}.items()}, f'after {(u + 1) * N} visits'); torch.save([{k: v[m].detach().clone() for k, v in {**p, **phi}.items()} for m in range(M)], OUT)
print('END', time.strftime('%H:%M'))
