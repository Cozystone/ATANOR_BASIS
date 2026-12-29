"""seat life, 12-30 06:45 (the lead's question of 06:37).  What does a glass mean to a brain that does not call for what stands under it?  Processor only, links do not change.
Every life lives WARM looks in the home with a load, open (no glass, food moves at one touch in 8), then 12 looks in which food stays ; only lives that have just eaten go on: they know that X feeds.  At one look the hand is led to X once more, and the very same life goes on in four ways:
  glass   the hand slides off: it feels that it touched nothing, nothing is named, no food          empty   X is open and has nothing any more: it feels X, hears its name, no food
  food    X feeds as before                                                                             gone    as empty, but it is never led there: it does what it likes (what a look by itself changes)
Read at the next look: how much it leans to X, to the other two, to rest ; how often X is what it leans to most among the three (that is what the mouth would name).  And over the next SPAN looks, X as it was left, nothing found meanwhile (the other two give nothing in every way): the share of looks at which it tries X again.
If 'glass' is like 'empty', a glass is read as 'the food has left'.  If 'glass' lies between 'food' and 'empty', it is felt that something is in the way, and the wish still turns elsewhere.
TOLD=1: at the look of the touch somebody says X with the lamp, truly.
NEW=1: as at home when food has moved: X is not what fed it until now but another thing, where the food has just gone (what fed it until now has nothing any more, and it does not know that yet)
(06:50: until now the other ways were laid one look too late, for the room settles what a touch brings when it is looked at, not when it is touched)   python slip.py LIVES SEED THREADS births..      births: home, 4283 .., load2/d8.pt#0 (with the child's memory)"""
import os, sys; N, SEED, TH = [int(x) for x in sys.argv[1:4]]; BIRTHS = sys.argv[4:]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; S_ = 'WORK/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append(S_ + 'life_home/rooms'); sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, home_load as L; from infant2 import DEV, K
torch.set_num_threads(TH); torch.set_grad_enabled(False); OP = 1901858568; WARM, SPAN, TOLD = int(os.environ.get('WARM', 240)), int(os.environ.get('SPAN', 12)), os.environ.get('TOLD') == '1'; one = lambda b: {k: v.float() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if b in ('home', 'homen', 'base') else b}_u300.pt"]).items()}; base = one('base'); all_ = []
for b in BIRTHS:
    if '#' in b: f_, r_ = (b[:-1] if b.endswith('n') else b).split('#'); r_, of_ = (r_.split('@') + ['base'])[:2]; q = torch.load(S_ + 'life_home/' + f_, map_location='cpu', weights_only=False)[int(r_)]; all_.append({k: (q[k].float()[None] if k in q else v) for k, v in one(of_).items()})      # 12-30 08:40: day1/d8.pt#8@4284n = the ninth brain of a run, what the run does not keep taken from birth 4284 ; n: with a newborn memory
    else: all_.append(one(b))
P = {k: torch.cat([x[k] for x in all_]) for k in base}; B = len(BIRTHS); g = torch.Generator().manual_seed(SEED); Z = torch.load(S_ + 'maker/life_now.pt', map_location='cpu', weights_only=False); keeps = torch.tensor([b == 'home' or ('#' in b and not b.endswith('n')) for b in BIRTHS])
class Open(L.Load): SHARE, SAYS, TELLS, SPEAKS = 0., False, False, False
def fresh(n): f = J.fresh(B, n, opts=OP); z = tuple(x.repeat(B, n, *[1] * (x.dim() - 2)) for x in Z['st']); return tuple(torch.where(keeps.view(B, *[1] * (x.dim() - 1)), y, x) for x, y in zip(f, z))
def beat(w, st, felt, snd=None, lamp=None): n = w.n // B; V = lambda x: x.view(B, n, *x.shape[1:]).float(); lg, v, _, st = J.beat(P, V(w.look), V(w.store), V(w.lamp if lamp is None else lamp), V(w.sound if snd is None else snd), V(felt), st, OP); return lg.reshape(w.n, 4), st
w = Open(B * N, g, True); w.floor, w.harm = .2, 1.; w.role[:], w.o[:], w.mean[:], w.heard[:] = Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard']); st, felt = fresh(N), torch.zeros(B * N, 17); ate = None
for t in range(WARM + 12):
    if t == WARM: w.haz[:] = 0.
    w.sense(); lg, st = beat(w, st, felt); a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0]; look, food = w.look.clone(), w.role.argmin(1); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour, torch.ones(w.n)); ate = w.met == food
print(f"{'told X at the look of the touch' if TOLD else 'nothing said'} | lives a brain {N}, had just eaten: {' '.join('%d' % x for x in ate.view(B, N).sum(1))} | dice {SEED}"); NEW = os.environ.get('NEW') == '1'; X = (w.role.argmin(1) + NEW * (1 + torch.randint(0, 2, (w.n,), generator=g))) % 3; print('food has just moved to another thing, X' if NEW else 'X is what has fed it until now'); base_ = {k: getattr(w, k).clone() for k in ('role', 'o', 'store', 'mean', 'heard', 'met', 'say', 'called')}; g0 = g.get_state(); R = {}
for way in ('food', 'glass', 'empty', 'gone'):
    g.set_state(g0); q = Open(B * N, g, True); q.floor, q.harm = .2, 1.; q.haz[:] = 0.; [setattr(q, k, v.clone()) for k, v in base_.items()]; q.store[:] = .5; s_, f_ = tuple(x.clone() for x in st), felt.clone(); i = torch.arange(q.n)
    if TOLD: q.do('call', X)
    q.role[:] = 1; q.role[i, X] = 0 if way in ('food', 'glass') else 1; q.sense(); q.under[:] = False; q.under[i, X] = way == 'glass'; q.left[:] = 10 ** 6; lg, s_ = beat(q, s_, f_); at = (q.o == X[:, None]).float().argmax(1); a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0] if way == 'gone' else at; look = q.look.clone(); r, e, *_ = q.step(a); f_ = J.felt_of(look, e, a, q.savour, torch.ones(q.n)); back = torch.zeros(q.n); out = []
    for t in range(SPAN):
        q.sense(); lg, s_ = beat(q, s_, f_); p = lg.softmax(1); at = (q.o == X[:, None]).float().argmax(1); px = p[i, at]
        if t < 3: out.append(torch.stack([px, 1 - px - p[:, 3], p[:, 3], (lg[:, :3].argmax(1) == at).float()], 1))
        a = torch.multinomial(p, 1, generator=g)[:, 0]; back += (a == at).float() / SPAN; look = q.look.clone(); r, e, *_ = q.step(a); f_ = J.felt_of(look, e, a, q.savour, torch.ones(q.n))
    R[way] = (out, back)
m = lambda x: [float((x.view(B, N) * ate.view(B, N)).sum(1)[b] / ate.view(B, N).sum(1)[b].clamp(min=1)) for b in range(B)]
print(f"{'':22s} way   | the next look: leans to X, to the others, to rest | X is what it wants most (the mouth's word): 1, 2, 3 looks later | tries X again, share of the next {SPAN} looks")
for b in range(B):
    for way in R: o, bk = R[way]; print(f"{BIRTHS[b]:22s} {way:6s}| {' '.join('%.2f' % m(o[0][:, j])[b] for j in range(3))} | {' '.join('%.2f' % m(o[t][:, 3])[b] for t in range(3))} | {m(bk)[b]:.2f}", flush=True)
