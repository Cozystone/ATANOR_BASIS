"""how_word.py VISITS KIND BIRTH [LOOKS]     (seat 기억, 12-30 11:48 ; asked for by the lead at 11:44)   IN THE ROOMS THAT ASK HOW: WHO COULD TELL HER THE WAY AFTERWARDS?   Processor ; nothing is learnt for good.
A visit from an empty mind in how_gap.py's room (the way is drawn for every visit: touch again / leave alone / touch another ; time with small bites between the covers).  Then, at every covered look, how much of the chance each teacher lays on the way that IS the way here, over what it lays on it where it is not (soft TELLS: 0 for any habit, 1 for who knows), first cover / second and third / later ones:
   first     she herself, as she lived it          later   her later self as in the stairs (the mind of the end, put right by the taste where she touched ; of rest it says nothing)
   mind      her later self with all four acts, not put right        did   what she did, where what came of it was good: that act, else as she was (one look by itself: the lesson as it is)
   grown r   THE ONE WHO HAS HAD THIS VISIT IN HER LINKS: the lesson as it is, of this one visit only, has moved her links by a way of length r (one push, thrown away afterwards) ; what she would do now at every look of the same visit, with the memory she had at that look.  Nobody else's word in it.
"""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,how_rooms,how_gap').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; sys.stdout.reconfigure(encoding='utf-8')
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I; F = torch.nn.functional
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 6))); OP, A = gift.OP, I.A; N, KIND, BIRTH, T = int(ARG[0]), ARG[1], ARG[2], int(ARG[3]) if len(ARG) > 3 else 64; STILL = ('bank.trust', 'bank.old', 'pair.trust', 'pair.pace'); t0 = time.time()
z_ = torch.load(BIRTH.split(':')[0], map_location='cpu', weights_only=False) if '.pt' in BIRTH else None; p = {k: v.float() for k, v in (J.load([BIRTH if '.pt' in BIRTH else f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt']) if not isinstance(z_, list) else {k: v[None] for k, v in z_[int(BIRTH.split(':')[1])].items()}).items()}; p['bank.trust'][:, 0] = float(np.log(.3)); g = torch.Generator().manual_seed(5); w = I.WORLDS[KIND](N, torch.Generator().manual_seed(770000), False); w.floor, w.harm, w.room, w.wide = .2, 1., KIND, N
phi = {k: (v.expand(N, *v.shape[1:]).clone().requires_grad_() if k not in STILL and v.is_floating_point() else v.expand(N, *v.shape[1:])) for k, v in p.items()}; q = lambda x: x[:, None]; st, felt, book = J.fresh(N, 1, opts=OP), torch.zeros(N, 17), []
for t in range(T):      # every visit has links of its own (all the same now), so that every visit gets a push of its own
    w.sense(); look, lamp, bl, al = w.look.float(), w.lamp.float(), w.store.float(), w.alive.float(); see = (q(look), q(bl), q(lamp), torch.zeros(N, 1, 8), q(felt)); lg, val, _, st = J.beat(phi, *see, st, OP); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.detach().exp(), 1, generator=g)[:, 0]; a = w.guide(a) if w.p_lead else a
    shut, nth, fd, way = w.shut & (w.wait == 0), w.nth.clone(), w.fd.clone(), w.way.clone(); r, e, ok, pr, _ = w.step(a); s = w.savour.float(); book.append(dict(see=see, lp=lp, a=a, e=e, s=s, shut=shut, nth=nth, fd=fd, way=way, val=val.detach().reshape(N), r=r.float(), al=al)); felt = J.felt_of(look, e, a, s, al)
V_ = torch.stack([b['val'] for b in book]); on = torch.stack([b['al'] for b in book]); ad = torch.zeros(T, N); more = nv = torch.zeros(N)
for t in range(T - 1, -1, -1): d = (book[t]['r'] * 10 if t < T - 1 else V_[t]) + .95 * nv - V_[t]; more = d + .95 * .95 * more; ad[t] = more; nv = V_[t]
ad = (ad - (ad * on).sum() / on.sum()) / max(float(((ad - (ad * on).sum() / on.sum()) ** 2 * on).sum() / on.sum()) ** .5, .54)
loss = -sum((b['lp'].gather(1, b['a'][:, None])[:, 0] * ad[t] * b['al']) for t, b in enumerate(book)).sum() / T; names = [k for k, v in phi.items() if v.requires_grad]; G = dict(zip(names, torch.autograd.grad(loss, [phi[k] for k in names], allow_unused=True))); G = {k: v.nan_to_num(0., 0., 0.) for k, v in G.items() if v is not None}; size = sum((v.flatten(1) ** 2).sum(1) for v in G.values()).sqrt(); print(f'{KIND} birth {BIRTH}, {N} visits of {T} looks | meals {float(w.nth.float().mean()):.1f} | length of a visit\'s push {float(size.mean()):.3f} | {time.time() - t0:.0f} s', flush=True)
torch.set_grad_enabled(False)
def three(c, b): i = torch.arange(N); return torch.stack([c[i, b['fd']], c[:, 3], c[i, (b['fd'] + 1) % 3] + c[i, (b['fd'] + 2) % 3]], 1)      # chance of the three ways
def tells(C, which):      # C: per look the chances of the three ways
    X, W_ = [], []
    for c, b in zip(C, book): k = b['shut'] & (b['al'] > 0) & which(b['nth']); X.append(c[k]); W_.append(b['way'][k])
    X, W_ = torch.cat(X), torch.cat(W_); return sum(float(X[W_ == x, x].mean() - X[W_ != x, x].mean()) for x in range(3)) / 3, float(X.gather(1, W_[:, None]).mean()), len(X)
def again(pp, st_, first=False):
    out, m = [], len(pp['where']); sh = (lambda x: x) if m == N else (lambda x: x.transpose(0, 1))
    for t, b in enumerate(book): see = tuple(sh(x) for x in b['see']); see = (*see[:4], torch.zeros_like(see[4])) if t == 0 else see; lg, _, _, st_ = J.beat(pp, *see, st_, OP); out.append(lg.reshape(N, A).softmax(1))
    return out
WHICH = (('1st cover', lambda n: n == 0), ('2nd 3rd', lambda n: (n == 1) | (n == 2)), ('later', lambda n: n > 2)); say = lambda name, C: print(f'  {name:9s} | ' + ' | '.join(f'{k} {tells(C, f_)[0]:+.3f} (on the way {tells(C, f_)[1]:.2f}, x{tells(C, f_)[2]})' for k, f_ in WHICH) + f' | {time.time() - t0:.0f} s', flush=True)
H = [b['lp'].detach().exp() for b in book]; say('first', [three(h, b) for h, b in zip(H, book)]); end = tuple(x.detach().transpose(0, 1) for x in st); mind = again(p, end); say('mind', [three(h, b) for h, b in zip(mind, book)])
one = lambda b: F.one_hot(b['a'], A).float(); told = []
for h, v, b in zip(H, mind, book): v = v.clone(); v[:, 3] = 0; to = (b['e'] < 3)[:, None]; gd, bd = to & (b['s'] > 0)[:, None], to & (b['s'] < 0)[:, None]; o = one(b); v = torch.where(gd, o, torch.where(bd, v * (1 - o), v)); told.append(torch.cat([v[:, :3] / v[:, :3].sum(1, keepdim=True).clamp(min=1e-6) * (1 - h[:, 3:]), h[:, 3:]], 1))
say('later', [three(h, b) for h, b in zip(told, book)]); say('did', [three(torch.where((ad[t] > 0)[:, None], one(b), H[t]), b) for t, b in enumerate(book)])
for rho in [float(x) for x in os.environ.get('WAYS', '.3,1,3').split(',')]:
    pg = {k: (v.detach() - rho * G[k] / size.view(-1, *[1] * (v.dim() - 1)) if k in G else v) for k, v in phi.items()}; say(f'grown {rho:g}', [three(h, b) for h, b in zip(again(pg, J.fresh(N, 1, opts=OP)), book)])
