"""Two levers against one wall (12-24 17:00): a wider world, or a memory that can be asked by WHAT, WHERE and WHEN at once?
Brain: the same as before (176 core, one fading sheet, thin reading), many brains side by side, beat by beat. Options:
  hand   it keeps where each of its acts last arrived (at birth: straight); a wish for a thing becomes a wish for the act that arrives there
  key    look   as before: the sheet is asked by the look alone, and the brain must itself find out what to write under
         whole  the sheet is asked by the whole situation of a thing (look, place, lamp, own store, sound, own state), through wires that are learnt; what is written goes under the key that was alight when the hand went out
         cells  the same, but the key is 256 cells wired at random at birth, the 12 strongest speaking
`taught`: a teacher tells the right act at every beat of lives the brain itself lives. Not a way to rear an infant: a quick ruler of how far a brain can come in a nursery, and what of it reaches kinds it never met.
python brain4.py taught ARM NURSERY SEEDS ITERATIONS"""
import os, sys, time, json
import torch, infant2 as I, laws as Lw
from infant2 import DEV, K, D, W, A, L
from torch.nn import functional as F
FIRM, IN = float(os.environ.get('FIRM', 4.3)), K * D + W + 2 + D + 2 * A + 1; ARMS = dict(base=('', 'look'), hand=('hand', 'look'), key=('', 'whole'), whole=('hand', 'whole'), cells=('hand', 'cells')); EYE = torch.eye(A, device=DEV); CELLS, ON = 256, 12
def firm(l): l = l - l.mean(-1, keepdim=True); return l / (1 + (l * l).sum(-1, keepdim=True) / FIRM ** 2).sqrt()
class Brain:
    def __init__(s, arm, seeds, H=176, Q=12):
        s.arm, (s.hand, s.key), s.H, s.Q, s.M = arm, ARMS[arm], H, Q, len(seeds); s.P = {'look': 24, 'whole': 32, 'cells': CELLS}[s.key]; s.where3 = torch.eye(K, device=DEV); U = D + K + 2 + W; ps = []
        for sd in seeds:
            torch.manual_seed(sd); lin = lambda i, o, b=True, k=1.: {'weight': torch.nn.Linear(i, o).weight.detach() * k, **({'bias': torch.zeros(o)} if b else {})}; q = {}; put = lambda n, d: q.update({f'{n}.{a}': v for a, v in d.items()})
            c = torch.nn.GRU(IN, H); q.update({'cell.wi': c.weight_ih_l0.detach(), 'cell.wh': c.weight_hh_l0.detach(), 'cell.bi': c.bias_ih_l0.detach(), 'cell.bh': c.bias_hh_l0.detach()})
            put('act0', lin(H, 128)); put('act2', lin(128, 2 * A)); put('val', lin(H, 1)); put('see', lin(D, 128)); q['where'] = torch.randn(K, 128) * .1; put('ctx', lin(H + W, 128, False)); put('thing', lin(128, 2)); put('post', lin(H, Q)); put('gate', lin(H, 2)); q['gate.bias'] = torch.tensor([0., 3.]); put('read', lin(Q, 128, False))
            if s.key == 'look': put('look', lin(D, s.P, False)); put('pre', lin(H + IN, s.P))
            if s.key == 'whole': put('key', lin(U, s.P, True, 2.)); put('kst', lin(H, s.P, False, .5))
            if s.hand: q['tau'] = torch.tensor([1.])
            ps.append(q)
        s.p = {k: torch.stack([q[k] for q in ps]).to(DEV).requires_grad_() for k in ps[0]}
        if s.key == 'cells':      # wired at birth, never changed: each cell listens to a random part of the situation
            g = torch.Generator().manual_seed(77); R = lambda n, pr: torch.randn(CELLS, n, generator=g) * (torch.rand(CELLS, 1, generator=g) < pr); s.wire = torch.cat([R(D, .7) * 1.6, R(K, .6), R(2, .5) * .7, R(W, .4) * 1.2], 1).to(DEV)
    def lin(s, k, x): z = x.shape; y = torch.bmm(x.reshape(z[0], -1, z[-1]), s.p[k + '.weight'].transpose(1, 2)); b = s.p.get(k + '.bias'); return (y if b is None else y + b[:, None]).view(*z[:-1], -1)
    def born(s, n): M = s.M; return dict(h=torch.zeros(M, n, s.H, device=DEV), S=torch.zeros(M, n, s.Q, s.P, device=DEV), T=EYE.expand(M, n, A, A), k=torch.zeros(M, n, K, s.P, device=DEV))
    def beat(s, st, look, rest, felt, sound):
        p, (M, n) = s.p, look.shape[:2]; x = torch.cat([look.flatten(2), sound, rest, felt], 2); r, z, c = (torch.baddbmm(p['cell.bi'][:, None], x, p['cell.wi'].transpose(1, 2))).chunk(3, 2); a_, b_, d_ = torch.baddbmm(p['cell.bh'][:, None], st['h'], p['cell.wh'].transpose(1, 2)).chunk(3, 2); r, z = torch.sigmoid(r + a_), torch.sigmoid(z + b_); y = torch.lerp(torch.tanh(c + r * d_), st['h'], z)
        went, came = felt[..., D + A:D + 2 * A], felt[..., D:D + A]; g, keep = s.lin('gate', y).sigmoid().unbind(2); post = torch.tanh(s.lin('post', y)); T = st['T']
        if s.hand: T = T + torch.sigmoid(p['tau'])[:, None, None] * went[..., None] * (came[..., None, :] - T)
        if s.key == 'look': pre = torch.tanh(s.lin('pre', torch.cat([y, x], 2))) / s.P ** .5; g = 2 * g; key = s.lin('look', look)
        else:
            pre = (came[..., :K, None] * st['k']).sum(2)      # what was alight when the hand went out, if it arrived at a thing
            u = torch.cat([look, s.where3.expand(M, n, K, K), rest[:, :, None].expand(-1, -1, K, -1), sound[:, :, None].expand(-1, -1, K, -1)], 3)
            if s.key == 'whole': key = F.normalize(torch.tanh(s.lin('key', u) + s.lin('kst', y)[:, :, None]), dim=-1)
            else: v = u @ s.wire.T; t = v.topk(ON, -1).values; v = (v >= t[..., -1:]) * v.clamp(min=0); key = F.normalize(v, dim=-1)
        S = st['S']; f = lambda v: v.reshape(M * n, *v.shape[2:]); err = f(post)[:, :, None] - torch.bmm(f(S), f(pre)[:, :, None]); S = torch.baddbmm(f(S) * f(keep)[:, None, None], err * f(g)[:, None, None], f(pre)[:, None]); q = torch.bmm(f(key), S.transpose(1, 2)).view(M, n, K, s.Q)
        z = torch.tanh(s.lin('see', look) + p['where'][:, None] + s.lin('ctx', torch.cat([y, sound], 2))[:, :, None] + s.lin('read', q)); z = F.pad(s.lin('thing', z), (0, 0, 0, 1)); o = s.lin('act2', torch.tanh(s.lin('act0', y))).view(M, n, A, 2)
        if s.hand: z = torch.matmul(T, z)      # the wish for a thing, handed to the act that arrives there
        o = o + z; return dict(h=y, S=S.view(M, n, s.Q, s.P), T=T, k=key if s.key != 'look' else st['k']), firm(o[..., 0]), s.lin('val', y)[..., 0], o[..., 1]
def live(b, w, g, lot, teach=False):
    """one life in world w for every brain (w holds M x n lives); returns the share of right acts from beat 24 on, a number a brain, and the teacher's complaint"""
    M, n = b.M, w.n // b.M; V = lambda x: x.view(M, n, *x.shape[1:]); st = b.born(n); felt = torch.zeros(w.n, D + 2 * A + 1, device=DEV); loss, ok = 0., []
    for t in range(L):
        w.sense(); st, lg, _, _ = b.beat(st, V(w.look), V(torch.stack([w.store, w.lamp], 1)), V(felt), V(w.sound)); want = (w.wire == w.best[:, None]).int().argmax(1); l = lg.reshape(w.n, A)
        if teach: loss = loss + F.cross_entropy(l, want, reduction='none').view(M, n).mean(1)
        a = torch.multinomial(l.detach().softmax(1), 1, generator=g)[:, 0] if lot else l.argmax(1); ok.append((a == want).float()); lk = w.look; r, e, _, _, _ = w.step(a); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[w.i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    return torch.stack(ok)[24:].view(L - 24, M, n).mean((0, 2)), loss / L
@torch.no_grad()
def exam(b, rooms, n=400, seed=9000):
    I.Base.floor = .2; out = {}
    for k, f in rooms.items(): g = torch.Generator(device=DEV).manual_seed(seed); out[k] = [round(x, 3) for x in live(b, Lw.room(k, **f)(b.M * n, g, True), g, False)[0].tolist()]
    return out
def adam(ps, st, lr):      # each brain its own step and its own clipping
    ps = {k: q for k, q in ps.items() if q.grad is not None}; st['t'] = t = st.get('t', 0) + 1; N = sum(q.grad.flatten(1).square().sum(1) for q in ps.values()).sqrt(); sc = (1 / (N + 1e-6)).clamp(max=1.)
    with torch.no_grad():
        for k, q in ps.items():
            x = q.grad * sc.view(-1, *[1] * (q.dim() - 1)); m, v = st.setdefault(k, (torch.zeros_like(q), torch.zeros_like(q))); m.lerp_(x, .1); v.mul_(.999).addcmul_(x, x, value=.001); q -= lr * (m / (1 - .9 ** t)) / ((v / (1 - .999 ** t)).sqrt() + 1e-8); q.grad = None
def show(tag, e): mid = lambda d: torch.tensor([v for v in d.values()]).mean(0).tolist(); return ' | '.join(f'{g} ' + ' '.join(f'{x:.2f}' for x in mid({k: e[k] for k in d})) for g, d in Lw.GROUPS.items())
if __name__ == '__main__':
    _, how, arm, nur, seeds, its = sys.argv; seeds = [int(x) for x in seeds.split(',')]; its, n = int(its), int(os.environ.get('LIVES4', 384)); b = Brain(arm, seeds); g = torch.Generator(device=DEV).manual_seed(seeds[0] * 7 + 1); st, t0 = {}, time.time(); Lw.WL.nursery = nur; I.Base.floor = .2; ALL = {k: f for d in Lw.GROUPS.values() for k, f in d.items()}; print(f'{arm} {nur} weights {sum(q[0].numel() for q in b.p.values())}', flush=True)
    for it in range(its + 1):
        if it % int(os.environ.get('LOOK', 500)) == 0: e = exam(b, ALL); I.Base.floor = .2; print(f'{time.strftime("%H:%M")} {arm} {nur} {it} ({it * n / 1e6:.2f}M lives, {time.time() - t0:.0f} s) {show(arm, e)}', flush=True); json.dump(e, open(f'out/b4_{arm}_{nur}_{seeds[0]}.json', 'w')); torch.save({k: v.detach().cpu() for k, v in b.p.items()}, f'out/b4_{arm}_{nur}_{seeds[0]}.pt')
        if it == its: break
        lr = 1e-3 * min(1., (it + 1) / 50) * (1. if it < its * .6 else .3); r, loss = live(b, Lw.WL(b.M * n, g), g, True, True); loss.sum().backward(); adam(b.p, st, lr)
    for k in ALL: print(f'   {k:18s} ' + ' '.join(f'{x:.2f}' for x in e[k]), flush=True)
