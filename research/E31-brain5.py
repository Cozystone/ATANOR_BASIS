"""Does a growing brain come to use a wide untrained memory, and does that let it find out, within one life, a kind of rule it never met? (12-24 17:05)
Core, thin reading and sheet as in brain4. What differs is only what the sheet can be asked by:
  look   the look of a thing (the brain we have; it must itself find what to write under)
  whole  the whole situation of a thing (look, place, lamp, own store, sound), through wires that are learnt
  cells  the same situation, through NC cells wired at random at birth and never changed; the ON strongest speak (fly mushroom body, dentate gyrus)
All three keep where each act last arrived ('hand', one learnt rate). `_` before the key name takes the hand away.
The sheet of cells is kept as the list of what was written (same sums as a full sheet, checked by `python brain5.py check`), so thousands of cells cost little while rearing.
  python brain5.py taught KEY NURSERY SEEDS STEPS      a teacher tells the right act at every beat of lives the brain itself lives: a quick ruler, not a way to rear"""
import os, sys, time, json
import torch, infant2 as I, laws as Lw
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
from brain4 import firm, adam
BEATS = int(os.environ.get('BEATS', 64)); IN, U = K * D + W + 2 + D + 2 * A + 1, D + K + 2 + W; EYE = torch.eye(A, device=DEV); NC, ON = int(os.environ.get('NC', 4096)), int(os.environ.get('ON', 40)); MIX = [float(x) for x in os.environ.get('MIX', '1.6,1.6,1.6,1.6').split(',')]
def wiring(n, seed):
    g = torch.Generator().manual_seed(seed); r = lambda d, p, k: torch.randn(n, d, generator=g) * (torch.rand(n, 1, generator=g) < p) * k
    return torch.cat([r(D, .7, MIX[0]), r(K, .6, MIX[1]), r(2, .5, MIX[2]), r(W, .4, MIX[3])], 1).T
class Brain:
    def __init__(s, kind, seeds, H=176, Q=12, P=None):
        s.kind, s.hand, s.key, s.H, s.Q, s.M = kind, not kind.startswith('_'), kind.strip('_'), H, Q, len(seeds); s.P = P or {'look': 24, 'whole': 32, 'cells': NC}[s.key]; s.e3 = torch.eye(K, device=DEV); ps = []; s.full = False
        for sd in seeds:
            torch.manual_seed(sd); lin = lambda i, o, b=True, k=1.: {'weight': torch.nn.Linear(i, o).weight.detach() * k, **({'bias': torch.zeros(o)} if b else {})}; q = {}; put = lambda n, d: q.update({f'{n}.{a}': v for a, v in d.items()})
            c = torch.nn.GRU(IN, H); q.update({'cell.wi': c.weight_ih_l0.detach(), 'cell.wh': c.weight_hh_l0.detach(), 'cell.bi': c.bias_ih_l0.detach(), 'cell.bh': c.bias_hh_l0.detach()})
            put('act0', lin(H, 128)); put('act2', lin(128, 2 * A)); put('val', lin(H, 1)); put('see', lin(D, 128)); q['where'] = torch.randn(K, 128) * .1; put('ctx', lin(H + W, 128, False)); put('thing', lin(128, 2)); put('post', lin(H, Q)); put('gate', lin(H, 2)); q['gate.bias'] = torch.tensor([0., 3.]); put('read', lin(Q, 128, False))
            if s.key == 'look': put('look', lin(D, s.P, False)); put('pre', lin(H + IN, s.P))
            if s.key == 'whole': put('key', lin(U, s.P, True, 2.)); put('kst', lin(H, s.P, False, .5))
            if s.hand: q['tau'] = torch.tensor([1.])
            ps.append(q)
        s.p = {k: torch.stack([q[k] for q in ps]).to(DEV).requires_grad_() for k in ps[0]}
        if s.key == 'cells': s.wire = torch.stack([wiring(s.P, 9000 + sd) for sd in seeds]).to(DEV)      # every birth its own wiring
    def lin(s, k, x): z = x.shape; y = torch.bmm(x.reshape(z[0], -1, z[-1]), s.p[k + '.weight'].transpose(1, 2)); b = s.p.get(k + '.bias'); return (y if b is None else y + b[:, None]).view(*z[:-1], -1)
    def born(s, n):
        M, B = s.M, s.M * n; z = lambda *q: torch.zeros(*q, device=DEV); st = dict(h=z(M, n, s.H), T=EYE.expand(M, n, A, A))
        if s.key == 'cells' and not s.full: return dict(st, C=z(B, 0, s.Q), wi=torch.zeros(B, 0, dtype=torch.long, device=DEV), wv=z(B, 0), ki=torch.zeros(B, K, ON, dtype=torch.long, device=DEV), kv=z(B, K, ON))
        return dict(st, S=z(B, s.Q, s.P), k=z(M, n, K, s.P))
    def beat(s, st, look, rest, felt, sound):
        p, (M, n) = s.p, look.shape[:2]; B = M * n; f = lambda v: v.reshape(B, *v.shape[2:]); x = torch.cat([look.flatten(2), sound, rest, felt], 2)
        r, z, c = torch.baddbmm(p['cell.bi'][:, None], x, p['cell.wi'].transpose(1, 2)).chunk(3, 2); a_, b_, d_ = torch.baddbmm(p['cell.bh'][:, None], st['h'], p['cell.wh'].transpose(1, 2)).chunk(3, 2); r, z = torch.sigmoid(r + a_), torch.sigmoid(z + b_); y = torch.lerp(torch.tanh(c + r * d_), st['h'], z)
        went, came = felt[..., D + A:D + 2 * A], felt[..., D:D + A]; g, keep = s.lin('gate', y).sigmoid().unbind(2); g, keep, post = f(g), f(keep), f(torch.tanh(s.lin('post', y))); T, new = st['T'], dict(h=y); hit = f(came)[:, :K]
        if s.hand: T = T + torch.sigmoid(p['tau'])[:, None, None] * went[..., None] * (came[..., None, :] - T)
        if s.key != 'look': u = torch.cat([look, s.e3.expand(M, n, K, K), rest[:, :, None].expand(-1, -1, K, -1), sound[:, :, None].expand(-1, -1, K, -1)], 3)
        if s.key == 'cells':
            with torch.no_grad(): v = torch.bmm(u.reshape(M, n * K, U), s.wire).view(B, K, s.P); kv, ki = v.topk(ON, -1); kv = F.normalize(kv.clamp(min=0), dim=-1); dense = torch.zeros_like(v).scatter_(2, ki, kv)
        if s.key == 'cells' and not s.full:
            C, wi, wv = st['C'], st['wi'], st['wv']; t = C.shape[1]
            with torch.no_grad():
                li = (st['ki'] * hit[:, :, None].long()).sum(1); lv = (st['kv'] * hit[:, :, None]).sum(1)      # the cells alight at the thing the hand reached; nothing if it reached nothing
                own = (torch.zeros(B, s.P, device=DEV).scatter_(1, li, lv).gather(1, wi) * wv).view(B, t, ON).sum(2) if t else torch.zeros(B, 0, device=DEV); wi, wv = torch.cat([wi, li], 1), torch.cat([wv, lv], 1); gram = (dense.gather(2, wi[:, None].expand(-1, K, -1)) * wv[:, None]).view(B, K, t + 1, ON).sum(3)
            err = post - torch.bmm(own[:, None], C)[:, 0] if t else post; C = torch.cat([C * keep[:, None, None], (err * g[:, None])[:, None]], 1); q = torch.bmm(gram, C); new.update(C=C, wi=wi, wv=wv, ki=ki, kv=kv)
        else:
            if s.key == 'look': pre = f(torch.tanh(s.lin('pre', torch.cat([y, x], 2)))) / s.P ** .5; g = 2 * g; key = s.lin('look', look)
            else: pre = (hit[:, :, None] * f(st['k'])).sum(1); key = dense.view(M, n, K, s.P) if s.key == 'cells' else F.normalize(torch.tanh(s.lin('key', u) + s.lin('kst', y)[:, :, None]), dim=-1)
            S = st['S']; err = post[:, :, None] - torch.bmm(S, pre[:, :, None]); S = torch.baddbmm(S * keep[:, None, None], err * g[:, None, None], pre[:, None]); q = torch.bmm(f(key), S.transpose(1, 2)); new.update(S=S, k=key)
        z = torch.tanh(s.lin('see', look) + p['where'][:, None] + s.lin('ctx', torch.cat([y, sound], 2))[:, :, None] + s.lin('read', q.view(M, n, K, s.Q))); z = F.pad(s.lin('thing', z), (0, 0, 0, 1)); o = s.lin('act2', torch.tanh(s.lin('act0', y))).view(M, n, A, 2)
        if s.hand: z = torch.matmul(T, z)
        o = o + z; return dict(new, T=T), firm(o[..., 0]), s.lin('val', y)[..., 0], o[..., 1]
def live(b, w, g, lot, teach=False, beats=BEATS):
    M, n = b.M, w.n // b.M; V = lambda x: x.view(M, n, *x.shape[1:]); st = b.born(n); felt = torch.zeros(w.n, D + 2 * A + 1, device=DEV); loss, ok = 0., []
    for t in range(beats):
        w.sense(); st, lg, _, _ = b.beat(st, V(w.look), V(torch.stack([w.store, w.lamp], 1)), V(felt), V(w.sound)); want = (w.wire == w.best[:, None]).int().argmax(1); l = lg.reshape(w.n, A)
        if teach: loss = loss + F.cross_entropy(l, want, reduction='none').view(M, n).mean(1)
        a = torch.multinomial(l.detach().softmax(1), 1, generator=g)[:, 0] if lot else l.argmax(1); ok.append((a == want).float()); lk = w.look; r, e, _, _, _ = w.step(a); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[w.i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    return torch.stack(ok).view(beats, M, n).mean(2), loss / beats
@torch.no_grad()
def exam(b, rooms, n=256, seed=9000, beats=64):
    I.Base.floor = .2; out = {}
    for k, f in rooms.items(): g = torch.Generator(device=DEV).manual_seed(seed); r = live(b, Lw.room(k, **f)(b.M * n, g, True), g, False, beats=beats)[0]; out[k] = [round(x, 3) for x in (r[24:] if beats == 64 else r[-beats // 4:]).mean(0).tolist()]
    return out
def groups(e): return ' | '.join(f'{g} ' + ' '.join(f'{x:.2f}' for x in torch.tensor([e[k] for k in d]).mean(0).tolist()) for g, d in Lw.GROUPS.items())
ALL = {k: f for d in Lw.GROUPS.values() for k, f in d.items()}
if __name__ == '__main__' and sys.argv[1] == 'check':      # the list of what was written gives the same answers as a full sheet
    b = Brain('cells', [1, 2], P=512); g = torch.Generator(device=DEV).manual_seed(1); st1 = b.born(8); b.full = True; st2 = b.born(8); w = Lw.WL(16, g); felt = torch.zeros(16, D + 2 * A + 1, device=DEV); V = lambda x: x.view(2, 8, *x.shape[1:]); d = 0.
    with torch.no_grad():
        for t in range(40):
            w.sense(); x = (V(w.look), V(torch.stack([w.store, w.lamp], 1)), V(felt), V(w.sound)); b.full = False; st1, l1, _, _ = b.beat(st1, *x); b.full = True; st2, l2, _, _ = b.beat(st2, *x); d = max(d, float((l1 - l2).abs().max())); a = torch.randint(0, A, (16,), device=DEV); lk = w.look; r, e, _, _, _ = w.step(a); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[w.i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    print('largest difference between list and full sheet', d)
elif __name__ == '__main__':
    _, how, kind, nur, seeds, its = sys.argv; seeds = [int(x) for x in seeds.split(',')]; its, n = int(its), int(os.environ.get('LIVES5', 512)); b = Brain(kind, seeds); g = torch.Generator(device=DEV).manual_seed(seeds[0] * 7 + 1); st, t0 = {}, time.time(); I.Base.floor = .2; Lw.WL.nursery = nur; tag = f'{kind}_{nur}_{seeds[0]}'; print(f'{kind} {nur} weights {sum(q[0].numel() for q in b.p.values())}', flush=True)
    for it in range(its + 1):
        if it % int(os.environ.get('LOOK', 250)) == 0: e = exam(b, ALL); print(f'{time.strftime("%H:%M")} {kind} {nur} {it} ({it * n / 1e6:.2f}M lives, {time.time() - t0:.0f} s) {groups(e)}', flush=True); json.dump(e, open(f'out/b5_{tag}.json', 'w')); torch.save({k: v.detach().cpu() for k, v in b.p.items()}, f'out/b5_{tag}.pt')
        if it == its: break
        lr = 2e-3 * min(1., (it + 1) / 50) * (1. if it < its * .6 else .3); r, loss = live(b, Lw.WL(b.M * n, g), g, True, True); loss.sum().backward(); adam(b.p, st, lr)
    for k in ALL: print(f'   {k:18s} ' + ' '.join(f'{x:.2f}' for x in e[k]), flush=True)
