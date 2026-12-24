"""Links two and three of the chain (12-24 18:30). Real infants, no teacher, the same rearing as flock.py / broad.py.  One organ, asked two questions.
THE ORGAN (class Sheets): many small sheets of cells. Every sheet hears a random handful of the senses and holds what it was told for a span of its own (from 4 beats to 4096), both drawn at birth; the few strongest
   cells of each speak. Every sheet mends its own error, and the sheets that foretold well lately speak louder. One rule for all sheets, so a sense that never mattered is treated like any other, and so is a span of time.
QUESTION ONE, about each thing in view:  what did such a situation mean?   senses: look, place, belly, lamp, sound, and what was felt last (one sense more than net 'wide').
   What is written is a lesson the core learns to put into words for itself; which sheet is loud goes by how well it foretold the raw feeling (change of its own wholeness).
QUESTION TWO, about each of its own acts:  where will this take me?         senses: the act, belly, lamp, sound, what was felt last.   What is written is where the hand arrived.
   Nothing written yet: the straight wiring every infant had until now.
Inborn (given by me): wiring, spans, rates, loudness rule, the list of senses.   Learnt: what an experience means, and what to do with what is recalled.   Never told: which sense matters, what is good, what to try.
Seeds: 301 asks question one only; 1301 is its twin (same weights and wiring) that asks both.
Since the mechanics hold no learnt weight, a life's whole recall is a fixed sum over its lessons, q[t,j] = sum_s A[t,j,s] lesson_s, worked out once after living.
   QUEUE=.. python ears.py SLOTS      python ears.py check      python ears.py time LIVES SEEDS"""
import os, sys, time, torch
import broad as Bd, flock as F, infant2 as I, laws as Lw
from infant2 import DEV, K, D, A, W, L
from torch.nn import functional as f_
MS, C, ON, RATE = int(os.environ.get('MS', 24)), int(os.environ.get('MC', 128)), int(os.environ.get('MON', 6)), float(os.environ.get('RATE', .4)); MA, CA, OA, RA = 32, 64, 4, .6; LO, HI = [float(x) for x in os.environ.get('SPAN', '4,4096').split(',')]; PG, BETA, RHO = float(os.environ.get('PG', .5)), float(os.environ.get('BETA', 2)), float(os.environ.get('RHO', .97)); GROUP = int(os.environ.get('GROUP', 4))
FE = D + 2 * A + 1; ONE, TWO = [D, K, 1, 1, W, FE], [A, 1, 1, W, FE]; Q, H = 12, 176; E3 = torch.eye(K, device=DEV); EYE = F.EYE; lin = F.lin
def wiring(seed, senses, m, c):
    g = torch.Generator().manual_seed(seed); pick = torch.rand(m, len(senses), generator=g) < PG; pick[pick.sum(1) == 0, 0] = True
    return torch.cat([torch.randn(m, c, d, generator=g) * (torch.rand(m, c, 1, generator=g) < .7) * 1.6 * pick[:, i][:, None, None] for i, d in enumerate(senses)], 2).view(m * c, sum(senses)).T.contiguous()
def spans(seed, m): return LO * (HI / LO) ** torch.rand(m, generator=torch.Generator().manual_seed(seed))
def make(net, seed):
    if net != 'ears': return Bd.make(net, seed)
    s = seed % 1000; return Bd.Born({**{k: v for k, v in Bd.make('wide', s).state_dict().items() if not k.startswith('gate')}, 'WIRE': wiring(9500 + s, ONE, MS, C), 'WIRA': wiring(9700 + s, TWO, MA, CA), 'SPA1': spans(9600 + s, MS), 'SPA2': spans(9800 + s, MA), 'BOTH': torch.tensor([float(seed >= 1000)])})
FIXED = ('WIRE', 'WIRA', 'SPA1', 'SPA2', 'BOTH', 'eye')
class Sheets:
    def __init__(s, B, m, c, on, rate, out, wire, span): s.m, s.c, s.on, s.rate, s.out, s.wire = m, c, on, rate, out, wire; s.span, s.age = span.repeat_interleave(B // len(span), 0), 0; s.S, s.miss, s.off, s.ki, s.kv = torch.zeros(B, m * c, out, device=DEV), torch.zeros(B, m, device=DEV), (torch.arange(m, device=DEV) * c)[None, None, :, None], None, None
    def left(s): return torch.exp(-s.age / s.span)      # B x m: what is left of a trace of the last tidying (fading is worked out when read, not by touching every cell at every beat)
    def recall(s, i, v): B, z = i.shape[0], i.shape[1:]; f = s.left(); return (s.S.gather(1, i.reshape(B, -1, 1).expand(-1, -1, s.out)).view(B, *z, s.out) * v[..., None]).sum(-2) * (f[:, :, None] if len(z) == 2 else f[:, None, :, None])
    def write(s, which, what, how_wrong):      # which: B x asked, one-hot of the thing reached / the act taken (all zero: nothing is written)
        if s.ki is None: return
        b, j, on = torch.arange(len(which), device=DEV), which.argmax(1), which.sum(1); i, v = (s.ki + s.off)[b, j], s.kv[b, j] * on[:, None, None]; e = what[:, None] - s.recall(i, v); s.age += 1; s.S.scatter_add_(1, i.flatten(1)[..., None].expand(-1, -1, s.out), (s.rate * e[:, :, None] * (v / s.left()[:, :, None])[..., None]).flatten(1, 2)); s.miss = RHO * s.miss + on[:, None] * how_wrong(e)
        if s.age == 64: s.S.view(len(which), s.m, s.c, s.out).mul_(s.left()[:, :, None, None]); s.age = 0
    def ask(s, u):      # u: B x asked x senses
        B, a = u.shape[:2]; b = s.wire.shape[0]; v = torch.bmm(u.reshape(b, -1, u.shape[2]), s.wire).view(B, a, s.m, s.c); s.kv, s.ki = v.topk(s.on, -1, sorted=False); s.kv = f_.normalize(s.kv.clamp(min=0), dim=-1); s.loud = (-BETA * s.miss).softmax(1); return (s.recall(s.ki + s.off, s.kv) * s.loud[:, None, :, None]).sum(2)
@torch.no_grad()
def sums(ki, kv, hit, loud, span, chunk=64):
    """lists over beats of ki, kv B K MS ON; hit B K (what the hand had reached when beat t began); loud B MS; span B MS  ->  A  B T K T: recall = A @ lessons"""
    T, B = len(ki), len(ki[0]); out = torch.empty(B, T, K, T, device=DEV); I_ = torch.eye(T, device=DEV); ago = torch.arange(T, device=DEV); ago = (ago[:, None] - ago[None]).float(); st = lambda z, b: torch.stack([x[b] for x in z], 1)
    for a in range(0, B, chunk):
        b = slice(a, a + chunk); i, v, h, lo = st(ki, b), st(kv, b), st(hit, b), st(loud, b); n = len(i); X = torch.zeros(n, T, K, MS, C, device=DEV).scatter_(4, i.long(), v); w = torch.zeros(n, T, MS, C, device=DEV); w[:, 1:] = torch.einsum('ntkmc,ntk->ntmc', X[:, :-1], h[:, 1:]); w = w.permute(0, 2, 1, 3).reshape(n * MS, T, C); X = X.permute(0, 3, 1, 2, 4).reshape(n * MS, T * K, C)
        fade = torch.exp(-ago.clamp(min=0)[None] / span[b].reshape(n * MS, 1, 1)); P = torch.linalg.solve_triangular(I_ + RATE * (torch.bmm(w, w.transpose(1, 2)) * fade * torch.exp(1 / span[b].reshape(n * MS, 1, 1))).tril(-1), RATE * I_.expand(n * MS, T, T), upper=False); R = (torch.bmm(X, w.transpose(1, 2)).view(n * MS, T, K, T) * fade.tril()[:, :, None]).view(n * MS, T * K, T); out[b] = (torch.bmm(R, P).view(n, MS, T, K, T) * lo.transpose(1, 2)[..., None, None]).sum(1)
    return out
def heads(p, look, sound, y, q, M_):      # M_: where each act leads, .. A A
    z = lin(p, 'see', look) + p['where'][:, None, None] + lin(p, 'ctx', torch.cat([y, sound], 3))[:, :, :, None] + lin(p, 'read', q); z = torch.matmul(M_, f_.pad(lin(p, 'thing.1', torch.tanh(z)), (0, 0, 0, 1))); o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', y))).view(*y.shape[:3], A, 2) + z; return F.firm(o[..., 0]), lin(p, 'val', y)[..., 0], o[..., 1]
def whole_life(p, look, rest, felt, sound, A_, M_):
    b, T, n = look.shape[:3]; y = Bd.core(p, torch.cat([look.flatten(3), sound, rest, felt], 3), torch.zeros(b, n, H, device=DEV)); les = torch.tanh(lin(p, 'post', y)).transpose(1, 2).reshape(b * n, T, Q); q = torch.bmm(A_.reshape(b * n, T * K, T), les).view(b, n, T, K, Q).transpose(1, 2); return heads(p, look, sound, y, q, M_)
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False, beats=L, worlds=None):
    if net != 'ears': return Bd.live(net, p, plan, g, hid, harm, act, reset, beats, worlds)
    if len(plan) > GROUP:      # a few births at a time, to spare the card's memory
        parts = [live(net, {k: v[a:a + GROUP] for k, v in p.items()}, plan[a:a + GROUP], g, hid, None if harm is None else harm[a:a + GROUP], act, reset, beats, worlds) for a in range(0, len(plan), GROUP)]; return [torch.cat(z) for z in zip(*parts)]
    M = len(plan); (k, n), = plan[0].items(); N = M * n; w = (worlds or I.WORLDS[k])(N, g, hid); i = torch.arange(N, device=DEV); V = lambda x: x.view(M, 1, n, *x.shape[1:]); felt = torch.zeros(N, FE, device=DEV); Z = [[] for _ in range(12)]; keep = [[] for _ in range(4)]; both = p['BOTH'].repeat_interleave(n, 0)[:, None]; AE = EYE.expand(N, A, A); asks = bool(both.any())
    born = lambda: (torch.zeros(M, n, H, device=DEV), Sheets(N, MS, C, ON, RATE, Q + 1, p['WIRE'], p['SPA1']), Sheets(N, MA, CA, OA, RA, A, p['WIRA'], p['SPA2'])); h, one, two = born()
    if harm is not None: w.harm = harm.repeat_interleave(n)
    for t in range(beats):
        w.sense(); rest = torch.stack([w.store, w.lamp], 1); al = w.alive.float(); hit, came, went = felt[:, D:D + K], felt[:, D:D + A], felt[:, D + A:D + 2 * A]; now = torch.cat([rest, w.sound, felt], 1)
        if reset: h, one, two = born()
        y = Bd.core(p, torch.cat([V(w.look).flatten(3), V(w.sound), V(rest), V(felt)], 3), h); h = y[:, 0]
        one.write(hit, torch.cat([torch.tanh(lin(p, 'post', y)).view(N, Q), felt[:, -1:]], 1), lambda e: e[..., -1] ** 2)
        if asks: two.write(went, came, lambda e: e.square().sum(-1) / 2)
        q = one.ask(torch.cat([w.look, E3.expand(N, K, K), now[:, None].expand(-1, K, -1)], 2))[..., :Q]; M_ = AE
        if asks: T_ = two.ask(torch.cat([AE, now[:, None].expand(-1, A, -1)], 2)); M_ = both * (T_ + (1 - T_.sum(-1, keepdim=True)) * AE) + (1 - both) * AE
        lg, v, _ = heads(p, V(w.look), V(w.sound), y, V(q), V(M_)); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        if act: [z.append(x) for z, x in zip(keep, (one.ki.to(torch.uint8), one.kv, hit, one.loud))]
        rw, e, ok, pr, _ = w.step(a); [z.append(x) for z, x in zip(Z, (w.look, rest, felt, w.sound, a, lp[i, a], v.reshape(N), rw, al, ok.float(), pr.float(), M_))]
        felt = torch.cat([f_.pad(w.look, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    del one, two; Z = [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z]; return Z + ([sums(*keep, p['SPA1'].repeat_interleave(n, 0)).view(M, n, beats, K, beats)] if act else [])
def learn(net, p, opt, Z, g, epochs=4, parts=4, clip=.2, lam=.95):      # flock.learn, word for word, with the fixed sums along
    if net != 'ears': return Bd.learn(net, p, opt, Z, g)
    GAM = F.GAM; look, rest, felt, sound, a, lp0, V, R, M, _, _, HH, AA = Z; m_, T, n = a.shape; adv = torch.zeros_like(R); last = nextv = torch.zeros(m_, n, device=DEV); s2 = lambda x: x.sum((1, 2), keepdim=True)
    for t in reversed(range(T)):
        on = M[:, t + 1] if t + 1 < T else torch.zeros(m_, n, device=DEV); d = R[:, t] * 10 + GAM * nextv * on - V[:, t]; last = d + GAM * lam * last * on; adv[:, t] = last; nextv = V[:, t]
    ret = adv + V; mu = s2(adv * M) / s2(M); sd = (s2((adv - mu) ** 2 * M) / s2(M)).sqrt(); adv = (adv - mu) / (sd + 1e-6); ks = [k for k in p if k not in FIXED]
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            m = M[:, :, q]; cnt = m.sum((1, 2)); f = lambda x: (x * m).sum((1, 2)) / cnt; pr = {k: p[k].detach().requires_grad_() for k in ks}
            lg, v, fo = whole_life(pr, look[:, :, q], rest[:, :, q], felt[:, :, q], sound[:, :, q], AA[:, q], HH[:, :, q]); lp = lg.log_softmax(3); aa = a[:, :, q, None]; k = (lp.gather(3, aa)[..., 0] - lp0[:, :, q]).exp(); ad = adv[:, :, q]
            act = -f(torch.min(k * ad, k.clamp(1 - clip, 1 + clip) * ad)); know = .5 * f((v - ret[:, :, q]) ** 2) + f((fo.gather(3, aa)[..., 0] - R[:, :, q] * 10) ** 2); opt.step(p, dict(zip(ks, torch.autograd.grad((act + know).sum(), [pr[x] for x in ks], allow_unused=True))))
F.make, F.live, F.learn = make, live, learn; F.HID.update(ears=H)
stack = lambda seeds: (lambda sd: {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0] if k != 'eye'})([make('ears', s).state_dict() for s in seeds])
if __name__ == '__main__' and sys.argv[1] == 'check':
    p = stack([1, 1002, 3]); p['read.weight'] = p['read.weight'] * 5; g = torch.Generator(device=DEV).manual_seed(1); GROUP = 2; Z = live('ears', p, [{'U': 64}] * 3, g, act=True); own = lambda o: o.log_softmax(3).gather(3, Z[4][..., None])[..., 0]; lg, v, fo = whole_life(p, *Z[:4], Z[12], Z[11]); al = Z[8]; big = lambda x: [round(float(y), 6) for y in (x.abs() * al).amax((1, 2))]
    print('three births (second one asks both questions). beat by beat against one stroke, largest difference: wishes', big(own(lg) - Z[5]), 'worth', big(v - Z[6])); print('with question one silent', big(own(whole_life(p, *Z[:4], Z[12] * 0, Z[11])[0]) - Z[5]), '; with question two silent', big(own(whole_life(p, *Z[:4], Z[12], EYE.expand_as(Z[11]))[0]) - Z[5]), '| learnt weights', sum(v[0].numel() for k, v in p.items() if k not in FIXED), flush=True)
elif __name__ == '__main__' and sys.argv[1] == 'time':
    n, seeds = int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]; p = stack(seeds); opt = F.Adam(p); g = torch.Generator(device=DEV).manual_seed(1); S = torch.cuda.synchronize
    for i in range(3): S(); t0 = time.time(); Z = live('ears', p, [{'U': n}] * len(seeds), g, act=True); S(); t1 = time.time(); m1 = torch.cuda.max_memory_allocated() / 1e9; learn('ears', p, opt, Z, g); S(); print(len(seeds), 'births,', n, 'lives each: living', round(t1 - t0, 2), 's, learning', round(time.time() - t1, 2), f's | peak {m1:.1f} GB living, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB in all', flush=True)
elif __name__ == '__main__':
    src = open('flock.py', encoding='utf-8').read(); body = src[src.index("if __name__ == '__main__':"):].replace("if __name__ == '__main__':", 'if True:', 1); exec(compile(body, 'flock.py main', 'exec'), vars(F))
