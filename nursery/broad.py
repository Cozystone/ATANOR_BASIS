"""Real infants with a wide memory (12-24 17:35): no teacher, only their own wholeness, whole lives, the same learning as every infant before (flock.py).
net 'wide' = net 'corr' (176 core, 12 rows of fading, error-mending sheet, thin reading), except for what the sheet is asked by and written under:
   corr   asked by the look of a thing; what to write under is learnt
   wide   both by NC cells wired at random at birth to the whole situation of a thing (look, place, lamp, own store, sound); the ON strongest speak. Never told which part of the situation matters. FEWER learnt weights than corr.
Twins: the same seed gives both nets the same birth weights in every part they share.
homes 'U': the laws of laws.py, where a sound is heard in most lives and never matters. exam (hid): the sound is what matters (one kind of rule a life, never changing), in no life of theirs before.
homes 'O': all laws, sound too; the same exam.
   QUEUE=.. python broad.py SLOTS      python broad.py check"""
import os, sys, torch
import flock as F, infant2 as I, laws as Lw
from infant2 import DEV, K, D, A, W, L
from torch.nn import functional as f_
NC, ON, Q, H = int(os.environ.get('NC', 2048)), int(os.environ.get('ON', 20)), 12, 176; U = D + K + 2 + W; E3 = torch.eye(K, device=DEV); EYE = F.EYE; lin = F.lin
def wiring(seed):
    g = torch.Generator().manual_seed(9000 + seed); r = lambda d, p: torch.randn(NC, d, generator=g) * (torch.rand(NC, 1, generator=g) < p) * 1.6
    return torch.cat([r(D, .7), r(K, .6), r(2, .5), r(W, .4)], 1).T
class WU(Lw.WL):
    home = 'nosound'
    def start(s):
        keep, Lw.WL.nursery = Lw.WL.nursery, s.home; super().start(); Lw.WL.nursery = keep
        if s.hid: s.when[:] = Lw.SOUND; s.turn[:] = 0; s.att = s.att[:, :1].expand(-1, 4).clone(); st = s.ri(2, s.n) + 1; s.idx = torch.stack([s.idx[:, 0], (s.idx[:, 0] + st) % 3, s.idx[:, 2], s.idx[:, 3]], 1); s.quiet[:] = False
class WO(WU): home = 'open'
assert 'U' not in I.WORLDS and 'O' not in I.WORLDS; I.WORLDS['U'], I.WORLDS['O'] = WU, WO
old_make, old_live, old_learn, old_fwd = F.make, F.live, F.learn, F.fwd
class Born:
    def __init__(s, sd): s.sd = sd
    def state_dict(s): return s.sd
def make(net, seed):
    if net != 'wide': return old_make(net, seed)
    sd = {k: v for k, v in old_make('corr', seed).state_dict().items() if not k.startswith(('look.', 'pre.')) and k != 'eye'}; return Born({**sd, 'WIRE': wiring(seed)})
def core(p, x, h):      # M T n .. -> M T n H
    M, T, n = x.shape[:3]
    if T == 1: xw = (torch.bmm(x.flatten(1, 2), p['cell.weight_ih_l0'].transpose(1, 2)) + p['cell.bias_ih_l0'][:, None]).view(M, T, n, 3 * H).transpose(0, 1); return F.gru(xw, p['cell.weight_hh_l0'].transpose(1, 2), p['cell.bias_hh_l0'][:, None], h).transpose(0, 1)
    return torch.stack([torch.gru(x[m], h[m:m + 1].contiguous(), [p[f'cell.{q}_l0'][m] for q in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')], True, 1, 0., torch.is_grad_enabled(), False, False)[0] for m in range(M)])
def heads(p, look, sound, y, q):
    z = lin(p, 'see', look) + p['where'][:, None, None] + lin(p, 'ctx', torch.cat([y, sound], 3))[:, :, :, None] + lin(p, 'read', q); z = lin(p, 'thing.1', torch.tanh(z)); o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', y))).view(*y.shape[:3], A, 2) + f_.pad(z, (0, 0, 0, 1)); return F.firm(o[..., 0]), lin(p, 'val', y)[..., 0], o[..., 1]
def lessons(p, y): g, keep = lin(p, 'gate', y).sigmoid().unbind(3); return g, keep.clamp(min=1e-6), torch.tanh(lin(p, 'post', y))
@torch.no_grad()
def alight(p, look, rest, sound):      # M n K ..: the strongest cells of every thing in view
    M, n = look.shape[:2]; u = torch.cat([look, E3.expand(M, n, K, K), rest[:, :, None].expand(-1, -1, K, -1), sound[:, :, None].expand(-1, -1, K, -1)], 3); v = torch.bmm(u.view(M, n * K, U), p['WIRE']).view(M * n, K, NC); kv, ki = v.topk(ON, -1, sorted=False); return ki, f_.normalize(kv.clamp(min=0), dim=-1)
class Sheet:      # the sheet as the list of what was written: same sums as a full one, bounded by the life
    def __init__(s, B): s.C, s.wi, s.wv, s.ki = torch.zeros(B, 0, Q, device=DEV), torch.zeros(B, 0, dtype=torch.long, device=DEV), torch.zeros(B, 0, device=DEV), None
    def beat(s, p, look, rest, felt, sound, y):
        M, n = look.shape[:2]; B = M * n; g, keep, post = [x.reshape(B, *x.shape[3:]) for x in lessons(p, y)]; t = s.C.shape[1]; hit = felt[..., D:D + K].reshape(B, K)
        if s.ki is None: li, lv = torch.zeros(B, ON, dtype=torch.long, device=DEV), torch.zeros(B, ON, device=DEV)
        else: li, lv = (s.ki * hit[:, :, None].long()).sum(1), (s.kv * hit[:, :, None]).sum(1)
        own = (torch.zeros(B, NC, device=DEV).scatter_(1, li, lv).gather(1, s.wi) * s.wv).view(B, t, ON).sum(2) if t else None; err = post - torch.bmm(own[:, None], s.C)[:, 0] if t else post; s.C = torch.cat([s.C * keep[:, None, None], (err * g[:, None])[:, None]], 1); s.wi, s.wv = torch.cat([s.wi, li], 1), torch.cat([s.wv, lv], 1)
        s.ki, s.kv = alight(p, look, rest, sound); gram = (torch.zeros(B, K, NC, device=DEV).scatter_(2, s.ki, s.kv).gather(2, s.wi[:, None].expand(-1, K, -1)) * s.wv[:, None]).view(B, K, t + 1, ON).sum(3); return torch.bmm(gram, s.C).view(M, 1, n, K, Q), gram
def whole_life(p, look, rest, felt, sound, R):
    """the same life at one stroke, with the grams kept from living it: R  B x T x K x T (what each thing in view shares with each lesson written)"""
    M, T, n = look.shape[:3]; B = M * n; y = core(p, torch.cat([look.flatten(3), sound, rest, felt], 3), torch.zeros(M, n, H, device=DEV)); g, keep, post = [x.transpose(1, 2).reshape(B, T, *x.shape[3:]) for x in lessons(p, y)]
    with torch.no_grad(): came = felt[..., D:D + K].transpose(1, 2).reshape(B, T, K); G = torch.zeros(B, T, T, device=DEV); G[:, 1:] = (R[:, :-1] * came[:, 1:, :, None]).sum(2); G = G.tril(-1)
    lk = keep.log().cumsum(1); dec = (lk[:, :, None] - lk[:, None]).clamp(max=0).exp().tril(); X = torch.eye(T, device=DEV) + (g / keep)[:, :, None] * G * dec; c = torch.linalg.solve_triangular(X, g[..., None] * post, upper=False); q = torch.bmm((R * dec[:, :, None]).flatten(1, 2), c).view(M, n, T, K, Q).transpose(1, 2); return heads(p, look, sound, y, q)
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False, beats=L, worlds=None):
    if net != 'wide' and beats == L and worlds is None: return old_live(net, p, plan, g, hid, harm, act, reset)
    assert all(q == plan[0] for q in plan), 'one home per flock'; M = len(plan); (k, n), = plan[0].items(); N = M * n; w = (worlds or I.WORLDS[k])(N, g, hid); i = torch.arange(N, device=DEV); V = lambda x: x.view(M, 1, n, *x.shape[1:]); felt = torch.zeros(N, D + 2 * A + 1, device=DEV); Z = [[] for _ in range(11)]; Rs = torch.zeros(N, beats, K, beats, device=DEV) if act and net == 'wide' else None; h, sh = torch.zeros(M, n, H if net == 'wide' else F.HID[net], device=DEV), Sheet(N)
    if harm is not None: w.harm = harm.repeat_interleave(n)
    for t in range(beats):
        w.sense(); ob = (w.look, torch.stack([w.store, w.lamp], 1), felt, w.sound); al = w.alive.float()
        if net == 'wide':
            if reset: h, sh = h * 0, Sheet(N)
            y = core(p, torch.cat([V(w.look).flatten(3), V(w.sound), V(ob[1]), V(felt)], 3), h); h = y[:, 0]; q, gram = sh.beat(p, *[V(x)[:, 0] for x in ob], y); lg, v, _ = heads(p, V(w.look), V(w.sound), y, q)
            if Rs is not None: Rs[:, t, :, :t + 1] = gram
        else: h, lg, v, _ = old_fwd(net, p, *map(V, ob), h * 0 if reset else h)
        lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1); rw, e, ok, pr, _ = w.step(a)
        for z, x in zip(Z, (*ob, a, lp[i, a], v.reshape(N), rw, al, ok.float(), pr.float())): z.append(x)
        felt = torch.cat([f_.pad(ob[0], (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    return [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z] + ([Rs.view(M, n, beats, K, beats)] if Rs is not None else [])
def learn(net, p, opt, Z, g, epochs=4, parts=4, clip=.2, lam=.95):      # flock.learn, word for word, with the grams along
    if net != 'wide': return old_learn(net, p, opt, Z, g)
    GAM = F.GAM; look, rest, felt, sound, a, lp0, V, R, M, _, _, RG = Z; m_, T, n = a.shape; adv = torch.zeros_like(R); last = nextv = torch.zeros(m_, n, device=DEV); s2 = lambda x: x.sum((1, 2), keepdim=True)
    for t in reversed(range(T)):
        on = M[:, t + 1] if t + 1 < T else torch.zeros(m_, n, device=DEV); d = R[:, t] * 10 + GAM * nextv * on - V[:, t]; last = d + GAM * lam * last * on; adv[:, t] = last; nextv = V[:, t]
    ret = adv + V; mu = s2(adv * M) / s2(M); sd = (s2((adv - mu) ** 2 * M) / s2(M)).sqrt(); adv = (adv - mu) / (sd + 1e-6); ks = [k for k in p if k != 'WIRE']
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            m = M[:, :, q]; cnt = m.sum((1, 2)); f = lambda x: (x * m).sum((1, 2)) / cnt; pr = {k: p[k].detach().requires_grad_() for k in ks}
            lg, v, fo = whole_life(pr, look[:, :, q], rest[:, :, q], felt[:, :, q], sound[:, :, q], RG[:, q].flatten(0, 1)); lp = lg.log_softmax(3); aa = a[:, :, q, None]; k = (lp.gather(3, aa)[..., 0] - lp0[:, :, q]).exp(); ad = adv[:, :, q]
            act = -f(torch.min(k * ad, k.clamp(1 - clip, 1 + clip) * ad)); know = .5 * f((v - ret[:, :, q]) ** 2) + f((fo.gather(3, aa)[..., 0] - R[:, :, q] * 10) ** 2); opt.step(p, dict(zip(ks, torch.autograd.grad((act + know).sum(), [pr[x] for x in ks], allow_unused=True))))
F.make, F.live, F.learn, F.HID['wide'] = make, live, learn, H
if __name__ == '__main__' and sys.argv[1] == 'check':
    sd = [make('wide', s).state_dict() for s in (1, 2)]; p = {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0]}; g = torch.Generator(device=DEV).manual_seed(1); Z = live('wide', p, [{'U': 64}] * 2, g, act=True); lg, v, fo = whole_life(p, *Z[:4], Z[11].flatten(0, 1)); lp = lg.log_softmax(3).gather(3, Z[4][..., None])[..., 0]; al = Z[8]
    print('living it beat by beat against the same life at one stroke: largest difference in', 'wishes', float(((lp - Z[5]) * al).abs().max()), 'worth', float(((v - Z[6]) * al).abs().max()), '| learnt weights: wide', sum(v[0].numel() for k, v in p.items() if k != 'WIRE'), 'corr', sum(v.numel() for k, v in old_make('corr', 1).state_dict().items() if k != 'eye'))
elif __name__ == '__main__':
    src = open('flock.py', encoding='utf-8').read(); body = src[src.index("if __name__ == '__main__':"):].replace("if __name__ == '__main__':", 'if True:', 1); exec(compile(body, 'flock.py main', 'exec'), vars(F))
