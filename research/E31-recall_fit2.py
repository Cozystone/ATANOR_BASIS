"""Ways of recalling, compared on the logs of recall_log.py: how often the shelf names the good thing at the very first beat back (nothing has happened yet) and over beats 1-8 with the evidence since."""
import sys, torch; import laws as Lw
torch.set_num_threads(16); logs = [torch.load(f, weights_only=False) for f in sys.argv[1:]]; res = {}
def gather(d):
    R, order, ev = d['R'], d['order'], d['ev']; out = []
    x, kn, on = ev['x'].float(), ev['known'].float(), ev['on'].float()[..., None]; rooms = ev['room']
    for b in d['back']:
        r = b['room']; q = order.index(r); f = dict(b); n, m = b['L'].shape
        if r < R:
            sel = rooms == r; X, K_, O_, id0 = x[sel], kn[sel], on[sel], ev['id'][sel][0]; same = (b['id'][:, :, None] == id0[:, None]).float(); al = lambda v: (same @ v[..., None])[..., 0]; f['has'] = same.sum(2); L = ev['L'][sel].float()
            rel = (-X - (L * (-X).exp()).sum(2, keepdim=True).clamp(min=1e-30).log()) * O_; f['g_all'], f['g_known'], f['g_err'], f['g_n'], f['g_rel'] = al((-X * O_).sum(0)), al((-X * O_ * K_).sum(0)), al((X * O_ * K_).sum(0)), al((O_ * K_).sum(0)), al((rel * K_).sum(0)); f['g_first'] = al((-X[:64] * O_[:64]).sum(0))
        s = rooms == 100 + q; s = s.nonzero()[:, 0][:b['beat']] if s.any() else s.nonzero()[:, 0]; f['since'] = (-(x[s] * on[s])).sum(0) if len(s) else torch.zeros(n, m)
        out.append(f)
    return R, out
data = [gather(d) for d in logs]
def names(rule, first=True, old=True):
    acc = []
    for R, bs in data:
        a = [];
        for b in bs:
            if (b['room'] < R) != old or (first and b['beat']): continue
            v = rule(b); v = (v - v.amax(1, keepdim=True)).exp(); s = (v[..., None] * b['each']).sum(1); s = s + 1e-6 * torch.rand(s.shape); a.append((s.argmax(1) == b['good']).float().mean().item())
        acc.append(sum(a) / len(a))
    return acc
want = lambda b: torch.stack([(b['kind_att'] == Lw.LOOK).float(), (b['kind_att'] == Lw.PLACE).float(), (b['kind_when'] == Lw.BOTH).float(), torch.zeros(len(b['L'])), torch.ones(len(b['L'])), torch.zeros(len(b['L']))], 1)[:, None]
lp = lambda b: b['pri'].log(); share = lambda b: b['know'].float().mean(2); kn = lambda b: b['know'].float(); cellmean = lambda b, k: (b[k] * kn(b)).sum(2) / kn(b).sum(2).clamp(min=1)
rate = lambda b, a=1., p=.25: ((b['X'] * kn(b)).sum(2) + a * p) / ((b['Nk'] * kn(b)).sum(2) + a)
fit = lambda b: ((want(b) - b['pk']).clamp(min=0).sum(2) == 0); lack = lambda b: torch.where(fit(b), 0., -99.)
show = lambda name, rule: print(f"{name:58s} first beat " + ' '.join(f'{v:.2f}' for v in names(rule)) + ' | beats 1-8 ' + ' '.join(f'{v:.2f}' for v in names(lambda b: rule(b) + b['since'], False)) + (' | never seen, first beat ' + ' '.join(f'{v:.2f}' for v in names(rule, True, False)) if 'g_' not in name else ''), flush=True)

z0 = lambda b: lp(b) * 0
def names2(wfun, first=True, old=True):      # a weight for each sheet and each thing
    acc = []
    for R, bs in data:
        a = []
        for b in bs:
            if (b['room'] < R) != old or (first and b['beat']): continue
            w = wfun(b); w = w * b['since'].sub(b['since'].amax(1, keepdim=True)).exp()[..., None]; s_ = (w * b['each']).sum(1); s_ = s_ + 1e-6 * torch.rand(s_.shape); a.append((s_.argmax(1) == b['good']).float().mean().item())
        acc.append(sum(a) / len(a))
    return acc
show2 = lambda name, w: print(f"{name:70s} first beat " + ' '.join(f'{v:.2f}' for v in names2(w)) + ' | beats 1-8 ' + ' '.join(f'{v:.2f}' for v in names2(w, False)) + ' | never, first ' + ' '.join(f'{v:.2f}' for v in names2(w, True, False)) + ' 1-8 ' + ' '.join(f'{v:.2f}' for v in names2(w, False, False)), flush=True)
one = lambda b: torch.ones_like(b['each']); p3 = lambda b: b['pri'][..., None].expand_as(b['each']); N, X, Ek = (lambda b: b['Nk']), (lambda b: b['X']), (lambda b: b['Ek'])
show2('prior', p3); show2('all alike', one); show2('TOLD', lambda b: fit(b).float()[..., None].expand_as(b['each']))
for a in (.1, 1): show2(f'cell error rate -> exp(-16 rate), a {a}', lambda b: (-16 * (X(b) + a * .25) / (N(b) + a)).exp())
for g in (4, 8, 32, 64): show2(f'cell error rate -> exp(-{g} rate), a 1', lambda b: (-g * (X(b) + .25) / (N(b) + 1)).exp())
for q in (1, 2, 4): show2(f'precision (n+1)/(error+.25), power {q}', lambda b: ((N(b) + 1) / (X(b) + .25)) ** q)
for q in (.5, 1, 2): show2(f'total errors of the cell exp(-{q} X)', lambda b: (-q * X(b)).exp())
for g in (.5, 1, 2): show2(f'record against the shelf, all alike x{g}', lambda b: (g * Ek(b).clamp(-6, 6)).exp())
for g in (.5, 1, 2): show2(f'record against the shelf, whole sheet x{g}', lambda b: (g * cellmean(b, 'Ek').clamp(-6, 6)).exp()[..., None].expand_as(b['each']))
show2('whole sheet: mean error x-16', lambda b: (-16 * rate(b)).exp()[..., None].expand_as(b['each']))
show2('whole sheet: mean error x-32', lambda b: (-32 * rate(b)).exp()[..., None].expand_as(b['each']))
show2('whole sheet: mean error x-16, only if it knows all three', lambda b: ((-16 * rate(b)).exp() * (share(b) > .99))[..., None].expand_as(b['each']))
hs = lambda b: b['pk'].sum(2)
for g in (.5, 1): show2(f'number of senses x{g}', lambda b: (g * hs(b)).exp()[..., None].expand_as(b['each']))
show2('number of senses x.5 and mean error x-16', lambda b: (.5 * hs(b) - 16 * rate(b)).exp()[..., None].expand_as(b['each']))
gk = lambda b, g: (g * (b['g_known'] - b['g_known'].amax(1, keepdim=True))).exp()[..., None].expand_as(b['each']) * (b['has'] > 0)[..., None]
R0 = lambda f: (lambda b: f(b) if 'g_known' in b else one(b))
for g in (.25, .5, 1): show2(f'gist: evidence of that room when it knew x{g}, all alike', R0(lambda b: gk(b, g)))
show2('gist x.5 and mean error x-16', R0(lambda b: gk(b, .5) * (-16 * rate(b)).exp()[..., None]))
