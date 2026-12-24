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
show('the voice as it was carried (organ28)', lambda b: b['L'].log() - b['since'] * 0)
show('what the nights found (prior)', lp); show('all alike', lambda b: lp(b) * 0)
show('TOLD: only sheets that hear all that matters, all alike', lack); show('TOLD, prior', lambda b: lp(b) + lack(b)); show('TOLD, those that know', lambda b: lack(b) + 3 * share(b))
for g in (.5, 1, 2, 4): show(f'prior, cell record against the shelf x{g}', lambda b: lp(b) + g * cellmean(b, 'Ek'))
for g in (1, 2, 4, 8, 16): show(f'prior, mean error of these cells x-{g}', lambda b: lp(b) - g * rate(b))
for g in (1, 4, 16): show(f'all alike, mean error of these cells x-{g}', lambda b: -g * rate(b))
for g in (.25, .5, 1, 2): show(f'g_all: prior, whole evidence of that room x{g}', lambda b: lp(b) + g * b['g_all'] + torch.where(b['has'] > 0, 0., -99.))
for g in (.5, 1, 2, 4): show(f'g_known: prior, evidence of that room when it knew x{g}', lambda b: lp(b) + g * b['g_known'] + torch.where(b['has'] > 0, 0., -99.))
for g in (4, 16): show(f'g_rate: prior, mean error in that room when it knew x-{g}', lambda b: lp(b) - g * (b['g_err'] + .25) / (b['g_n'] + 1) + torch.where(b['has'] > 0, 0., -99.))
for g in (.5, 1, 2): show(f'g_first: prior, evidence of the first 64 beats there x{g}', lambda b: lp(b) + g * b['g_first'] + torch.where(b['has'] > 0, 0., -99.))
