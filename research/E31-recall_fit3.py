"""Which signs tell who should be heard on coming back? (12-24 21:30)  Weight of sheet m for thing j = exp(a . signs), over those that know; signs fitted on some wirings, read on others.   python recall_fit3.py TRAIN.. -- TEST.."""
import sys, torch, itertools; torch.set_num_threads(12); i = sys.argv.index('--'); tr, te = sys.argv[1:i], sys.argv[i + 1:]; TH = .5
def load(fs):
    out = {}; ds = [torch.load(f, weights_only=False) for f in fs]
    for d in ds:
        for b in d['back']:
            r = b['room']; age = -1 if r >= d['R'] else d['R'] - r; b['ago'] = torch.full((len(b['good']),), age); [out.setdefault(k, []).append(v) for k, v in b.items() if torch.is_tensor(v)]
    return {k: torch.cat(v) for k, v in out.items()}
A, B = load(tr), load(te); GR = {'1-3': (1, 3), '4-12': (4, 12), '13-24': (13, 24), '25+': (25, 99), 'never': (-1, -1)}
def signs(b):
    kn = (b['sm'] >= TH).float(); M = b['L'].shape[1]; e = lambda v: v[..., None].expand_as(b['sm']); rate = (b['X'] + .25) / (b['N'] + 1); sh = kn.mean(2); srate = ((b['X'] * kn).sum(2) + .25) / ((b['N'] * kn).sum(2) + 1); merit = (b['use'] / b['age'].clamp(min=1)).clamp(min=.02 / M).log()
    return kn, dict(rate=rate, srate=e(srate), logn=(1 + b['N']).log(), senses=e(b['pk'].sum(2)), merit=e(merit), prior=e(b['pri'].clamp(min=1e-6).log()), known=e(sh), since=(1 + b['since']).log(), match=b['sm'], size=b['each'][..., 0].abs(), full=e(b['full']), age=e((1 + b['age']).log()))
ka, sa = signs(A); kb, sb = signs(B)
def score(b, w, soft=False): v = (w[..., None] * b['each'][..., :1]).sum(1)[..., 0]; return v
def names(b, w): v = score(b, w); v = v + 1e-6 * torch.rand_like(v); ok = (v.argmax(1) == b['good']).float(); return ' '.join(f"{k} {ok[(b['ago'] >= lo) & (b['ago'] <= hi)].mean():.2f}" for k, (lo, hi) in GR.items()) + f" | all {ok[b['ago'] > 0].mean():.3f}"
W = lambda kn, z: (z - (z.masked_fill(kn == 0, -99)).amax(1, keepdim=True)).exp() * kn
print('now (L over all things)      ', names(B, B['L'][..., None] * 1.)); print('told                         ', names(B, B['fit'].float()[..., None] * kb)); print('all who know, alike          ', names(B, kb))
for g in (8, 16, 32): print(f'sheet error rate x-{g}, knowers', names(B, W(kb, -g * sb['srate'])))
def fit(use, steps=400):
    Xa = torch.stack([sa[k] for k in use], -1); mu, sd = Xa[ka > 0].mean(0), Xa[ka > 0].std(0).clamp(min=1e-3); Xa = (Xa - mu) / sd; Xb = (torch.stack([sb[k] for k in use], -1) - mu) / sd; a = torch.zeros(len(use), requires_grad=True); lt = torch.zeros((), requires_grad=True); opt = torch.optim.Adam([a, lt], lr=.05); old = A['ago'] > 0
    for _ in range(steps):
        z = (Xa * a).sum(-1).masked_fill(ka == 0, -99); w = (z - z.amax(1, keepdim=True).detach()).exp() * ka; v = (w * A['each'][..., 0]).sum(1) / w.sum(1).clamp(min=1e-6); loss = torch.nn.functional.cross_entropy(v[old] * (2 + lt).exp(), A['good'][old]) + 1e-3 * (a ** 2).sum(); opt.zero_grad(); loss.backward(); opt.step()
    a = a.detach(); z = (Xb * a).sum(-1).masked_fill(kb == 0, -99); return a / sd, names(B, (z - z.amax(1, keepdim=True)).exp() * kb)
al = list(sa)
for use in (al, ['srate'], ['rate'], ['srate', 'logn'], ['srate', 'senses'], ['srate', 'merit'], ['srate', 'known'], ['srate', 'since'], ['srate', 'rate', 'logn'], ['srate', 'merit', 'senses'], ['srate', 'known', 'senses'], ['srate', 'known', 'merit'], ['srate', 'prior'], ['srate', 'size'], ['srate', 'match']): a, r = fit(use); print(f"fitted {' '.join(f'{k} {v:+.2f}' for k, v in zip(use, a.tolist())):60s} | {r}", flush=True)
