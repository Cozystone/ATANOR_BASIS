"""(12-30, seat 기억, wall 6) Many copies of one child live and learn side by side in one process, each with its own rule for how fast every link may move.
A span = 8 visits (4 in the new kind, 4 in old kinds in turn), lived side by side from an empty mind (in the real life the mind runs on: a simplification, the same for every rule), then 2 pushes of 4 rooms, one round (one round at rate 4r moves as four rounds at r do).  A day = 100 spans.
Rules (name:speed; the speed is always told as the Adam rate that would learn this new kind just as fast at first, so equal speeds must be compared):
  adam   as now: every link moves the same length            F      a link moves less the more it means to the old rooms (over its square, not the root)
  fitX   F, and only as far as the kinds X pushed it steadily (known beforehand)      snr    F, times how steadily the link has been pushed in its own last hours (found while living)
python speeds.py NAME SCHEDULE(c*100,7*100) COPIES(adam:.0003,F:.0003,..) DICE EVERY"""
import sys, os, time; NAME, SCHED, SPEC_, DICE, EVERY = sys.argv[1], [(x.split('*')[0], int(x.split('*')[1])) for x in sys.argv[2].split(',')], [x.split(':') for x in sys.argv[3].split(',')], int(sys.argv[4]), int(sys.argv[5])
os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; NEW = sorted({k for k, _ in SCHED}); M = len(SPEC_); th = E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE)
S = {k: {a: b.to(DEV) for a, b in s.items()} for k, s in torch.load('../memory_seat/signal_map.pt').items()}; F = S['old']['sq']; used = F > 0; eps = F[used].mean() * .01; first = SCHED[0][0]
def vpush(k): s, o = S[k], S['old']; return (s['var'] + o['var']) / 8 + (.5 * (s['m'] + o['m'])) ** 2      # the mean square of a push of 2 new and 2 old rooms
def steady(X): return torch.stack([(S[x]['A'] * S[x]['B']).clamp(min=0) / (vpush(x) + 1e-30) for x in X]).mean(0)      # 0..1: how steadily the kinds X push a link
AL = {'F': used / (F + eps)}; AL['snr'] = AL['F']
for n, _ in SPEC_:
    if n.startswith('fit'): AL[n] = steady(n[3:].split('r')[0]) * AL['F']
def kappa(n, lr): s = S[first]; ab = (s['A'] * s['B'])[used]; return lr * float((ab / vpush(first).sqrt()[used]).sum() / (AL[n][used] * ab).sum())
rule = [n for n, _ in SPEC_]; lr = [float(v) for _, v in SPEC_]; isA = torch.tensor([n.startswith('adam') for n in rule], device=DEV)[:, None]; isS = torch.tensor([n.startswith('snr') for n in rule], device=DEV)[:, None]; LRA = torch.tensor([v if n.startswith('adam') else 0. for n, v in zip(rule, lr)], device=DEV)[:, None]
AK = torch.stack([torch.zeros(P, device=DEV) if n.startswith('adam') else AL[n if n in AL else n[:3]] * kappa(n if n in AL else n[:3], v) for n, v in zip(rule, lr)]); print('largest step a link may take against Adam at the same speed (99 per cent, most):', ' '.join('%s %.0f %.0f' % (n, *(lambda r: (float(r.quantile(.99)), float(r.max())))((AK[i] * vpush(first).sqrt() / v)[used][::7])) for i, (n, v) in enumerate(zip(rule, lr)) if not n.startswith('adam')))
opt = E.Adam(th); B1 = .99; m_, v_, w1, w2 = torch.zeros_like(th), torch.zeros_like(th), 0., 0.; base = None; f = lambda x: ' '.join('%+.3f' % float(v) for v in x); f2 = lambda x: ' '.join('%.2f' % float(v) for v in x)
def exam():
    b = [Y.lives(E.named(th[m:m + 8]), [(k, 150) for k in CH] + [(k, 600) for k in NEW], OP, 515010, True, floors=(.2,)) for m in range(0, M, 8)]; torch.cuda.empty_cache(); return torch.stack([torch.cat([x[k][0] for x in b]) for k in CH]), {k: torch.cat([x[k][0] for x in b]) for k in NEW}
def tell(span, k):
    global base; o, z = exam(); base = base or (o, z); d = o - base[0]; print(f'{time.time() - t0:4.0f}s {NAME} span {span:4d} ({k}) | old mean {f(d.mean(0))} | N K R y {f(d[[CH.index(c) for c in "NKRy"]].mean(0))}', *(f'| {q} {f2(z[q])}' for q in NEW), flush=True); return d.mean(0), z
print(time.strftime('%H:%M'), NAME, SCHED, 'copies', ' '.join(f'{n}:{v:g}' for n, v in zip(rule, lr)), flush=True); tell(0, '-'); span = 0
for kind, S_ in SCHED:
    for i in range(1, S_ + 1):
        span += 1; olds = [CH[(4 * span + j) % 16] for j in range(4)]; X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), [(kind, 4)] + [(k, 1) for k in olds], OP, DICE * 1000000 + span, act=True, floors=(.2,), T=64, rec=True)[1]
        last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * al) / s2(al); ad = (adv - mu) / ((s2((adv - mu) ** 2 * al) / s2(al)).sqrt() + 1e-6); Z = (X, a, LP, ad, adv + V, FE, mk, hand, last, EL, EW)
        for q in torch.stack([torch.cat([torch.randperm(4, generator=g, device=DEV)[:, None], 4 + torch.randperm(4, generator=g, device=DEV)[:, None]], 1)]).view(-1).chunk(2):      # every push: 2 new and 2 old rooms
            d = E.push(th, *[x.index_select(2, q) for x in Z], opts, cnt=(mk.index_select(2, q) & 1).sum((1, 2)).float()); d = torch.where(d.isfinite(), d, torch.zeros_like(d)); d = d * (20. / (d.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.)
            gate = torch.where(isS, ((m_ / max(w1, 1e-9)) ** 2 - v_ / max(w1, 1e-9) * (w2 / max(w1, 1e-9) ** 2)).clamp(min=0) / (v_ / max(w1, 1e-9) + 1e-30), torch.ones_like(d)) if w1 > 0 else torch.where(isS, torch.zeros_like(d), torch.ones_like(d))
            was = th.clone(); opt.step(th, d, LRA); th.copy_(torch.where(isA, th, was - AK * gate.clamp(max=1) * d)); m_.lerp_(d, 1 - B1); v_.lerp_(d * d, 1 - B1); w1 = B1 * w1 + 1 - B1; w2 = B1 * B1 * w2 + (1 - B1) ** 2
        if i % EVERY == 0 or i == S_: tell(span, kind)
torch.save(th.cpu(), f'../memory_seat/{NAME}_th.pt'); print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
