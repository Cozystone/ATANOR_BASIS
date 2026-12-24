"""Is what goes on inside worth listening to?  (the other half of link three, 12-24 19:10)   A ruler, no rearing.
Real infants (net wide, half grown) live whole lives in rooms of every sort; beside them the untrained memory of ears.py looks on: it writes what the infant reached and how it felt, and is asked at every beat which of the three things is the good one.
Asked: does it foretell better if its sheets may also hear the infant's own inner state (the core's 176 numbers, as lived), or a fixed untaught echo of what happened lately?
Right thing named, beats 24-64 / last quarter of 256; chance .33.      python organ22.py SEEDS AT NET"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
seeds, at, net = sys.argv[1].split(','), sys.argv[2], sys.argv[3]; sys.argv = ['x', 'none']
import torch, laws as Lw, infant2 as I, broad as Bd
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
MS, C, ON, RATE, BETA, RHO, AW = 24, 128, 6, .4, 2., .97, 12; n = int(os.environ.get('N', 48)); T = 256; I.Base.floor = .2
sd = [torch.load(f'out/snap/full{net}_U_{s}_u{at}.pt', weights_only=True, map_location=DEV) for s in seeds]; p = {k: torch.stack([q[k].float() for q in sd]) for k in sd[0] if k != 'eye'}; M = len(seeds); N = M * n; E3 = torch.eye(K, device=DEV)
def world(f):
    class R(Lw.WL):
        fixed, log = f, []
        def sense(s): super().sense(); s.log.append(s.v.clone())
    return R
def mem(senses, seed, V, hit, raw):      # senses: name -> T N (K) d
    g = torch.Generator().manual_seed(seed); ks = list(senses); pick = torch.rand(MS, len(ks), generator=g) < .5; pick[pick.sum(1) == 0, 0] = True; w = torch.cat([torch.randn(MS, C, senses[k].shape[-1], generator=g) * (torch.rand(MS, C, 1, generator=g) < .7) * 1.6 * pick[:, i][:, None, None] for i, k in enumerate(ks)], 2).view(MS * C, -1).T.to(DEV); keep = torch.exp(-1 / 1024 ** torch.rand(MS, generator=g)).to(DEV)[None, :, None, None]
    S = torch.zeros(N, MS, C, 2, device=DEV); miss = torch.zeros(N, MS, device=DEV); b = torch.arange(N, device=DEV); right = []
    for t in range(T):
        u = torch.cat([x[t] if x.dim() == 4 else x[t][:, None].expand(-1, K, -1) for x in senses.values()], 2); v = (u @ w).view(N, K, MS, C); kv, ki = v.topk(ON, -1, sorted=False); kv = F.normalize(kv.clamp(min=0), dim=-1); each = (S[:, None].expand(-1, K, -1, -1, -1).gather(3, ki[..., None].expand(-1, -1, -1, -1, 2)) * kv[..., None]).sum(3); q = (each * (-BETA * miss).softmax(1)[:, None, :, None]).sum(2); right.append((q[..., 0] + 1e-4 * torch.rand(N, K, device=DEV)).argmax(1) == V[t].argmax(1))
        j, on = hit[t].clamp(max=K - 1), (hit[t] < K).float(); y = torch.stack([torch.where(V[t][b, j] > 0, 1., -.5), raw[t]], 1); e = (y[:, None] - each[b, j]) * on[:, None, None]; miss = RHO * miss + e[..., 1] ** 2; aw = v.amax(1); S = S * (1 - (aw >= aw.topk(AW, -1).values[..., -1:])[..., None] * (1 - keep)); S.scatter_add_(2, ki[b, j][..., None].expand(-1, -1, -1, 2), RATE * e[:, :, None] * kv[b, j][..., None])
    r = torch.stack(right).float().view(T, M, n).mean(2); return [r[24:64].mean().item(), r[192:].mean().item()]
ROOMS = dict(sound_look=Lw.SOUNDS['sound_look'], sound_place_X=Lw.SOUNDS['sound_place_X'], lamp_place=Lw.LAMPS['lamp_place'], look=Lw.OLD['look'], lamp_look_often=Lw.OLD['lamp_look_often'], after_look=Lw.NEW['after_look'], after_place=Lw.NEW['after_place'], clock_look=Lw.NEW['clock_look'], hunger_look=dict(when=Lw.HUNGER, att=Lw.LOOK, turn=0, cross=0))
ge = torch.Generator().manual_seed(9); qe, we = torch.linalg.qr(torch.randn(64, 64, generator=ge))[0].to(DEV), None
print(f'{net} {",".join(seeds)} at {at}: right thing named by the memory that looks on, 24-64 / last quarter', flush=True)
for name, f in ROOMS.items():
    g = torch.Generator(device=DEV).manual_seed(11); wd = world(f); wd.log = []; Z = Bd.live(net, p, [{'x': n}] * M, g, False, beats=T, worlds=wd); look, rest, felt, sound, a, _, _, R, _, ok = Z[:10]; y = Bd.core(p, torch.cat([look.flatten(3), sound, rest, felt], 3), torch.zeros(M, n, 176, device=DEV)); fl = lambda x: x.transpose(0, 1).flatten(1, 2); V = torch.stack(wd.log)
    nx = fl(felt)[1:]; hit = torch.cat([nx[:, :, D:D + A].argmax(-1), torch.full((1, N), K, device=DEV)]); raw = torch.cat([nx[..., -1], torch.zeros(1, N, device=DEV)]); inp = torch.cat([fl(felt), fl(sound), fl(look).mean(2)], 2)
    if we is None: we = torch.randn(inp.shape[-1], 64, generator=ge).to(DEV) * .8
    ec, es = torch.zeros(N, 64, device=DEV), []
    for t in range(T): ec = torch.tanh(.9 * ec @ qe + inp[t] @ we); es.append(ec)
    base = dict(look=fl(look), place=E3.expand(T, N, K, K), lamp=fl(rest)[..., 1:], belly=fl(rest)[..., :1], sound=fl(sound), felt=fl(felt)); h, echo = F.normalize(fl(y), dim=-1), F.normalize(torch.stack(es), dim=-1); row = {}
    for tag, extra in (('six senses', {}), ('+ inner state', dict(h=h)), ('+ echo', dict(echo=echo))): z = [mem({**base, **extra}, sd_, V, hit, raw) for sd_ in (78, 79)]; row[tag] = [sum(q[i] for q in z) / 2 for i in (0, 1)]
    print(f'   {name:16s} the infant itself {ok[:, 192:].mean():.2f} | ' + ' | '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k, v in row.items()), flush=True)
