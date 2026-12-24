# the rooms inside the card against the old rooms: three ways of living (the true answer, dice, a grown brain), beat by beat averages
import torch, engine as E, sys
from engine import *
F.FIRM = FIRM; N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
@torch.no_grad()
def old(k, hid, way, floor, harm, seed):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = floor; w = I.WORLDS[k](N, g, hid); w.harm = harm; out = []; i = torch.arange(N, device=DEV)
    for t in range(L):
        w.sense(); b = w.best; look = w.look; st = w.store.clone(); lamp = w.lamp.float(); snd = w.sound
        if way == 'answer': a = b if not hasattr(w, 'wire') else (w.wire == b[:, None]).long().argmax(1)
        else: a = torch.randint(0, A, (N,), generator=g, device=DEV)
        r, e, ok, pr, _ = w.step(a); out.append(torch.stack([st.mean(), lamp.mean(), (snd ** 2).sum(1).mean(), (look ** 2).sum((1, 2)).mean(), r.mean(), (r ** 2).mean(), ok.float().mean(), pr.float().mean(), (ok & pr).float().mean(), (e == K).float().mean(), (look[:, 0, 0] * look[:, 1, 1]).mean(), w.alive.float().mean()]))
    I.Base.floor = 0.; return torch.stack(out)
def new(k, hid, way, floor, harm, seed):
    kinds = torch.full((N,), KINDS.index(k), dtype=torch.uint8, device=DEV); X, a, _, _, R, mk, end, _ = live(born([1]), kinds, seed, RECORD | (HID if hid else 0) | (ANSWER if way == 'answer' else DICE), harm=torch.tensor([harm], device=DEV), floor=floor)
    X, R, mk = X[0], R[0], mk[0]; ok, pr, al = (mk >> 1 & 1).float(), (mk >> 2 & 1).float(), (mk & 1).float(); e = torch.cat([X[1:, :, 34 + 8:34 + 12], torch.zeros(1, N, 4, device=DEV)]); al1 = torch.cat([al[1:].mean(1), al[-1:].mean(1)])
    return torch.stack([X[..., 32].mean(1), X[..., 33].mean(1), (X[..., 24:32] ** 2).sum(2).mean(1), (X[..., :24] ** 2).sum(2).mean(1), R.mean(1), (R ** 2).mean(1), ok.mean(1), pr.mean(1), (ok * pr).mean(1), e[..., 3].mean(1), (X[..., 0] * X[..., 9]).mean(1), al1], 1)
names = 'store lamp sound look feel feel2 right asked right&asked rested cross alive'.split(); worst = 0
for k in KINDS:
    for hid in (False, True):
        for way, floor, harm in (('answer', 0., 1.), ('dice', .2, 1.), ('dice', 0., .3)):
            a, b, c = old(k, hid, way, floor, harm, 1), old(k, hid, way, floor, harm, 2), new(k, hid, way, floor, harm, 3); a[:, 9] *= way == 'dice' and floor > 0; b[:, 9] *= way == 'dice' and floor > 0; c[:, 9] *= way == 'dice' and floor > 0
            a[-1, 9] = b[-1, 9] = c[-1, 9] = 0; a[-1, 11] = b[-1, 11] = c[-1, 11] = 0
            noise = ((a - b) ** 2).mean(0).sqrt(); d = (((a + b) / 2 - c) ** 2).mean(0).sqrt(); z = d / (noise * .87 + 1e-5); q = z.argmax(); worst = max(worst, float(z.max())); print(k, 'exam ' if hid else 'lived', f'{way:6s} floor {floor} harm {harm}: largest difference / dice noise {float(z.max()):.2f} at {names[int(q)]} ({float(d[q]):.4f} against {float(noise[q]):.4f}), right among asked old {float(a[:, 8].sum() / a[:, 7].sum().clamp(min=1e-9)):.3f} new {float(c[:, 8].sum() / c[:, 7].sum().clamp(min=1e-9)):.3f}', flush=True)
print('worst', worst)
