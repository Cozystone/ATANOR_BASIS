"""seat maker, 12-30, wall 4: what is a THING?  Until now we told the child: whatever differs from the empty table.  Here nobody tells it, and the table wears another cloth at every look, so there is no empty table to compare with.
The hand that knows how to get to a place goes to a place in the picture; it meets something or it does not.  A small net that sees the whole picture learns only from that: 'would my hand meet something there?'  At first the places are drawn by lot; later half of them are where it thinks something is.
python find.py learn DICE ROUNDS TRIES   -> find_DICE.pt       (exam on the way: pictures with cloths and things never met; its three highest places, are they the three things?)
Rivals: the same net unlearnt; the plain eye for contrast (a patch unlike its surroundings); the old rule with the wood table in mind although a cloth lies on it; the old rule told the bare cloth (ceiling)."""
import sys, os, time, copy, numpy as np, torch, torch.nn as nn, cv2; from torch.nn import functional as F; import arms as A, hand as Hd
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; TOP, BOT, LEFT, RIGHT = 34, 168, 62, 258      # the part of the picture where things can lie and the hand can go
class Find(nn.Module):      # whole picture (half size) -> how likely the hand is to meet something, for every eighth dot
    def __init__(s): super().__init__(); s.net = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 5, 2, 2), nn.GELU(), nn.Conv2d(32, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 1, 1))
    def forward(s, x): x = F.avg_pool2d(x.permute(0, 3, 1, 2).float() / 255 - .45, 2) * 3; return s.net(x)[:, 0]      # n x 25 x 40
def at(m, xy): g = torch.stack([(xy[:, 0] + .5) / A.W * 2 - 1, (xy[:, 1] + .5) / A.H * 2 - 1], 1)[:, None, None]; return F.grid_sample(m[:, None], g, align_corners=False)[:, 0, 0, 0]
def cloth(r, films, kind=None):
    k = kind or r.choice(['plain', 'cloud', 'stripes', 'film']); c1, c2 = r.integers(40, 225, (2, 3)).astype(float); y, x = np.mgrid[0:100, 0:160]
    if k == 'plain': z = np.zeros((100, 160))
    elif k == 'cloud': z = cv2.resize(r.random((int(r.integers(3, 14)), int(r.integers(4, 20)))).astype(np.float32), (160, 100), interpolation=cv2.INTER_CUBIC)
    elif k == 'stripes': t = r.random() * np.pi; z = (np.sin((x * np.cos(t) + y * np.sin(t)) * r.uniform(.12, .8)) > r.uniform(-.5, .5)).astype(float)
    elif k == 'checks': q = int(r.integers(6, 22)); z = ((x // q + y // q) % 2).astype(float)
    else: f = cv2.resize(films[r.integers(len(films)), r.integers(3), r.integers(6)], (160, 100), interpolation=cv2.INTER_CUBIC); return cv2.GaussianBlur(f, (0, 0), r.uniform(2, 7))
    c2 = c1 + (c2 - c1) * r.uniform(.15, 1); z = z[..., None]; return np.clip(c1 * (1 - z) + c2 * z + r.normal(size=(100, 160, 1)) * r.uniform(0, 6), 0, 255).astype(np.uint8)
def printed(r, c, films, P):      # flat pictures as large as things, printed on the cloth, away from the things; -> how it looks, where they are
    c = c.copy(); at = []
    for _ in range(3):
        for _ in range(50):
            x, y = r.uniform(-.24, .24), r.uniform(-.17, .17)
            if min([np.hypot(x - q[0], y - q[1]) for q in [*P[:, :2], *at]]) > .085: break
        else: continue
        q = cv2.resize(films[r.integers(len(films)), r.integers(3), r.integers(5)], (int(r.integers(8, 11)),) * 2, interpolation=cv2.INTER_AREA); h = len(q); u, v = (x + .56) / 1.12 * 160, (.34 - y) / .68 * 100; m = cv2.getRotationMatrix2D((h / 2 - .5, h / 2 - .5), r.uniform(0, 360), 1); m[:, 2] += [u - h / 2 + .5, v - h / 2 + .5]; k = cv2.warpAffine(np.ones((h, h), np.float32), m, (160, 100), flags=cv2.INTER_NEAREST); w = cv2.warpAffine(q, m, (160, 100), flags=cv2.INTER_NEAREST); c = np.where(k[..., None] > 0, w, c).astype(np.uint8); at.append((x, y))
    return c, np.array(at + [(np.nan, np.nan)] * (3 - len(at)))
def tables(a, films, n, kind=None, bare=False, flat=0.):
    P = a.places(n); X = np.zeros((n, A.H, A.W, 3), np.uint8); B = np.zeros_like(X) if bare else None; a.flat = np.full((n, 3, 2), np.nan)
    for i in range(n):
        c = cloth(a.r, films, kind)
        if a.r.random() < flat: c, a.flat[i] = printed(a.r, c, films, P[i])
        a.lay(c); f, t = a.r.integers(len(films)), a.r.integers(5); f = [f] * 3 if a.r.random() < .5 else a.r.integers(len(films), size=3); X[i] = a.picture(P[i], [films[f[j], j, t] for j in range(3)])
        if bare: B[i] = a.picture(np.full((3, 3), np.nan))
    return P, X, B
def peaks(m, k=3, near=28.):      # map n x h x w -> the k highest places, no two nearer than a thing is wide
    n, h, w = m.shape; m = F.interpolate(m[:, None], (A.H // 4, A.W // 4), mode='bilinear', align_corners=False)[:, 0].clone(); y, x = torch.meshgrid(torch.arange(A.H // 4) * 4 + 1.5, torch.arange(A.W // 4) * 4 + 1.5, indexing='ij'); m[:, (y < TOP) | (y > BOT) | (x < LEFT) | (x > RIGHT)] = -1e9; out, val = [], []
    for _ in range(k): v, i = m.flatten(1).max(1); px, py = x.flatten()[i], y.flatten()[i]; out.append(torch.stack([px, py], 1)); val.append(v); m[(x[None] - px[:, None, None]) ** 2 + (y[None] - py[:, None, None]) ** 2 < near ** 2] = -1e9
    return torch.stack(out, 1), torch.stack(val, 1)
def centred(m, near=28., reach=22.):      # each of the highest places moved to the middle of what is likely around it (the hand is wide: it meets a thing from beside it too)
    pk, v = peaks(m, near=near); q = F.interpolate(m[:, None], (A.H // 4, A.W // 4), mode='bilinear', align_corners=False)[:, 0].sigmoid(); y, x = torch.meshgrid(torch.arange(A.H // 4) * 4 + 1.5, torch.arange(A.W // 4) * 4 + 1.5, indexing='ij'); g = torch.stack([x, y], 2).view(-1, 2)
    d = (g[None, None] - pk[:, :, None]).norm(dim=3); own = d.argmin(1, keepdim=True) == torch.arange(pk.shape[1])[None, :, None]; w = q.flatten(1)[:, None] * (d < reach) * own; return (w[..., None] * g).sum(2) / w.sum(2, keepdim=True).clamp(min=1e-6), v
def score(P, pk, far=15.):      # share of the things that one of the places falls on
    S = torch.from_numpy(Hd.spot(P)).float(); return float(((S[:, :, None] - pk[:, None]).norm(dim=3).amin(2) < far).float().mean())
def on_flat(fl, pk, far=15.):      # share of its three places that fall on a flat picture
    S = torch.from_numpy(Hd.spot(np.concatenate([np.nan_to_num(fl, nan=9.), np.zeros((*fl.shape[:2], 1))], 2))).float(); return float(((S[:, :, None] - pk[:, None]).norm(dim=3).amin(1) < far).float().mean())
def contrast(X): x = cv2.GaussianBlur; out = [np.abs(cv2.blur(v.astype(np.float32), (25, 25)) - cv2.blur(v.astype(np.float32), (61, 61))).sum(2) + cv2.blur(np.abs(v.astype(np.float32) - cv2.blur(v.astype(np.float32), (9, 9))).sum(2), (25, 25)) for v in X]; return torch.from_numpy(np.stack(out))
def differ(X, B): return torch.from_numpy(np.stack([cv2.blur(np.abs(v.astype(np.float32) - b.astype(np.float32)).max(2), (25, 25)) for v, b in zip(X, B)]))
def box(xy): h = 24 + (xy[..., 1] - TOP) / (BOT - TOP) * 10; return np.stack([xy[..., 0] - h * .43, xy[..., 1] - h / 2, xy[..., 0] + h * .43, xy[..., 1] + h / 2], -1)      # a patch about as large as things look there
if __name__ == '__main__':
    DICE, ROUNDS, TRIES = (int(x) for x in sys.argv[2:5]); torch.manual_seed(DICE); torch.set_num_threads(6); a = A.Arms(TRIES, DICE + 50, cloth=True); L = np.load(Hd.EYE + 'l2_pic.npy', mmap_mode='r'); T = np.load(Hd.EYE + 'e2_pic.npy', mmap_mode='r')[:len(np.load(Hd.EYE + 'e2_len.npy'))]; t = A.Arms(1, 4242, cloth=True); wood = A.Arms(1, 1).bare.astype(np.uint8); EX = {k: tables(t, T, 128, k, True) for k in ('plain', 'film', 'checks')}; EX.update({k + '+flat': tables(t, T, 128, k, True, 1.) + (t.flat.copy(),) for k in ('plain', 'film', 'checks')}); hand = Hd.Hand(); hand.load_state_dict(torch.load(HERE + 'hand_1.pt', weights_only=True)); net = Find(); calm = copy.deepcopy(net).requires_grad_(False); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); t0 = time.time()
    def show(name, how, read=peaks): print(f'{name:44s} | ' + ' '.join(f'{k} {score(q[0], (pk := read(how(q[1], q[2]))[0])):.3f}' + (f' (on flat ones {on_flat(q[3], pk):.3f})' if len(q) > 3 else '') for k, q in EX.items()), flush=True)
    print(time.strftime('%F %T'), 'of three things, how many do its three highest places fall on (checks: a cloth of a kind never met)', flush=True); show('old rule, told the bare cloth (ceiling)', differ); show('old rule, the wood table in mind', lambda X, B: differ(X, [wood] * len(X))); show('contrast, nothing learnt', lambda X, B: contrast(X))
    with torch.no_grad(): show('unlearnt net', lambda X, B: net(torch.from_numpy(X)))
    XS, AT, Y = [], [], []
    for u in range(ROUNDS):
        P, X, _ = tables(a, L, TRIES, flat=.6); r = a.r; xy = np.stack([r.uniform(LEFT, RIGHT, TRIES), r.uniform(TOP, BOT, TRIES)], 1).astype(np.float32)
        with torch.no_grad(): pk, _ = centred(calm(torch.from_numpy(X)))
        own = (r.random(TRIES) < .5) & (u > 1); xy[own] = pk.numpy()[own, r.integers(0, 3, own.sum())] + r.normal(size=(own.sum(), 2)) * 4; g, s = hand.reach(box(xy))[:2]; arm = s.argmax(1); hit, _ = a.stretch(P, arm, np.clip(g[np.arange(TRIES), arm], A.LO - .5, A.HI + .5)); XS.append(torch.from_numpy(X)); AT.append(torch.from_numpy(xy).float()); Y.append(torch.from_numpy(hit >= 0).float()); x, q, y = torch.cat(XS), torch.cat(AT), torch.cat(Y); net.train()
        for _ in range(80):
            k = torch.randint(0, len(x), (64,)); v = x[k].float(); z = q[k].clone(); m = torch.rand(64) < .5; v[m] = v[m].flip(2); z[m, 0] = A.W - 1 - z[m, 0]; v = (v * (.75 + .5 * torch.rand(64, 1, 1, 3))).clamp(0, 255); loss = F.binary_cross_entropy_with_logits(at(net(v), z), y[k]); opt.zero_grad(); loss.backward(); opt.step(); [c.lerp_(w.data, .01) for c, w in zip(calm.parameters(), net.parameters())] if len(y) > 600 else calm.load_state_dict(net.state_dict())
        net.eval(); torch.save(calm.state_dict(), HERE + f'find_{DICE}.pt')
        if (u + 1) % 2 == 0 or u == ROUNDS - 1:
            with torch.no_grad(): show(f'{time.strftime("%T")} reaches {(u + 1) * TRIES:5d} (met something {float(y.mean()):.2f})', lambda X, B: calm(torch.from_numpy(X)), centred)
