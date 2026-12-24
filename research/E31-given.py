"""A ruler infant, never a candidate: the arm's world with sight handed over whole (what stands left, middle, right, exactly). Same brain, same pushes, same hunger, same way of learning; no eye. If it cannot learn to feed itself, the wall is in the hand and the memory, not in the eye.
python given.py TAG UPDATES SEED..   env as armed.py (FROM too)"""
import os, sys, time, json, torch, numpy as np, flock as N
LEARN = N.learn      # the way of learning without an eye
import armed as R
from armed import DEV, D, L, K, F, World, WORTH, MOVE, P5, ONE
N.fwd = R.fwd; T_ = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
HAND = int(os.environ.get('HAND', 0))      # HAND=1 (12-24 07:50): what stands around is told from the hand's own place: what is at the hand, what is next on its one side, what is next on its other (nothing there: empty). Living brains have such nerves for the space around the hand
BLINK = [float(x) for x in os.environ.get('BLINK', '').split(',') if x]      # one a birth: how often a thing is seen at all in one beat, and then only as well as the infants' own glances tell it (colour .90, size .86, shape .43 of the spread; measured 12-24 05:55). 1 = always and exactly
HOLD = int(os.environ.get('HOLD', 0))      # HOLD=1 (12-24 10:35, a ruler): what was last seen at each place on the table stays there until something else is seen there (it goes stale when things change places); read from the hand's own place as in HAND
BLUR = [float(x) for x in os.environ.get('BLUR', '').split(',') if x] or [float(q < 1) for q in BLINK]      # one a birth, 1 = as blurred as its own glances, 0 = exact. Left out: blurred whenever it blinks, as in the first reading
WHOLE = int(os.environ.get('WHOLE', 0))      # WHOLE=1: a brain that already lived with this arm goes on with its hand's last layer too
TELL = torch.tensor([.9] * 3 + [.86] + [.43] * 4, device=DEV)
def dimmed(look, M, g):
    if not BLINK: return look
    q = torch.tensor(BLINK, device=DEV).repeat_interleave(len(look) // M)[:, None, None]; blur = torch.tensor(BLUR, device=DEV).repeat_interleave(len(look) // M)[:, None, None]; n = look + blur * torch.randn(look.shape, generator=g, device=DEV) * (.125 * (1 / TELL - 1)).sqrt(); see = torch.rand(look.shape[:2], generator=g, device=DEV)[..., None] < q; return torch.where((q >= 1) & (blur == 0), look, n * see * (look.abs().sum(2, keepdim=True) > 0))
def by_hand(look, at, yaw):
    j = np.abs(at - yaw[:, None]).argmin(1); i = np.arange(len(at)); pad = torch.cat([look * 0, look, look * 0], 1); J = torch.tensor(np.stack([j, j - 1, j + 1], 1) + 3, device=DEV).long(); return pad[torch.tensor(i, device=DEV)[:, None], J]
@torch.no_grad()
def live(p, n, g, seed, care=1., act=False, reset=False, shut=False, others=False):
    M = len(next(iter(p.values()))); Q = M * n; w = World(Q, seed, (.8, 1.2), False, threads=min(8, Q), drain=WORTH[0] * care, gain=WORTH[1], hurt=WORTH[2] * care, move=MOVE); i = torch.arange(Q, device=DEV); h = torch.zeros(M, n, N.HID['corr'], device=DEV); felt = torch.zeros(Q, 17, device=DEV); Z = [[] for _ in range(11)]
    true = F.normalize(torch.randn(Q, 3, D, generator=torch.Generator(device=DEV).manual_seed(seed + 1), device=DEV), dim=2); V = lambda x: x.view(M, 1, n, *x.shape[1:]); count = torch.zeros(Q, 2, device=DEV); sound = torch.zeros(Q, 8, device=DEV)
    kept = true * 0; eg = torch.Generator(device=DEV).manual_seed(seed + 2)
    for beat in range(L):
        ang = T_(w.arm()); al = T_(w.alive); rest = torch.stack([T_(w.store), torch.zeros(Q, device=DEV)], 1); o = np.argsort(w.at, 1); look = true[i[:, None], torch.tensor(o, device=DEV).long()]; at_ = np.take_along_axis(w.at, o, 1)
        if HOLD: seen = dimmed(look, M, eg); here = seen.abs().sum(2, keepdim=True) > 0; kept = torch.where(here, seen, kept); look = by_hand(kept, at_, w.arm()[:, 0]) if HAND else kept
        else: look = by_hand(look, at_, w.arm()[:, 0]) if HAND else look; look = dimmed(look, M, eg)
        look = look * 0 if shut else look.roll(1, 0) if others else look
        felt[:, :5] = torch.cat([ang.sin(), ang.cos(), T_(w.on >= 0)[:, None]], 1); felt = felt * al[:, None]; ob = (look, rest, felt, sound)
        h, lg, v, _ = R.fwd('corr', p, *map(V, ob), h * 0 if reset else h); lp = lg.reshape(Q, P5).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        rw, hit = w.step(a.cpu().numpy()); rw, hit = T_(rw), torch.tensor(hit, device=DEV); ok = hit == torch.tensor(w.food, device=DEV); count[:, 0] += ok; count[:, 1] += (hit >= 0) & ~ok
        for z, x in zip(Z, (look, rest, felt, sound, a, lp[i, a], v.reshape(Q), rw, al, ok.float(), (hit >= 0).float())): z.append(x)
        felt = torch.zeros(Q, 17, device=DEV); felt[:, 5:10] = ONE[a]; felt[:, 16] = rw * 10
    live.count, live.alive = count.view(M, n, 2), T_(w.alive).view(M, n); return [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z]
if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(.2); tag, ups, seeds = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]]; every, care0, n = int(os.environ.get('EVERY', 30)), float(os.environ.get('CARE', .3)), N.B
    sd = [{k: v for k, v in R.born('corr', q).state_dict().items() if not k.startswith('eye')} for q in seeds]
    for q, f in zip(sd, R.FROM):
        if f != '-': old = torch.load(f'out/keep/{f}.pt', weights_only=True, map_location='cpu'); q.update({k: old[k].to(v) for k, v in q.items() if k in old and (WHOLE or not k.startswith('act.2'))})
    p = {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0]}; opt = N.Adam(p); g = torch.Generator(device=DEV).manual_seed(int(time.time())); print('weights', sum(v[0].numel() for v in p.values()), flush=True)
    for u in range(1, ups + 1):
        care = min(1., care0 + (1 - care0) * u / 120); t = time.time(); Z = live(p, n, g, int(torch.randint(1 << 30, (1,), generator=g, device=DEV)), care, True); b = time.time(); c = live.count.mean(1); LEARN("corr", p, opt, Z, g); del Z
        if u % 10 == 0 or u < 3: print(time.strftime('%H:%M'), tag, 'u', u, 'food, other', [[round(float(x), 1) for x in y] for y in c], 'alive', [round(float(x), 2) for x in live.alive.mean(1)], f'live {b - t:.0f} s learn {time.time() - b:.0f} s peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
        if u % every == 0 or u == ups:
            E = {}
            for nm, kw in dict(sees={}, shut=dict(shut=True), others=dict(others=True), forgets=dict(reset=True)).items(): live(p, 512, None, 880000, **kw); E[nm] = (live.count.sum(1), live.alive.mean(1))
            for m, s in enumerate(seeds): print(time.strftime('%H:%M'), 'EXAM', tag, s, u, f'{u * n / 1e6:.2f}M', *(f'| {k} food {float(c[m, 0]) / 512:.1f} right {float(c[m, 0] / c[m].sum().clamp(min=1)):.2f} alive {float(al[m]):.2f}' for k, (c, al) in E.items()), flush=True); torch.save({k: v[m].clone().cpu() for k, v in p.items()}, f'out/given{tag}_{s}.pt')
