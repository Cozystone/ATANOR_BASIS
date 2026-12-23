"""Where along the way is the seen thing lost? The true eight measures of the three things read from (1) all glances, (2) the eye's own memory after the last glance, (3) the look handed to the brain. Straight line and a small net, unseen lives.   python eyestage.py KIND TAG|newborn SEED"""
import sys, torch, eyed as E, flock as N; from torch.nn import functional as F; from flock import DEV
torch.cuda.set_per_process_memory_fraction(.14); k, tag, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); T, Z, S = [], [], []; od, os_, ot = E.draw, E.seen, E.tick
def draw(t, *a, **b): T.append(t.clone()); return od(t, *a, **b)
def seen(p, r, xy): z = os_(p, r, xy); Z.append(torch.cat([z, xy], -1)[0]); return z
def tick(p, x, h): s = ot(p, x, h); S.append(s[0]); return s
E.draw, E.seen, E.tick = draw, seen, tick
sd = E.born('corr', seed).state_dict() if tag == 'newborn' else torch.load(f'out/inf{tag}_{seed}.pt', weights_only=True); p = {q: v[None].float().to(DEV) for q, v in sd.items() if q != 'eye'}; n, G = 256, E.GL
L = E.live('corr', p, [{k: n}], torch.Generator(device=DEV).manual_seed(5), hid=True, act=False)[0][0].flatten(2).transpose(0, 1) if False else E.live('corr', p, [{k: n}], torch.Generator(device=DEV).manual_seed(5), hid=True, act=False)[0][0].flatten(2)
B = len(T); y = torch.stack(T).view(B, n, 24); st = dict(glances=torch.stack(Z).view(B, G, n, -1).transpose(1, 2).flatten(2), memory=torch.stack(S).view(B, G, n, -1)[:, -1], look=L); h = n // 2
for nm, x in st.items():
    a, b = x[:, :h].flatten(0, 1), x[:, h:].flatten(0, 1); ya, yb = y[:, :h].flatten(0, 1), y[:, h:].flatten(0, 1); mu, sg = a.mean(0), a.std(0) + 1e-6; size = float(x.std((0, 1)).mean()); a, b = (a - mu) / sg, (b - mu) / sg; r2 = lambda q: round(float((1 - ((q - yb) ** 2).mean(0) / yb.var(0)).mean()), 2)
    X, Xb = (torch.cat([q, torch.ones_like(q[:, :1])], 1).double() for q in (a, b)); w = torch.linalg.solve(X.T @ X + 10 * torch.eye(X.shape[1], device=DEV), X.T @ ya.double()); torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 24)).to(DEV); o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); best = -9
    for i in range(1200):
        q = torch.randint(len(a), (1024,), device=DEV); l = F.mse_loss(net(a[q]), ya[q]); o.zero_grad(); l.backward(); o.step()
        if i % 200 == 199: best = max(best, r2(net(b).detach()))
    print(tag, seed, nm, 'line', r2((Xb @ w).float()), 'small net', best, 'spread', round(size, 3), flush=True)
