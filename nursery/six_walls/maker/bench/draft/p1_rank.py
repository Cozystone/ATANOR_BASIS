# The things the eye does not find: does the finder half see them (they would be its fourth, fifth place) or not at all?  Price of letting her choose where to look.  Twelve grown lives, places kept, both laws, two tables, the hand by lot, dice 73.
import sys, gc, time, importlib.util, numpy as np, torch, infant2 as I; torch.set_num_threads(3); HD = 'WORK/maker/hand/'; N = 12
sys.modules.pop('body', None); sp = importlib.util.spec_from_file_location('body', HD + 'body.py'); body = importlib.util.module_from_spec(sp); sp.loader.exec_module(body); t0 = time.time(); m = torch.load(HD + 'body_g5.pt', map_location='cpu', weights_only=False)['n']; B = body.Body(N, 73, grown='body_g5.pt', who=[i % m for i in range(N)], cap=1, pairs=1); B.frozen = True; B.mend = B.wear = True; B.seats = True
MAP = {}; old = B.look; F = torch.nn.functional; A = body.A
def look(X, me=None, by=None):
    with torch.no_grad(): m_ = B.cf(B.half(B.full(X, me)).div(255).sub(.45).mul(3).reshape(1, B.n * 3, 100, 160))[0]; q = F.interpolate(m_[:, None], (A.H // 4, A.W // 4), mode='bilinear', align_corners=False).flatten(1); b = None if by is None else torch.from_numpy(B.full(by, me)).to(B.dev).flatten(1).float(); raw = q.clone(); q = ((q if b is None else torch.where(b.isnan(), q, b)) - torch.from_numpy(B.worn[:, ::2, ::2].copy()).to(B.dev).flatten(1)).masked_fill(B.out, -1e9)
    MAP.update(q=q.cpu().numpy(), raw=raw.cpu().numpy(), known=np.zeros(q.shape, bool) if b is None else ~b.isnan().cpu().numpy()); return old(X, me, by)
B.look = look; T = B.room('9'); g = torch.Generator().manual_seed(73); store = torch.full((N,), .5); G = B.grid.cpu().numpy(); rows = []
for v in range(2):
    w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', N, store.clone()
    for t in range(64):
        w.sense(); q, raw, kn = MAP['q'], MAP['raw'], MAP['known']; S = body.Hd.spot(np.stack([w.z[:, 1 + a:3 + a] for a in B.arms.q], 1)); there = w.know.cpu().numpy() > 0
        for i in range(N):
            left, pk = q[i].copy(), []
            for _ in range(8): h = left.argmax(); pk.append((G[h], left[h])); left[np.linalg.norm(G - G[h], axis=1) < 28] = -1e9
            for k in range(3):
                if not there[i, k]: continue
                d = np.linalg.norm(G - S[i, k], axis=1); c = d < 12; found = bool((w.near[i] == k).any() and w.sees[i][(w.near[i] == k).argmax()]); rk = next((j for j, (p, _) in enumerate(pk) if np.linalg.norm(p - S[i, k]) < 15), 9); hid = min([np.linalg.norm(p - S[i, k]) for p, _ in pk[:3]] + [99.]); rows.append((found, rk, q[i][c].max(), raw[i][c].max(), kn[i][c].mean(), hid, pk[2][1], v, t, min([np.linalg.norm(S[i, u] - S[i, k]) for u in range(3) if u != k and there[i, u]] + [999.]), B.worn[i, ::2, ::2].ravel()[c].max()))
        a = torch.randint(0, 3, (N,), generator=g); w.step(a)
    store = w.store.float()
R = np.array(rows, float); f = R[:, 0] > 0; L = R[~f]; pr = lambda x: ' '.join(f'{y:.2f}' for y in x); print(f'{len(R)} looks at a thing, found {f.mean():.3f}, lost {len(L)}   {time.time() - t0:.0f} s')
print('rank among the places it would take (1 2 3 | 4 5 6 7 8 | none), found:', pr([(R[f, 1] == j).mean() for j in range(8)] + [(R[f, 1] == 9).mean()]), '| lost:', pr([(L[:, 1] == j).mean() for j in range(8)] + [(L[:, 1] == 9).mean()]))
print('what the finder says there (above nought: something): found, quarters', pr(np.quantile(R[f, 2], [.05, .25, .5, .75])), '| lost', pr(np.quantile(L[:, 2], [.05, .25, .5, .75])), '| lost, before looking back is held off', pr(np.quantile(L[:, 3], [.05, .25, .5, .75])), f'| lost and above nought {(L[:, 2] > 0).mean():.2f}; the third place it took stood at {pr(np.quantile(L[:, 6], [.25, .5, .75]))}')
print(f'lost: held off by the law of looking back (worn > 1) {(L[:, 10] > 1).mean():.2f} ; the cloth there is known and says nothing stands there {((L[:, 4] > .5) & (L[:, 2] < 0)).mean():.2f} ; another thing within 28 dots {(L[:, 9] < 28).mean():.2f}, 28 to 45 {((L[:, 9] >= 28) & (L[:, 9] < 45)).mean():.2f} ; one of its three places is 15 to 28 dots off {((L[:, 5] >= 15) & (L[:, 5] < 28)).mean():.2f}', flush=True)
if __import__('os').environ.get('LAST') != '0': open('WORK/maker/bench/two_in/stop', 'w').write('x')
sys.modules.pop('body', None)
