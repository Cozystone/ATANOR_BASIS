"""Price, no infant: how many rooms can one memory sheet hold? Things have looks of 8 measures; a sheet learns 'this look -> good or bad' by the infants' own rule S <- keep S + g (post - S pre) pre. Key either straight from the look (at most 8 truly different directions) or spread wide and thin first (many fixed random cells, only the few strongest speak: as in the fly's mushroom body and the dentate gyrus).
Score: back in the first room, picks the good one of three at first sight (chance .33), after 0 / 1 / 4 other rooms."""
import torch; torch.manual_seed(0); n = 1500; F = torch.nn.functional
def key(kind, cells=0, on=0):
    if not cells: return lambda x: F.normalize(x, dim=-1), 8
    W = torch.randn(cells, 8)
    def k(x): z = x @ W.T; t = z.topk(on, -1).values[..., -1:]; return F.normalize(F.relu(z - t + 1e-3 * 0) + (z >= t) * .3, dim=-1)
    return k, cells
def run(k, P, m, keep, g, back):
    S = torch.zeros(n, P); looks = F.normalize(torch.randn(n, back + 1, m, 8), dim=-1); good = torch.rand(n, back + 1, m).argsort(2) < max(1, m // 3); val = good * 2. - 1; i = torch.arange(n)
    for r in range(back + 1):
        for t in range(64): j = torch.randint(0, m, (n,)); pre = k(looks[i, r, j]); S = keep * S + g * (val[i, r, j] - (S * pre).sum(1))[:, None] * pre
    G = (good[:, 0].float() + torch.rand(n, m) * .1).argmax(1); B = ((~good[:, 0]).float() + torch.rand(n, m) * .1).topk(2, 1).indices; c = torch.cat([G[:, None], B], 1); s = (k(looks[i[:, None], 0, c]) * S[:, None]).sum(2); return float((s.argmax(1) == 0).float().mean())
for m in (3, 6, 12):
    for name, (k, P) in {'as now (8 directions)': key(0), 'spread 64 cells, 6 speak': key(1, 64, 6), 'spread 256 cells, 8 speak': key(1, 256, 8), 'spread 1024 cells, 16 speak': key(1, 1024, 16)}.items():
        out = []
        for keep in (.95, .998): b = max(([run(k, P, m, keep, g, r) for r in (0, 1, 4)] for g in (.15, .4, .8)), key=lambda v: v[1] + v[2]); out.append(f'keep {keep}: ' + ' '.join(f'{x:.2f}' for x in b))
        print(f'{m:2d} things a room | {name:28s} | ' + ' | '.join(out), flush=True)
