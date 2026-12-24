"""What holds the gain of coming back below .03: is it not kept, or not used? (a ruler, nothing is reared)
gap 0: the same room again at once, as it stood at the first door: nothing has had time to fade, so its gain is the most this infant can make of its own memory.
Then after 1 and 4 other rooms: whole, without the second sheet, with the second sheet alone, with nothing. Right acts in the first 12 beats less the same in a room never seen, same memory treatment.      CELLS=256 python homewall.py BRAIN..."""
import sys, torch, onspan as O; F, I, H = O.F, O.I, O.H; DEV = F.DEV; S2 = F.ROWS * F.CELLS
names = sys.argv[1:]; sd = [torch.load(f'out/{t}.pt', weights_only=True, map_location=DEV) for t in names]; p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if k != 'eye'}; M, n = len(sd), 2048; I.Base.floor = .2
keep = {'whole': (1, 1), 'no second': (1, 0), 'second alone': (0, 1), 'nothing': (0, 0)}
def cut(h, w): a, b = keep[w]; h = h.clone(); h[..., :H - S2] *= a; h[..., H - S2:] *= b; return h
def go(h, felt, seed, again=None): Z, *_, kind = O.stretch(p, h, felt, torch.Generator(device=DEV).manual_seed(seed), True, False, False, again=again); return Z[9][:, :12].float().mean(1), Z, kind.view(M, n)
with torch.no_grad():
    for gap in [int(x) for x in F.os.environ.get('GAPS', '0,1,4').split(',')]:
        out = {w: [] for w in keep}; kinds = []; first = []
        for rep in range(3):
            g = torch.Generator(device=DEV).manual_seed(500 + 10 * gap + rep); h = torch.zeros(M, n, H, device=DEV); felt = torch.zeros(M * n, F.D + 2 * F.A + 1, device=DEV)
            for _ in range(2): _, h, felt, _, _ = O.stretch(p, h, felt, g, True, False, False)
            Z, h, felt, _, kd = O.stretch(p, h, felt, g, True, False, False); R = O.stretch.room; kinds.append(kd.view(M, n)); first.append(torch.stack([Z[9][:, :12].float().mean((1, 2)), Z[9][:, -24:].float().mean((1, 2))]))
            for _ in range(gap): _, h, felt, _, _ = O.stretch(p, h, felt, g, True, False, False)
            for w in keep:
                x = cut(h, w); fe = felt * 0 if w == 'nothing' else felt; b, _, _ = go(x, fe, 900 + rep, R); c, _, k2 = go(x, fe, 900 + rep); out[w].append((b, c, k2))
        e = torch.stack(first).mean(0); print(f'gap {gap} | in the first stay: first 12 beats {[round(v, 3) for v in e[0].tolist()]} last 24 beats {[round(v, 3) for v in e[1].tolist()]}')
        for w in keep:
            b = torch.cat([x[0] for x in out[w]], 1); c = torch.cat([x[1] for x in out[w]], 1); k1 = torch.cat(kinds, 1); k2 = torch.cat([x[2] for x in out[w]], 1); gain = (b.mean(1) - c.mean(1)).tolist()
            per = [' '.join(f'{O.KS[j]} {(b[m][k1[m] == j].mean() - c[m][k2[m] == j].mean()).item():+.3f}' for j in range(8)) for m in range(M)] if w == 'whole' else [''] * M
            print(f'   {w:12s} gain ' + ' | '.join(f'{names[m][-3:]} {gain[m]:+.3f} (new {c[m].mean():.3f}) {per[m]}' for m in range(M)), flush=True)
