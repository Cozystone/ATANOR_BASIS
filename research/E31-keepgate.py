"""Why does a left room fade? Per brain: the keep gate (how much of the sheet stays each beat), what is left of it after one room, how strongly it writes, and how alike the writing patterns (pre) of two rooms are. Then: swap only the sheet's keep for 1 (never fades by itself) and see what coming back is worth."""
import sys, torch, onhome as O, flock as F, infant2 as I
DEV = F.DEV; I.Base.floor = .2; n = 1024; H, Q, P = 176, 24, 12; old = F.lin; G, X = [], []
def lin(p, k, x):
    r = old(p, k, x)
    if k == 'gate': r = r.clone(); r[..., 1] += FREE; G.append(r.sigmoid().float().flatten(0, 2))
    if k == 'pre': X.append(torch.tanh(r).float().flatten(0, 1))
    return r
F.lin = lin; first = lambda Z: float(Z[9][:, :12].mean())
for f in sys.argv[1:]:
    p = {k: v.to(DEV).float()[None] for k, v in torch.load(f, weights_only=True, map_location='cpu').items() if k != 'eye'}
    for FREE in (0., 20.):
        G.clear(); X.clear(); g = torch.Generator(device=DEV).manual_seed(5); h = torch.zeros(1, n, O.H, device=DEV); felt = torch.zeros(n, O.D + 2 * O.A + 1, device=DEV)
        _, h, felt, _, _ = O.stretch(p, h, felt, g, True, False, False); room = None; Z, h, felt, _, _ = O.stretch(p, h, felt, g, True, False, False); room = O.stretch.room; h0, f0 = h.clone(), felt.clone(); s0 = h[0, :, H:].view(n, Q, P).clone(); live = float(Z[9][:, 32:].mean())
        _, h, felt, _, _ = O.stretch(p, h, felt, g, True, False, False); s1 = h[0, :, H:].view(n, Q, P); alike = float(torch.nn.functional.cosine_similarity(s0.flatten(1), s1.flatten(1)).mean()); k = torch.stack(G[-64:]); w = k[..., 0].mean(); keep = k[..., 1]
        b1 = first(O.stretch(p, h, felt, g, True, False, False, again=room)[0]); nw = first(O.stretch(p, h, felt, g, True, False, False)[0]); b0 = first(O.stretch(p, h0, f0, g, True, False, False, again=room)[0])
        print(f"{f[-18:]:18s} {'as it is' if not FREE else 'keep held at 1'} | keeps a beat {float(keep.mean()):.3f}, left after a room {float(keep.log().sum(0).exp().mean()):.3f} | writes {float(w):.2f} | sheet before and after one room alike {alike:.2f}, size {float(s0.norm(dim=(1, 2)).mean()):.1f} {float(s1.norm(dim=(1, 2)).mean()):.1f} | first beats: new {nw:.3f} back after one {b1:.3f} back at once {b0:.3f} | late in a room {live:.3f}", flush=True)
