"""With a brain that never lived with it: what does a spread of fading speeds do at once? first beats back after one / four rooms against new, late in a room, walking on."""
import os, sys, torch, onhome as O, flock as F, infant2 as I
DEV = F.DEV; n = 2048; ps = [torch.load(f'out/keep/onhome_{s}.pt', weights_only=True, map_location=DEV) for s in (101, 102)]; p = {k: torch.stack([q[k] for q in ps]).float() for k in ps[0] if k != 'eye'}; I.Base.floor = .2; first = lambda Z: Z[9][:, :12].mean((1, 2))
for b in map(float, sys.argv[1:]):
    F.SPREAD = b; g = torch.Generator(device=DEV).manual_seed(5); h = torch.zeros(2, n, O.H, device=DEV); felt = torch.zeros(2 * n, O.D + 2 * O.A + 1, device=DEV); R = []
    for _ in range(6): Z, h, felt, _, _ = O.stretch(p, h, felt, g, True, False, False); R.append(O.stretch.room)
    nw = first(O.stretch(p, h, felt, g, True, False, False)[0]); f = lambda x: ' '.join(f'{float(v):+.3f}' for v in x); print(f'spread {b}: new {f(nw)} | back at once {f(first(O.stretch(p, h, felt, g, True, False, False, again=R[5])[0]) - nw)} | after one {f(first(O.stretch(p, h, felt, g, True, False, False, again=R[4])[0]) - nw)} | after four {f(first(O.stretch(p, h, felt, g, True, False, False, again=R[1])[0]) - nw)} | late {f(Z[9][:, 32:].mean((1, 2)))}', flush=True)
