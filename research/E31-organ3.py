"""The same untrained memory in one life that is not cut at 64 beats: how does it climb?  python organ3.py SPEC ... (env BEATS, ETA)   doubt: SHUF=1 gives it the outcome of another life (nothing should be learnt)"""
import os, sys, torch
import organ2 as O, laws as Lw, infant2 as I
from organ2 import *
BEATS = int(os.environ.get('BEATS', 512)); SHUF = os.environ.get('SHUF') == '1'; n = int(os.environ.get('N', 256)); MARK = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
@torch.no_grad()
def climb(spec, f, seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); key = Key(spec, n); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = None; ok = []
    for t in range(BEATS):
        w.sense(); k = key(w.look, w.lamp, w.store, w.sound); S = torch.zeros(n, k.shape[2], device=DEV) if S is None else S; v = F.pad((k * S[:, None]).sum(2), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, v) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a)
        T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); y = torch.where(vv[i, j] > 0, 1., -.5); y = y.roll(1) if SHUF else y; x = k[i, j]; S = S + ((e < K) * ETA * (y - (x * S).sum(1)))[:, None] * x
    ok = torch.stack(ok).float().mean(1); return [ok[(m // 2 if m > 8 else 0):m].mean().item() for m in MARK if m <= BEATS]
if __name__ == '__main__':
    rooms = {k: f for d in Lw.GROUPS.values() for k, f in d.items() if f['turn'] == 0}
    for spec in sys.argv[1:]:
        print(f'{spec} eta {ETA}{" OUTCOMES OF ANOTHER LIFE" if SHUF else ""} | right acts in beats up to ' + ' '.join(str(m) for m in MARK if m <= BEATS)); tot = []
        for k, f in rooms.items(): c = climb(spec, f); tot.append(c); print(f'  {k:16s} ' + ' '.join(f'{x:.2f}' for x in c), flush=True)
        print('  MEAN             ' + ' '.join(f'{sum(c[j] for c in tot) / len(tot):.2f}' for j in range(len(tot[0]))), flush=True)
