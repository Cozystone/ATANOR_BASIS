"""Is it the memory or the lack of trying? One long life; the being's hand is led by
  greedy  its own best guess          roam   chance (touches everything alike), while we ask at every beat what its best guess would have been
  bold    its own best guess + how little it has written where this key points (read from the same sheet: it writes a constant beside every lesson)
python organ4.py N ON ETA 'MIX' HAND BEATS"""
import os, sys, torch
N_, ON, ETA_, MIX_, WAY, BEATS = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]); os.environ['MIX'] = MIX_; os.environ['GPU'] = '1'; sys.argv = sys.argv[:1]
import organ2 as O, laws as Lw, infant2 as I
from organ2 import *
MARK = [16, 32, 64, 128, 256, 512, 1024, 2048]; n = int(os.environ.get('N', 256)); BOLD = float(os.environ.get('BOLD', 1.)); FADE = float(os.environ.get('FADE', 0.))
@torch.no_grad()
def climb(f, seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); key = Key(f'rand:{N_}:{ON}', n); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = torch.zeros(n, 2, N_, device=DEV); ok = []
    for t in range(BEATS):
        w.sense(); k = key(w.look, w.lamp, w.store, w.sound); q = torch.einsum('njc,nbc->njb', k, S); v = F.pad(q[..., 0], (0, 1), value=-.1); best = (torch.einsum('nae,ne->na', T, v) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(best) == w.best)
        if WAY == 'greedy': a = best
        elif WAY == 'roam': a = torch.randint(0, A, (n,), generator=g, device=DEV)
        else: b = v + F.pad(BOLD * (1 - q[..., 1]).clamp(min=0), (0, 1)); a = (torch.einsum('nae,ne->na', T, b) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1)
        r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n, device=DEV)], 1); x = k[i, j]; S = S * (1 - FADE) + ((e < K)[:, None] * ETA_ * (y - q[i, j]))[:, :, None] * x[:, None]
    ok = torch.stack(ok).float().mean(1); return [ok[m // 2:m].mean().item() for m in MARK if m <= BEATS]
rooms = {g: {k: f for k, f in d.items() if f['turn'] == 0 and 'clock' not in k and 'after' not in k} for g, d in Lw.GROUPS.items()}; out = []
for g_, d in rooms.items():
    c = [climb(f) for f in d.values()]; out.append([sum(x[j] for x in c) / len(c) for j in range(len(c[0]))])
print(f'{N_}:{ON} eta {ETA_} mix {MIX_} {WAY:6s} | beats ' + '/'.join(str(m) for m in MARK if m <= BEATS) + ' | ' + ' | '.join(f'{g_} ' + ' '.join(f'{x:.2f}' for x in o) for g_, o in zip(rooms, out)), flush=True)
