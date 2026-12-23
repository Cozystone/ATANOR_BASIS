"""How much of the rooms' things does the founder's own two-path eye (atanor_os/emerge/eye_gpu.py RetinaGPU: fovea 16 dots, four rings, strong colours) carry? A throwaway reader is taught only to price it.   python canoneye.py whole|centre|three|both STEPS (first priced on one minute of CPU with unequal steps, 23:35; now the same steps for all)"""
import sys, time, torch; sys.path.insert(0, 'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/emerge')
from eye_gpu import RetinaGPU; from picture import draw
how, N = sys.argv[1], int(sys.argv[2]); dev = 'cuda';  torch.set_num_threads(2); torch.manual_seed(1); F, nn = torch.nn.functional, torch.nn; B, k = 256, 4; Hh, Ww = 20 * k, 60 * k; T = nn.Tanh
conv = lambda c, a, b: nn.Sequential(nn.Conv2d(c, 16, 5, 2, 2), T(), nn.Conv2d(16, 24, 3, 2, 1), T(), nn.Flatten(), nn.LazyLinear(b))
places = {'centre': [.5], 'three': [1 / 6, .5, 5 / 6], 'both': [1 / 6, .5, 5 / 6], 'whole': []}[how]; fov = conv(27, 0, 96).to(dev); mag = conv(3, 0, 96).to(dev) if how in ('both', 'whole') else None; out = nn.Sequential(T(), nn.Linear(96 * (len(places) + (mag is not None)), 24)).to(dev)
def see(L):
    I = draw(L, k=k); rgb = I.permute(0, 2, 3, 1) * 255; z = []
    for x in places:
        e = RetinaGPU(len(L), Hh, Ww, device=dev); e.cx[:] = x; z.append(fov(e.look(rgb) - .5))
    if mag is not None: z.append(mag(F.interpolate(I, (48, 80), mode='area') - .5))
    return out(torch.cat(z, 1)).view(-1, 3, 8)
new = lambda n: F.normalize(torch.randn(n, 3, 8, device=dev), dim=-1)
with torch.no_grad(): see(new(2))
P = [p for m in (fov if places else None, mag, out) if m is not None for p in m.parameters()]; o = torch.optim.Adam(P, 2e-3); t = time.time(); n = 0
while n < N: L = new(B); e = ((see(L) - L) ** 2).mean(); o.zero_grad(); e.backward(); o.step(); n += 1
with torch.no_grad(): L = new(1500); z = see(L)
print(how, round(time.time() - t), 's', 'weights', sum(p.numel() for p in P), 'steps', n, '| each measure', [round(1 - float(((z - L) ** 2)[..., j].mean() / L[..., j].var()), 2) for j in range(8)], '| each place', [round(1 - float(((z - L) ** 2)[:, j].mean() / L[:, j].var()), 2) for j in range(3)], flush=True)
