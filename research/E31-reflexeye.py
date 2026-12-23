"""The founder's eye with its newborn part switched on, left to its own reflexes: in one beat it takes G glances at the still table. Are they spread well enough to see all three things? A throwaway reader (one small net shared by all glances, told where the eye was) prices it.   python reflexeye.py GLANCES STEPS"""
import sys, time, torch; sys.path.insert(0, 'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/emerge')
from eye_gpu import RetinaGPU; from picture import draw
G, N = int(sys.argv[1]), int(sys.argv[2]); dev = 'cuda'; torch.manual_seed(1); F, nn = torch.nn.functional, torch.nn; B, k = 256, 4; H, W = 20 * k, 60 * k; T = nn.Tanh
one = nn.Sequential(nn.Conv2d(27, 16, 5, 2, 2), T(), nn.Conv2d(16, 24, 3, 2, 1), T(), nn.Flatten(), nn.Linear(24 * 16, 96)).to(dev); at = nn.Linear(2, 96).to(dev); mix = nn.GRU(96, 96, batch_first=True).to(dev); out = nn.Linear(96, 24).to(dev); near = []
def see(L):
    rgb = draw(L, k=k).permute(0, 2, 3, 1) * 255; e = RetinaGPU(len(L), H, W, device=dev, newborn=True, fov_deg=(62., 22.)); z, X = [], []; every = torch.ones(len(L), dtype=torch.bool, device=dev)
    for j in range(G):
        if j: e.choose(None, rgb=rgb, t=j * .7, which=every)
        x = torch.stack([e.cx, e.cy], 1).clone(); z.append(torch.tanh(one(e.look(rgb, t=j * .7) - .5) + at(x * 2 - 1))); X.append(x[:, 0])
    near.append((torch.stack(X, 1)[:, :, None] - torch.tensor([1 / 6, .5, 5 / 6], device=dev)).abs().amin(1).lt(.09).float().mean()); return out(mix(torch.stack(z, 1))[0][:, -1]).view(-1, 3, 8)
new = lambda n: F.normalize(torch.randn(n, 3, 8, device=dev), dim=-1); P = [p for m in (one, at, mix, out) for p in m.parameters()]; o = torch.optim.Adam(P, 2e-3); t = time.time(); n = 0
while n < N and time.time() - t < 80: L = new(B); e = ((see(L) - L) ** 2).mean(); o.zero_grad(); e.backward(); o.step(); n += 1
with torch.no_grad(): L = new(3000); z = see(L)
print('glances', G, round(time.time() - t), 's weights', sum(p.numel() for p in P), 'steps', n, '| things looked at', round(float(near[-1]), 2), '| each measure', [round(1 - float(((z - L) ** 2)[..., j].mean() / L[..., j].var()), 2) for j in range(8)], flush=True)
