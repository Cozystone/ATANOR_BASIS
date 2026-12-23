"""From a thing's eight measures to something an eye can see (12-23 23:32, toward gate 8). The rooms keep their rules; only the way in changes: one small picture of the table with up to three things on it, nothing cut out or labelled.
eight measures -> colour (3), size, tallness, lean, stripes' darkness, stripes' closeness. (First try had corner-ness as the eighth: the picture told .03 of it.) Blank place: bare table. Place and light wander a little from beat to beat, so the same thing never gives the same dots twice."""
import torch
H, W3 = 20, 60       # dots, three places side by side
def draw(look, g=None, wander=True, k=1):
    """look: n x 3 x 8 -> n x 3 x H*k x W3*k, 0..1 (k: finer dots)"""
    n, dev = len(look), look.device; q = torch.sigmoid(look * 2.6); blank = look.abs().sum(2) == 0; r = lambda *z: torch.rand(*z, generator=g, device=dev) * 2 - 1 if wander else torch.zeros(*z, device=dev)
    y, x = torch.meshgrid((torch.arange(H * k, device=dev) + .5) / k, (torch.arange(20 * k, device=dev) + .5) / k, indexing='ij'); at = r(n, 3, 2) * 1.6; light = 1 + .08 * r(n, 1, 1, 1)
    X, Y = x - 10 - at[..., 0, None, None], y - 10 - at[..., 1, None, None]; f = lambda k: q[..., k, None, None]
    lean = (f(5) - .5) * 2.4; X, Y = X * lean.cos() + Y * lean.sin(), -X * lean.sin() + Y * lean.cos(); size = 3.6 + 3.6 * f(3); tall = torch.exp((f(4) - .5) * 1.1); u, v = (X * tall).abs() / size, (Y / tall).abs() / size
    p = 2.8; d = (u.clamp(min=1e-4) ** p + v.clamp(min=1e-4) ** p) ** (1 / p); m = torch.sigmoid((1 - d) * size * 1.6) * ~blank[..., None, None]; stripe = 1 - (.25 + .6 * f(6)) * (.5 + .5 * torch.sin(Y * (.8 + 1.5 * f(7))))
    c = .12 + .88 * q[..., :3]; img = (c[..., None, None] * stripe[:, :, None]) * m[:, :, None] + .5 * (1 - m[:, :, None]); return (torch.cat(list(img.unbind(1)), -1) * light).clamp(0, 1)
if __name__ == '__main__':
    import time, numpy as np; from PIL import Image; torch.set_num_threads(4); g = torch.Generator().manual_seed(1); F = torch.nn.functional
    L = F.normalize(torch.randn(8, 3, 8, generator=g), dim=-1); L[::3, 2] = 0; a = draw(L, g); b = draw(L, g); im = torch.cat([torch.cat(list(a), 1), torch.cat(list(b), 1)], 2); Image.fromarray((im.permute(1, 2, 0).numpy() * 255).astype('uint8')).resize((im.shape[2] * 6, im.shape[1] * 6), 0).save('tmp/picture.png')
    t = time.time(); L = F.normalize(torch.randn(6000, 3, 8, generator=g), dim=-1); I = draw(L, g); print('draws', round(6000 / (time.time() - t)), 'pictures a second on four cores', tuple(I.shape))
    # can the eight measures be had back from the picture? a small eye, taught here only to price the picture
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 5, 2, 2), torch.nn.Tanh(), torch.nn.Conv2d(16, 24, 5, 2, 2), torch.nn.Tanh(), torch.nn.Flatten(), torch.nn.Linear(24 * 5 * 15, 24)); o = torch.optim.Adam(net.parameters(), 2e-3); t = time.time(); print('weights', sum(p.numel() for p in net.parameters()))
    while time.time() - t < 22: L = F.normalize(torch.randn(256, 3, 8), dim=-1); e = ((net(draw(L) - .5).view(-1, 3, 8) - L) ** 2).mean(); o.zero_grad(); e.backward(); o.step()
    with torch.no_grad(): L = F.normalize(torch.randn(3000, 3, 8), dim=-1); z = net(draw(L) - .5).view(-1, 3, 8); print('share of each measure told by the picture after 22 s', [round(1 - float(((z - L) ** 2)[..., k].mean() / L[..., k].var()), 2) for k in range(8)])
