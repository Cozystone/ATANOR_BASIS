import sys; sys.argv = ['x', 'none']
import torch, ears as E      # aging worked out when read must equal touching every awake cell at every beat, over a long life too; and the traces must be the ones the price was measured with
from infant2 import DEV
g = torch.Generator(device=DEV).manual_seed(3); sp = E.spans(5, 24)[None].to(DEV); sp[0, 0] = 1.; wi = E.wiring(6, E.ONE, 24, 128)[None].to(DEV); s = E.Sheets(16, 24, 128, 6, .4, 5, wi, sp); S = torch.zeros(16, 24, 128, 5, device=DEV); big = 0; sit = torch.randn(9, 3, sum(E.ONE), generator=g, device=DEV); v = None
for t in range(700):
    u, hit, y = sit[torch.randint(0, 9, (16,), generator=g, device=DEV)] + .3 * torch.randn(16, 3, sum(E.ONE), generator=g, device=DEV), E.E3[torch.randint(0, 3, (16,), generator=g, device=DEV)], torch.randn(16, 5, generator=g, device=DEV)
    if v is not None:
        i, kv = s.ki[torch.arange(16), hit.argmax(1)], s.kv[torch.arange(16), hit.argmax(1)]; k = torch.zeros(16, 24, 128, device=DEV).scatter_(2, i, kv); e = y[:, None] - torch.einsum('bmc,bmco->bmo', k, S); aw = v.amax(1); mask = (aw >= aw.topk(12, -1).values[..., -1:]).float(); S = S * (1 - mask * (1 - torch.exp(-1 / sp[0]))[None, :, None])[..., None] + .4 * k[..., None] * e[:, :, None]
    s.write(hit, y, lambda e: e[..., -1] ** 2 * 0); q = s.ask(u); v = torch.einsum('bjd,dc->bjc', u, wi[0]).view(16, 3, 24, 128); k = torch.zeros(16, 3, 24, 128, device=DEV).scatter_(3, s.ki, s.kv); big = max(big, float((q - torch.einsum('bjmc,bmco->bjmo', k, S).mean(2)).abs().max()))
print('700 beats, aging worked out when read against touching every awake cell: largest difference', round(big, 6), '| sizes up to', round(float(q.abs().max()), 2))
