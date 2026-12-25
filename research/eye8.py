"""Colour as the body's eye gives it: the whole colour, whatever the light (rgb of length one), heard by eight narrow colour cells (fixed random waves, nothing learnt), so that two things of different colour look different."""
import torch
from torch.nn import functional as F
_g = torch.Generator().manual_seed(88); OM = torch.randn(3, 8, generator=_g) * 5.; PH = torch.rand(8, generator=_g) * 6.2832
unit = lambda c: F.normalize(c, dim=-1)
def look(c): u = unit(c); return F.normalize(torch.cos(u @ OM.to(c.device) + PH.to(c.device)), dim=-1)
if __name__ == '__main__':
    c = torch.rand(20000, 3, 3); c = c / c.amax(2, keepdim=True); x = look(c); s = (x @ x.transpose(1, 2))[:, 0, 1]; print('two things: likeness of their looks, tenths', ' '.join('%.2f' % v for v in s.quantile(torch.tensor([.1, .5, .9]))))
