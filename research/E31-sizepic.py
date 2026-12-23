"""The same ruler as sizeprice.py, on the picture world: how large things stand there and how much the eye could tell."""
import torch, sizeprice as Q, eyed as Y
from picture import draw
n, DEV, g = Q.n, Q.DEV, Q.g; L = torch.nn.functional.normalize(torch.randn(n, 3, 8, generator=g, device=DEV), dim=2); rgb = draw(L, g, k=Y.SZ).permute(0, 2, 3, 1) * 255; xy = torch.full((n, 2), .5, device=DEV); size = (3.6 + 3.6 * torch.sigmoid(L[:, 1, 3] * 2.6)).mean() * Y.SZ
Q.show('pictures', rgb, xy, L[:, 1], f'half-width {float(size):.1f} dots')
