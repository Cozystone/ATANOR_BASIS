"""Speakers without a mind of their own, put in the place of the mouth in the very same exam (12-30).  Each calls when the belly is under .6, exactly and without noise.
 echo: the last word heard.   any: one of the names heard, by lot.   ledger: a table: for every thing the last word that came with it; the food is what fed last, and if what was handed did not feed, one of the others."""
import torch
from torch.nn import functional as F
class Speaker:
    def __init__(s, kind, below=.6): s.kind, s.below = kind, below
    def __call__(s, w, t, v, y):
        n, i = w.n, w.i; D = w.look.device
        if t == 0: s.last = torch.zeros(n, 8, device=D); s.names = torch.zeros(n, 3, 8, device=D); s.fed = torch.zeros(n, dtype=torch.long, device=D)
        on = w.snd.abs().sum(1) > 0; f = w.wasfelt; tch = f[:, :8].abs().sum(1) > 0; k = ((f[:, None, :8] - w.base) ** 2).sum(2).argmin(1); s.last = torch.where(on[:, None], w.snd, s.last); m = on & tch; s.names[i[m], k[m]] = w.snd[m]; dv = f[:, 16]; s.fed = torch.where(tch & (dv > 0), k, torch.where(tch & (k == s.fed) & (dv <= 0), (s.fed + 1 + w.ri(2, n)) % 3, s.fed))
        y = {'echo': s.last, 'any': s.names[i, w.ri(3, n)], 'ledger': s.names[i, s.fed]}[s.kind]; return (w.held & (w.store < s.below) & (y.abs().sum(1) > 0)).float(), y
