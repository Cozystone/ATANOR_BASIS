# the brain inside the card against flock.fwd, on the very same senses
import torch, engine as E
from engine import *
F.FIRM = FIRM; old = [str(x) for x in sorted((HERE.parent / 'out').glob('inffullplain-corr_ADGHKNPR_10*.pt'))]; print(old)
for name, th in (('newborn', born([1, 2])), ('grown', load(old))):
    kinds = rooms([{k: 40 for k in KINDS}] * 2); X, a, LP, V, R, mk, end, _ = live(th, kinds, 9); p = named(th); al = (mk & 1).float()
    look, sound, rest, felt = X[..., :24].reshape(*X.shape[:3], 3, 8), X[..., 24:32], X[..., 32:34], X[..., 34:]
    with torch.no_grad(): _, lg, v, fo = F.fwd('corr', p, look, rest, felt, sound, torch.zeros(2, X.shape[2], F.HID['corr'], device=DEV))
    lp = lg.log_softmax(3).gather(3, a.long()[..., None])[..., 0]; print(name, 'largest difference: log chance', float(((lp - LP) * al).abs().max()), 'worth', float(((v - V) * al).abs().max()), '| typical size', float(LP.abs().mean()), float(V.abs().mean()))
