# the lamp of the lived room R: how often it switches, by childhood; the exam form must not move.   python fast/t19.py
import torch
from engine import *
th = born([1, 2, 3]); n = 4096; w = rooms([{'R': n}] * 3); form = torch.zeros(3, 4, dtype=torch.int32, device=DEV); form[1, 2] = 50 << 8; form[2, 2] = 8 | 30 << 8
for nm, fl, f in (('lived', RECORD, form), ('exam', RECORD | HID | GREEDY, form), ('exam, no form', RECORD | HID | GREEDY, None)):
    X, a, LP, V, R, mk, end, hand = live(th, w, 7, fl, form=f, floor=.2 if 'exam' in nm else 0.); al = (mk & 1).bool(); lamp = X[..., 33] > 0 if X.shape[-1] > 33 else None
    cols = [(X[..., i].abs() > 0).float().mean().item() for i in range(24, X.shape[-1])]
    best = None
    for i in range(24, X.shape[-1]):
        v = X[..., i]; u = torch.unique(v[0, :3, :50]); 
        if len(u) == 2: sw = ((v[:, 1:] != v[:, :-1]) & al[:, 1:]).float().sum((1, 2)) / al[:, 1:].float().sum((1, 2)); print(nm, 'column', i, 'values', [round(x, 2) for x in u.tolist()], 'switches a beat', [round(x, 3) for x in sw.tolist()])
    print(nm, 'right share', (end[:, 0].view(3, n).sum(1) / end[:, 1].view(3, n).sum(1).clamp(min=1)).tolist() if end.shape[0] == 3 * n else end.shape, 'fed at the end', end.view(3, n, -1)[:, :, 3].mean(1).tolist())
