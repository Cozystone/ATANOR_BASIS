# the open house with sounds that matter: does the true best act pay, are sounds there, is the exam form untouched
import torch
from engine import *
for f in (0, 1, 2):
    n = 4000; form = torch.tensor([[0, f, 0, 0]], dtype=torch.int32, device=DEV); th = born([1])
    for hid in (0, HID): X, a, LP, V, R, mk, end, hand = live(th, rooms([{'U': n}]), 7, RECORD | ANSWER | hid, form=form); s = X[0, :, :, 24:32].abs().sum(2) > 0; print('form', f, 'exam ' if hid else 'lived', 'lives with sound', round(float(s.any(0).float().mean()), 3), 'right for one who knows', round(float(end[0, :, 0].sum() / end[0, :, 1].sum()), 3), 'wholeness', round(float(end[0, :, 6].mean()), 4))
