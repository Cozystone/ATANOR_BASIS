"""eye_half.py (12-30 11:35, speech, with na's finding of 11:09): the organ of eye_guess.py, but she looks through (birth + A): what is closed is never wholly closed.   All lessons go into A as before ; at birth it changes nothing.
As links: one layer of 8 by 8 in front of everything that takes a look: LINK = (1 + A) sqrt 8 / |1 + A| ; A moves by the one law of eye_guess.py.   perfect: M 8 8 eyes for some lives (a ruler, not a part)"""
import torch, eye_guess
class EyeHalf(eye_guess.Eye):
    fixed = None      # (mask N, eyes N 8 8): lives that look through a given eye
    def link(s):
        B = s.one + s.A; B = B * 8 ** .5 / B.flatten(1).norm(dim=1)[:, None, None]
        return B if s.fixed is None else torch.where(s.fixed[0][:, None, None], s.fixed[1], B)
    def see(s, x): y = torch.einsum('nij,n...j->n...i', s.link(), x.to(s.A)); return y * (x.norm(dim=-1, keepdim=True) / y.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(y)
