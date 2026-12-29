"""seat maker, 12-30 07:10: the ear's one sheet, second form: it writes as much as it does not know yet, and hears all 128 numbers.  Torch only.  Same place in a look as mouth/ear_memory.py (seat speech): after the brain has thought, before the act is drawn.
    S = sheet.Sheet(n);  own likeness k (n x 3) = S.hear(look n x 3 x 8, felt look n x 8, sound n x 128, lamp n);  lg[:, :3] += heeds * k
What it holds: Q, 64 cells (look x look) that carry 128 sound numbers, and P, 64 x 64, how unsure it still is of every cell: 12,288 numbers a life, never more.  A hearing moves it by P u / (1 + u P u) (sure of this look: little; new to it: all); then what was just heard is a little less sure again (OUT = .1), so that a changed name is followed as soon as with a fifth at every hearing (ear/swap_np.py).
Why: names of other tables fade less.  Twelve names on four tables, back at a table: .82 (nothing less sure again) against .66; twenty-four .76 against .55 (ear/many_np.py; every saying another person's).
GIVEN by us: its make, OUT, that a word said to her (lamp) is not written over what she touched."""
import torch
near1 = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); cells = lambda x: (near1(x)[..., :, None] * near1(x)[..., None, :]).flatten(-2)
class Sheet:
    def __init__(s, n, D=128, lam=1., out=.1, dev='cpu'): s.n, s.lam, s.out, s.Q, s.P = n, lam, out, torch.zeros(n, D, 64, device=dev), torch.eye(64, device=dev).expand(n, 64, 64) / lam
    def write(s, felt, snd, on):
        u = cells(felt) * on[:, None]; e = snd - (s.Q @ u[..., None])[..., 0]; Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdim=True)); s.P = s.P - k[:, :, None] * Pu[:, None] + s.out * u[:, :, None] * u[:, None]; s.Q = s.Q + (e * on[:, None])[:, :, None] * k[:, None]
    def own(s, look): return torch.einsum('ndc,nkc->nkd', s.Q, cells(look))
    @torch.no_grad()
    def hear(s, look, felt, snd, lamp, own=None):
        look, felt, snd = look.float(), felt.float(), snd.float(); on = ((snd.abs().sum(1) > 0) & (felt.abs().sum(1) > 0) & (lamp <= 0)).float(); s.write(felt, snd, on); o = s.own(look) if own is None else own; return (near1(o) * near1(snd)[:, None]).sum(2).clamp(min=0) * (lamp > 0).float()[:, None]
    def keep(s): return dict(Q=s.Q.clone(), P=s.P.clone())
    def back(s, z): s.Q, s.P = z['Q'].clone(), z['P'].clone(); return s
