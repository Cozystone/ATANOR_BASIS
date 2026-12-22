"""Infant with one new part: synapses that change within the life (E31).
Given by the designer (declared): synapses w from a look to an expected outcome, w = 0 at birth of every life; after a touch  w <- keep * w + rate * (lesson - w.k) * k  (error-gated plasticity, as dopamine-gated synapses in animals).
Not given: what a look is turned into (k), the rate, the keeping and the lesson (all from the core, reared), and what the expectation is good for: it enters choice through random reared connections, with no sign.
NET=gru: the plain brain of infant2; NET=plast: with the part; NET=plastoff: the part present but its rate held at 0 (same size).
python infant3.py grow KINDS SEED UPDATES"""
import os, sys, torch
from torch import nn
from torch.nn import functional as F
import infant2 as I
import rooms2
PLAIN = I.Infant
D, K, A, W = I.D, I.K, I.A, I.W; NET, P = os.environ.get('NET', 'plast'), 32
class Plast(nn.Module):
    def __init__(s, core=176):
        super().__init__(); s.core, s.hid = core, core + P; s.cell = nn.GRU(K * D + W + 2 + D + 2 * A + 1, core); s.act = nn.Sequential(nn.Linear(core, 128), nn.Tanh(), nn.Linear(128, 2 * A)); s.val = nn.Linear(core, 1)
        s.see = nn.Linear(D, 128); s.where = nn.Parameter(torch.randn(K, 128) * .1); s.ctx = nn.Linear(core + W, 128, bias=False); s.thing = nn.Sequential(nn.Tanh(), nn.Linear(128, 2)); s.register_buffer('eye', torch.eye(A))
        s.key = nn.Linear(D, P, bias=False); s.key2 = nn.Sequential(nn.Linear(D, P), nn.Tanh(), nn.Linear(P, P, bias=False)); s.teach = nn.Linear(core, 3); s.useq = nn.Linear(1, 128, bias=False)
        with torch.no_grad(): s.teach.weight.mul_(.1); s.teach.bias.copy_(torch.tensor([0., 3., 0.])); s.key2[2].weight.mul_(.1)
    def k(s, x): return F.normalize(s.key(x) + s.key2(x) * (x.abs().sum(-1, keepdim=True) > 0), dim=-1, eps=1e-3)
    def forward(s, look, rest, felt, sound, h):
        T, n = look.shape[:2]; y, c = s.cell(torch.cat([look.flatten(2), sound, rest, felt], 2), h[..., :s.core].contiguous()); w = h[0, :, s.core:]
        r, keep, les = s.teach(y).unbind(2); touched = felt[..., D:D + K].sum(2); r = r.sigmoid() * touched * (NET != 'plastoff'); keep = keep.sigmoid(); les = felt[..., -1] + les; kf, kl = s.k(felt[..., :D]), s.k(look); q = []
        if T == 1:
            e = les[0] - (w * kf[0]).sum(1); w = w * keep[0, :, None] + (r[0] * e)[:, None] * kf[0]; q = (kl[0] * w[:, None]).sum(2)[None]
        else:   # a whole life at once (w = 0 at its start): the misses e solve one triangular system
            G, c0 = kf.transpose(0, 1), keep.clamp(min=1e-6).log().cumsum(0).T; low = torch.ones(T, T, device=w.device).tril(); dec = (c0[:, :, None] - c0[:, None]).clamp(max=0).exp() * low; R = r.T   # dec[t, s]: what is left at t of a lesson at s
            M = F.pad(dec[:, :-1], (0, 0, 1, 0)) * low.tril(-1) * R[:, None] * (G @ G.transpose(1, 2)); e = torch.linalg.solve_triangular(M + torch.eye(T, device=w.device), les.T[..., None], upper=False, unitriangular=True)[..., 0]
            q = torch.einsum('nts,nstj->ntj', dec * (R * e)[:, None], torch.einsum('nsp,tnjp->nstj', G, kl)).transpose(0, 1)
        q = q[..., None]; z = s.thing(s.see(look) + s.where + s.ctx(torch.cat([y, sound], 2))[:, :, None] + s.useq(q)); o = s.act(y).view(T, n, A, 2) + F.pad(z, (0, 0, 0, 1))
        return torch.cat([c, w[None]], 2), o[..., 0], s.val(y)[..., 0], o[..., 1]
class Hebb(nn.Module):
    """NET=hebb: the same idea with less given (E31, 12-23 01:45). One small sheet of synapses, zero at birth of every life: what was active together is tied, S <- keep * S + gate * post pre.
    Not given any more: that the lesson is the change of wholeness, that the thing touched is what is learnt about, that the outcome is a worth. pre, post, gate and keeping all come from the core and are reared. The sheet is read with every thing in view, as the eye already is."""
    def __init__(s, core=176, P=24, Q=12):
        super().__init__(); s.core, s.P, s.Q, s.hid = core, P, Q, core + P * Q; s.cell = nn.GRU(K * D + W + 2 + D + 2 * A + 1, core); s.act = nn.Sequential(nn.Linear(core, 128), nn.Tanh(), nn.Linear(128, 2 * A)); s.val = nn.Linear(core, 1)
        s.see = nn.Linear(D, 128); s.where = nn.Parameter(torch.randn(K, 128) * .1); s.ctx = nn.Linear(core + W, 128, bias=False); s.thing = nn.Sequential(nn.Tanh(), nn.Linear(128, 2)); s.register_buffer('eye', torch.eye(A))
        s.look = nn.Linear(D, P, bias=False); s.pre = nn.Linear(core + K * D + W + 2 + D + 2 * A + 1, P); s.post = nn.Linear(core, Q); s.gate = nn.Linear(core, 2); s.read = nn.Linear(Q, 128, bias=False)
        with torch.no_grad(): s.gate.bias.copy_(torch.tensor([0., 3.]))
    def forward(s, look, rest, felt, sound, h):
        T, n = look.shape[:2]; x = torch.cat([look.flatten(2), sound, rest, felt], 2); y, c = s.cell(x, h[..., :s.core].contiguous()); S = h[0, :, s.core:].view(n, s.Q, s.P)
        pre = torch.tanh(s.pre(torch.cat([y, x], 2))) / s.P ** .5; post = torch.tanh(s.post(y)); g, keep = s.gate(y).sigmoid().unbind(2); post = post * g[..., None] * 2; key = s.look(look)
        if T == 1: S = S * keep[0, :, None, None] + post[0, :, :, None] * pre[0, :, None]; q = torch.einsum('nqp,njp->njq', S, key[0])[None]
        else:
            c0 = keep.clamp(min=1e-6).log().cumsum(0).T; dec = (c0[:, :, None] - c0[:, None]).clamp(max=0).exp().tril(); a = torch.einsum('snp,tnjp->ntjs', pre, key) * dec[:, :, None]; q = (a.flatten(1, 2) @ post.transpose(0, 1)).view(n, T, K, s.Q).transpose(0, 1)
        z = s.thing(s.see(look) + s.where + s.ctx(torch.cat([y, sound], 2))[:, :, None] + s.read(q)); o = s.act(y).view(T, n, A, 2) + F.pad(z, (0, 0, 0, 1))
        return torch.cat([c, S.flatten(1)[None]], 2), o[..., 0], s.val(y)[..., 0], o[..., 1]
if NET != 'gru': I.Infant = Hebb if NET == 'hebb' else Plast
if __name__ == '__main__':
    print(NET, 'weights', sum(p.numel() for p in I.Infant().parameters()), 'plain', sum(p.numel() for p in (I.Infant().parameters() if NET == 'gru' else ())), flush=True)
    if sys.argv[1] == 'grow': I.grow(sys.argv[2], *[int(x) for x in sys.argv[3:]])
