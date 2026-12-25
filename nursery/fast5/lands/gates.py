"""How long do the memory sheets keep what they hold, and how firmly do they write, second by second of a room (exam form, one look a second)?   python tmp/voyage/gates.py N FILE:GIFTS .."""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, 'fast5')
import torch, engine as E
from engine import *
@torch.no_grad()
def gates(th, opts, n, seed, which=0, T=128):
    M = len(th); form = torch.zeros(M, 4, dtype=torch.int32, device=DEV); form[:, 2] = which << 16; X, a, LP, V, R, mk, end, hand, DT, FE = live(th, rooms([{'V': n}] * M), seed, HID | GREEDY | RECORD, floor=.2, opts=opts, form=form, gap=1., span=float(T), T=T); p = named(th); b = n; N = T * b; H3 = 3 * H; tr = lambda x: x.transpose(1, 2); e = lambda *s: torch.empty(*s, device=DEV); EL, EW = gone(DT, opts); EL, EW = EL.contiguous(), EW.contiguous()
    Xf = X.view(M, N, NX); bw = p['beat.weight']; EC = e(M, T, b, 7); XW = torch.baddbmm(torch.cat([p['cell.bias_ih_l0'], p['beat.bias']], 1)[:, None], Xf, tr(torch.cat([p['cell.weight_ih_l0'], bw[:, :, :NX]], 1))); HS, HA, SV = e(M, T + 1, b, H), e(M, T, b, H), e(M, T, b, 4 * H); HS[:, 0] = 0; Wh, bh, hw = tr(torch.cat([p['cell.weight_hh_l0'], bw[:, :, NX:]], 1)).contiguous(), f_.pad(p['cell.bias_hh_l0'], (0, 3))[:, None], e(M, b, H3 + 3)
    for t in range(T): torch.baddbmm(bh, HS[:, t], Wh, out=hw); LEARN.cell_fwd(M * b * H, M, b, T, t, XW, hw, HS, HA, SV, EL, EC, opts, block=H)
    f = lambda k: torch.sigmoid(torch.einsum('mtbh,moh->mtbo', HA, p[k + '.weight']) + p[k + '.bias'][:, None, None])
    hit = X[:, :, :, 42:45].sum(3) > 0      # something was touched a look ago: only then there is something to write
    return f('gate'), f('gate2') if bool((opts & OWN2).any()) else None, hit
if __name__ == '__main__':
    n = int(ARG[0]); F_ = [x.rsplit(':', 1) for x in ARG[1:]]; th = load([x for x, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); G, G2, hit = gates(th, opts, n, 3); M = len(th)
    for nm, Z in (('first memory (and the second, unless it has its own)', G), ('second memory', G2)):
        if Z is None: continue
        print(nm)
        for m, (x, o) in enumerate(F_): z = Z[m].view(16, 8, n, 2); k = z[1:, :, :, 1]; w = z[1:, :, :, 0]; print(f'  {os.path.basename(x)[:-3]:22s} kept at second 0..7 of a room', ' '.join('%.3f' % float(v) for v in k.mean((0, 2))), '| over a room', '%.3f' % float(k.log().sum(1).mean().exp()), '| write', ' '.join('%.2f' % float(v) for v in w.mean((0, 2))))
