"""critic: a hand-made being that never asks what kind of land it is in.  One plain memory sheet, worked by the delta rule: value of a thing = w . key; after an act w += rate * (felt - w . key) * key / |key|^2; every second w *= keep.  Always the thing it values most.  Nothing marks a door for it, nothing is inferred.
key 'look': the 8 numbers of the thing.  key 'look+place': also where it stands (3 numbers).  key 'look*signs': look and place, once plain, once times the lamp (-1/1), once times the bell.
Hands: given (it knows where its acts lead), so all later rooms can only gain by what the sheet carried.
   python sheet_being.py N SEED      belly plays no part (all it feels is +1 good place, -.5 bad place)"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '3'); sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'twin')); sys.path.insert(0, str(HERE))
import torch
torch.set_num_threads(3)
from infants import WVH, G6, pm
torch.set_num_threads(3)
def keys(w, how):
    n = w.n; pl = torch.eye(3).expand(n, 3, 3); x = w.look
    if how == 'look': return x
    x = torch.cat([x, pl], 2)
    if how == 'look+place': return x
    if how == 'look*signs': l, b = w.lampnow.float() * 2 - 1, w.bellnow.float() * 2 - 1; return torch.cat([x, x * l[:, None, None], x * b[:, None, None]], 2)
@torch.no_grad()
def live(n, seed, how, rate, keep, cond):
    g = torch.Generator().manual_seed(seed); w = WVH(n, g, True, only=list(range(18)), lawless=cond == 'newlaw'); w.stay = True; q0 = w.q.clone(); i = torch.arange(n); dice = torch.Generator().manual_seed(seed + 1); W = None; wrong = []
    for t in range(128):
        w.sense(); k = keys(w, how); W = torch.zeros(n, k.shape[2]) if W is None else W
        if cond == 'doors': W = torch.where(w.door[:, None], 0., W)
        v = torch.einsum('nkf,nf->nk', k, W) + 1e-4 * torch.rand(n, 3, generator=dice); pl = v.argmax(1); a = (w.wire == pl[:, None]).long().argmax(1); r, e, ok, pr, _ = w.step(a); wrong.append(~ok); u = k[i, pl]; f = torch.where(ok, 1., -.5); W = W * keep; W = W + rate * (f - (u * W).sum(1))[:, None] * u / (u * u).sum(1, keepdim=True)
    x = torch.stack(wrong, 1).view(n, 16, 8).float(); return x.sum(2), x[:, :, 0], q0
if __name__ == '__main__':
    n, seed = int(sys.argv[1]), int(sys.argv[2]); late = lambda x: x[:, 8:].mean(1); mid = lambda x: x[:, 1:4].mean(1)
    for how in ('look', 'look+place', 'look*signs'):
        for rate in (.3, .6, 1.):
            for keep in (1., .97, .9):
                R = {c: live(n, seed, how, rate, keep, c) for c in ('plain', 'doors', 'newlaw')}; q = R['plain'][2]; P_, D_, L_ = (R[c][0] for c in ('plain', 'doors', 'newlaw')); g_ = late(D_) - late(P_)
                print(f'{how:11s} rate {rate:.1f} keep {keep:.2f} | W(1) {float(P_[:, 0].mean()):.2f} (2-4) {float(mid(P_).mean()):.2f} (9-16) {float(late(P_).mean()):.2f} | wiped 9-16 {float(late(D_).mean()):.2f} new law {float(late(L_).mean()):.2f} | gain over wiped by rule', ' '.join(f'{nm} {float(g_[torch.isin(q, torch.tensor(ks))].mean()):+.2f}' for nm, ks in G6), '| F taste, never lived, 9-16', f'{float(R["plain"][1][torch.isin(q, torch.tensor((12, 17)))][:, 8:].mean()):.2f}', flush=True)
