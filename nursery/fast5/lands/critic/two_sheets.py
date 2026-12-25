"""critic: hand-made beings with SEVERAL plain memory sheets and no idea of lands or doors: every sheet foretells the worth of the three places, the being leans on the sheets that foretold best lately (weight = exp(-sharp * faded squared surprise)).  Hands given.
 fast+slow   one quick sheet (look+place, keep .8) and one slow sheet that never forgets (look x signs): liking what resembles what has fed it, all its life
 five        quick sheet of things, of places, of things by lamp and of things by bell, plus the slow one: here WHICH sheet is leant on is itself carried on = a cheap way of knowing the land
 record fades by `mem` a second.   python two_sheets.py N SEED"""
import sys; from sheet_being import *
def feats(w):
    n = w.n; pl = torch.eye(3).expand(n, 3, 3); x = w.look; l, b = w.lampnow.float() * 2 - 1, w.bellnow.float() * 2 - 1; on = lambda z, s: torch.cat([z * (s > 0)[:, None, None], z * (s < 0)[:, None, None]], 2); return dict(both=torch.cat([x, pl], 2), slow=torch.cat([x, x * l[:, None, None], x * b[:, None, None]], 2), thing=x, place=pl, thingL=on(x, l), thingB=on(x, b), placeL=on(pl, l), placeB=on(pl, b))
@torch.no_grad()
def live(n, seed, sheets, mem, sharp, cond):
    g = torch.Generator().manual_seed(seed); w = WVH(n, g, True, only=list(range(18)), lawless=cond == 'newlaw'); w.stay = True; q0 = w.q.clone(); i = torch.arange(n); dice = torch.Generator().manual_seed(seed + 1); W = {}; bad = torch.zeros(n, len(sheets)); wrong = []
    for t in range(128):
        w.sense(); F_ = feats(w)
        for k, _, _ in sheets: W.setdefault(k, torch.zeros(n, F_[k].shape[2]))
        if cond == 'doors': W = {k: torch.where(w.door[:, None], 0., v) for k, v in W.items()}; bad = torch.where(w.door[:, None], 0., bad)
        V_ = torch.stack([torch.einsum('nkf,nf->nk', F_[k], W[k]) for k, _, _ in sheets], 1); lean = (-sharp * bad).softmax(1); v = (V_ * lean[:, :, None]).sum(1) + 1e-4 * torch.rand(n, 3, generator=dice); pl = v.argmax(1); a = (w.wire == pl[:, None]).long().argmax(1); r, e, ok, pr, _ = w.step(a); wrong.append(~ok); f = torch.where(ok, 1., -.5); bad = bad * mem + (f[:, None] - V_[i, :, pl]) ** 2
        for k, rate, keep in sheets: u = F_[k][i, pl]; W[k] = W[k] * keep; W[k] = W[k] + rate * (f - (u * W[k]).sum(1))[:, None] * u / (u * u).sum(1, keepdim=True).clamp(min=1e-6)
    x = torch.stack(wrong, 1).view(n, 16, 8).float(); return x.sum(2), x[:, :, 0], q0
if __name__ == '__main__':
    n, seed = int(sys.argv[1]), int(sys.argv[2]); late = lambda x: x[:, 8:].mean(1); mid = lambda x: x[:, 1:4].mean(1)
    for nm_, sh in (('fast+slow', (('both', 1., .8), ('slow', .6, 1.))), ('five', (('thing', 1., .8), ('place', 1., .8), ('thingL', 1., .9), ('thingB', 1., .9), ('placeL', 1., .9), ('placeB', 1., .9), ('slow', .6, 1.)))):
        for mem in (.9, .98):
            for sharp in (.5, 2.):
                R = {c: live(n, seed, sh, mem, sharp, c) for c in ('plain', 'doors', 'newlaw')}; q = R['plain'][2]; P_, D_, L_ = (R[c][0] for c in ('plain', 'doors', 'newlaw')); lo = min(float(late(D_).mean()), float(late(L_).mean())); g_ = late(D_) - late(P_); m_ = mid(D_) - mid(P_)
                print(f'{nm_:9s} record {mem:.2f} sharp {sharp:.1f} | W(1) {float(P_[:, 0].mean()):.2f} (2-4) {float(mid(P_).mean()):.2f} (9-16) {float(late(P_).mean()):.2f} | wiped {float(late(D_).mean()):.2f} new law {float(late(L_).mean()):.2f} | gain {lo - float(late(P_).mean()):+.2f}, over wiped in 2-4 {float(m_.mean()):+.2f} | over wiped by rule', ' '.join(f'{nm} {float(g_[torch.isin(q, torch.tensor(ks))].mean()):+.2f}' for nm, ks in G6[:-1]), '| F taste, never lived', f'{float(R["plain"][1][torch.isin(q, torch.tensor((12, 17)))][:, 8:].mean()):.2f}', flush=True)
