# seat na, 12-30, second wall.  The same brain (fast9/plain_5.py), one thing changed: a sheet of the joined memory is trusted by how well it foretold the FOOD in this life (what the child would have expected of the thing it took, had it listened to that sheet alone), not by how well it foresaw the child's whole thought.
# No new wires: each sheet's foretelling goes through the child's own reading and its own expectation.  Births with p['food'] (M, 2): log sharpness, and how much of the old trust stays (1 old, 0 new).  Without it the brain is as it was.
import sys, types, torch, plain_5 as _J
_s = open(_J.__file__, encoding='utf-8').read().split("if __name__ == '__main__'")[0]
def _r(a, b):
    global _s; assert _s.count(a) == 1, (a[:70], _s.count(a)); _s = _s.replace(a, b)
_r("Sb, Lr = st[4], st[5];", "Sb, Lr = st[4], st[5][..., :GB]; food_ = p.get('food'); Fe, Pd = st[5][..., GB:2 * GB], st[5][..., 2 * GB:].view(M, n, GB, A);")
_r("eye_ = torch.eye(K, device=DEV, dtype=look.dtype)\n", "eye_ = torch.eye(K, device=DEV, dtype=look.dtype)\n        if food_ is not None: Fe = (p['food.fade'] if 'food.fade' in p else LAMB) ** one_[..., None] * Fe + did * ((Pd * felt[..., None, D + A:D + 2 * A]).sum(3) - felt[..., 16:17]) ** 2; Fe = Fe.detach(); tn_ = (-food_[:, None, :1].exp() * Fe + p['bank.trust'][:, None, 1:]).softmax(2); tr_ = food_[:, None, 1:2] * tr_ + (1 - food_[:, None, 1:2]) * tn_\n")
_r("bank_ = (stay_, Lr,", "qg_ = torch.einsum('mngqc,mnkgc->mngkq', seen_, torch.stack(askb, 2) * 3 ** .5) if food_ is not None else None; bank_ = [stay_, torch.cat([Lr, Fe, Pd.flatten(2)], 2),")
_r("*((ctx_,) if opts & SCENE else ())); q2 = q2 if opts & BOTH else qb_", "*((ctx_,) if opts & SCENE else ())]; q2 = q2 if opts & BOTH else qb_")
_r("rd_ = rd_ + torch.einsum('mnki,moi->mnko', qb_, p['bank.read']) if opts & BOTH and opts & BANK else rd_;", "base_ = rd_; rd_ = rd_ + torch.einsum('mnki,moi->mnko', qb_, p['bank.read']) if opts & BOTH and opts & BANK else rd_;")
_r("    t = torch.tanh(t) * (1 + torch.tanh(", "    bare_ = t - (rd_ - base_)\n    t = torch.tanh(t) * (1 + torch.tanh(")
_r("    o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', h))).view(M, n, A, 2) + t;", "    if food_ is not None: tg_ = torch.einsum('mngki,mi->mngk', torch.tanh(bare_[:, :, None] + torch.einsum('mngki,moi->mngko', qg_, p['bank.read'])), p['thing.1.weight'][:, 1]) + p['thing.1.bias'][:, None, None, 1:2]; tg_ = torch.einsum('mnae,mnge->mnga', L0 + dv, tg_) if opts & LEAD else tg_\n    o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', h))).view(M, n, A, 2); a2_ = o[..., 1]; o = o + t\n    if food_ is not None: bank_[1] = torch.cat([bank_[1][..., :2 * GB], (tg_ + a2_[:, :, None]).flatten(2)], 2)\n    _dummy = 0;")
_r("*((z(GB, Q, CB), z(GB)) if opts & BANK else ())", "*((z(GB, Q, CB), z(GB * (2 + A))) if opts & BANK else ())")
import os
GBX = int(os.environ.get('GBX', 16))      # more sheets than sixteen (plain torch only)
if GBX != 16: _r('BANK, GB, CB, PB, LAMB = 268435456, 16, 12, 192, .98', f'BANK, GB, CB, PB, LAMB = 268435456, {GBX}, 12, {GBX * 12}, .98')
J = types.ModuleType('food_plain'); J.__file__ = _J.__file__; exec(compile(_s, 'foodmind_plain', 'exec'), J.__dict__)
