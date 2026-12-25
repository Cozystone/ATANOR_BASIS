"""fast8 = fast7 + gift 1073741824 (BOTH): the adding second sheet and the joined bank both speak, each heard by the weighing units through wires of its own (bank.read, 128 x 12)"""
from pathlib import Path
R = Path('fast8')
def ch(f, pairs):
    p = R / f; t = p.read_text(encoding='utf-8')
    for a, b in pairs: assert t.count(a) == 1, (f, t.count(a), a[:110]); t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n'); print(f, 'changed in', len(pairs), 'places')
ch('life.cu', [
 ('#define LEAD 536870912 ', '#define BOTH 1073741824      // the joined bank does not take the second sheet\'s place: both are heard, each through wires of its own\n#define LEAD 536870912 '),
 ('float q[K][Q], q2[K + 1][Q]; {', 'float q[K][Q], q2[K + 1][Q], q3[K + 1][Q]; {'),
 ('s += lt[g] * y; } q2[k][r] = s * 1.7320508075688772f; } } }', 's += lt[g] * y; } (op & BOTH ? q3 : q2)[k][r] = s * 1.7320508075688772f; } } }'),
 ('if (op & TWO) mv<128, Q>(w + at[29], q2[k], z); float s = tb[0];', 'if (op & TWO) mv<128, Q>(w + at[29], q2[k], z); if (op & BOTH) mv<128, Q>(w + at[50], q3[k], z); float s = tb[0];'),
 ('mv<128, Q>(w + at[29], q2[K], z); float s = tb[0];', 'mv<128, Q>(w + at[29], q2[K], z); if (op & BOTH) mv<128, Q>(w + at[50], q3[K], z); float s = tb[0];')])
ch('engine.py', [
 ('LEAD = 536870912      #', 'BOTH = 1073741824      # gift 1073741824: the joined bank does not take the place of the second sheet; the weighing units hear both, each through wires of its own (12-25 16:20)\nLEAD = 536870912      #'),
 ("('hand.pace', (2,))]; OWN2", "('hand.pace', (2,)), ('bank.read', (128, Q))]; OWN2"),
 ("put(part('hand.pace')); return", "put(part('hand.pace')); put(strips(part('bank.read'))); return"),
 ("    a, b, z = OFF['beat.weight']; c, d, z = OFF['beat.bias']; th[:, c:d]", "    a, b, z = OFF['bank.read']\n    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(980000 + int(s))) * 2 - 1) / Q ** .5).to(DEV)      # as loud as the wires for the second sheet\n    a, b, z = OFF['beat.weight']; c, d, z = OFF['beat.bias']; th[:, c:d]"),
 ("bk = ((opts & BANK) > 0).view(M, 1, 1); bk = bk if bool(bk.any()) else None", "bk = ((opts & BANK) > 0).view(M, 1, 1); bo = ((opts & BOTH) > 0).view(M, 1, 1) & bk; bk = bk if bool(bk.any()) else None; r3 = p['bank.read'] * bo if bool(bo.any()) else None"),
 ("q2 = torch.where(bk[..., None], qb, q2)", "q2 = torch.where((bk & ~bo)[..., None], qb, q2)"),
 ("baddbmm_(q2.view(M, N * TK, Q), tr(r2)); cnt = ", "baddbmm_(q2.view(M, N * TK, Q), tr(r2)); ZK = ZK.baddbmm_(qb.view(M, N * TK, Q), tr(r3)) if has2 and bk is not None and r3 is not None else ZK; cnt = "),
 ("dq2 if bk is None else dq2 * ~bk, dJ2", "dq2 if bk is None else dq2 * ~(bk & ~bo), dJ2"),
 ("SB, LR, dq2 * bk, dJB", "SB, LR, (dq2 if r3 is None else torch.where(bo, torch.bmm(DZK, r3), dq2)) * bk, dJB"),
 ("dWB[..., :GB].sum(1)], 1) * on_[:, 0]", "dWB[..., :GB].sum(1)], 1) * on_[:, 0]; g['bank.read'] = torch.zeros_like(p['bank.read']) if r3 is None else torch.bmm(tr(DZK), qb.view(M, N * TK, Q)) * bo")])
ch('plain_5.py', [
 ('LEAD = 536870912      # gift', 'BOTH = 1073741824      # gift 1073741824: the joined bank does not take the place of the second sheet; both are heard, each through wires of its own\nLEAD = 536870912      # gift'),
 ("q2 = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, seen_, torch.stack(askb, 2) * 3 ** .5); bank_ = (stay_, Lr)", "qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, seen_, torch.stack(askb, 2) * 3 ** .5); bank_ = (stay_, Lr); q2 = q2 if opts & BOTH else qb_"),
 ("rd_ = torch.einsum('mnki,moi->mnko', q2, p['read2.weight']); t = t", "rd_ = torch.einsum('mnki,moi->mnko', q2, p['read2.weight']); rd_ = rd_ + torch.einsum('mnki,moi->mnko', qb_, p['bank.read']) if opts & BOTH and opts & BANK else rd_; t = t")])
ch('t28.py', [("for k_ in ('bank.look',", "a_, b_, _z = OFF['bank.read']; th[:, a_:b_] = .3 * torch.randn(M, b_ - a_, generator=g, device=DEV)\nfor k_ in ('bank.look',")])
