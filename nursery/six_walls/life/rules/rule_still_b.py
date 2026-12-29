"""How a home's child learns (home3.py, RULE=rule_still): not at all.  To try the home itself, also without the card.
SHAKE > 0: every learning shakes all links by that share of their size, a harm the gate must see.  SPOIL=n: the n-th learning writes a link that is no number.  FAIL=n: the n-th learning breaks off."""
import os, torch, anyroom as Y
E, DEV = Y.E, Y.DEV; SHAKE, SPOIL, FAIL = float(os.environ.get('SHAKE', 0)), int(os.environ.get('SPOIL', 0)), int(os.environ.get('FAIL', 0))
class Learner:
    def __init__(s, file, step, lam): s.th = E.load([file]); s.older, s.birth = s.th.clone(), s.th.clone(); s.p = E.named(s.th); s.n, s.days, s.on, s.rows, s.seed = 0, 0, True, 0, 0; s.g = torch.Generator(device=DEV)
    def lived(s, row): assert row.shape == (1, 56), row.shape; s.rows += 1
    def learn(s):
        if not s.on: return
        s.n += 1
        if s.n == FAIL: raise RuntimeError('as asked for')
        if SHAKE: s.th += SHAKE * s.th.abs().mean() * torch.randn(s.th.shape, generator=s.g, device=DEV)
        if s.n == SPOIL: s.th[0, 0] = float('nan')
        s.p = E.named(s.th)
    def keep(s): return dict(th=s.th, older=s.older, birth=s.birth, n=s.n, days=s.days, on=s.on, rows=s.rows)
    def back(s, z): s.th.copy_(z['th']); s.older.copy_(z['older']); s.birth.copy_(z['birth']); s.n, s.days, s.on, s.rows = z['n'], z['days'], z['on'], z['rows']; s.p = E.named(s.th)
    def again(s): s.on = True
