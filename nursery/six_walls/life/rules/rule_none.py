"""How a home's child learns (home3.py, home4.py, RULE=rule_none): not at all, the links stand still.  The empty socket of day and night.  Seat life, 12-30 07:15.
WATCH=file   every look as it is told to a rule (56 numbers), written there whenever the life is saved
ACTS='120 call red;300 feed blue;..'   what somebody does at the door at that look of this run (for same_look.py: the same people, the same looks)"""
import os, sys, torch, anyroom as Y; E, DEV = Y.E, Y.DEV
class Learner:
    @torch.no_grad()
    def __init__(s, file, step, lam): s.th = E.load([file]); s.older, s.birth, s.n, s.days, s.on, s.seed, s.t = s.th.clone(), s.th.clone(), 0, 0, True, 0, 0; s.g = torch.Generator(device=DEV); s.p = E.named(s.th); s.rows = []; s.acts = [x.split() for x in os.environ.get('ACTS', '').split(';') if x.strip()]
    def lived(s, x):
        s.t += 1; os.environ.get('WATCH') and s.rows.append(x.cpu().clone())
        for a in s.acts:
            if int(a[0]) == s.t: sys.modules['__main__'].ASK.append({'who': 'claude', 'act': a[1], 'thing': a[2] if len(a) > 2 else None, 'on': a[3] == '1' if len(a) > 3 else None})
    def learn(s): pass
    def again(s): s.on = True
    def keep(s): os.environ.get('WATCH') and torch.save(torch.cat(s.rows) if s.rows else None, os.environ['WATCH']); return dict(th=s.th, older=s.older, birth=s.birth, n=s.n, days=s.days, on=s.on)
    def back(s, z): s.th.copy_(z['th']); s.older.copy_(z['older']); s.birth.copy_(z['birth']); s.n, s.days, s.on = z['n'], z['days'], z['on']; s.p = E.named(s.th)
