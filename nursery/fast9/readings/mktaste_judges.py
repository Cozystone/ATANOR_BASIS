"""the slow judges hear the same taste (gift 4194304): every world says after a step what the act did to the body (savour), and the net is given that instead of the change of worth"""
from pathlib import Path
def ch(f, pairs):
    p = Path(f); t = p.read_text(encoding='utf-8')
    for x in pairs: a, b, n = (*x, 1)[:3]; assert t.count(a) == n, (f, t.count(a), a[:110]); t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n'); print(f, 'changed in', len(pairs), 'places')
ch('infant2.py', [("dv = torch.where(dv < 0, dv * s.harm, dv); right = e == s.best;", "dv = torch.where(dv < 0, dv * s.harm, dv); s.savour = dv * s.alive; right = e == s.best;")])
ch('tmp/g3sec/judge/slow5.py', [("dv, bite = w.pays(a, e, d); w0 = whole(w.store)", "dv, bite = w.pays(a, e, d); w.savour = dv / d * al; w0 = whole(w.store)"), ("felt = Pl.felt_of(look, e, a, r, al)", "felt = Pl.felt_of(look, e, a, w.savour if opts & getattr(Pl, 'TASTE', 0) else r, al)")])
ch('fast9/plain_5.py', [("felt = felt_of(look, e, a, r, al)", "felt = felt_of(look, e, a, w.savour if opts & TASTE else r, al)")])
ch('fast9/alone.py', [("felt = J.felt_of(look, e, a, r, al)", "felt = J.felt_of(look, e, a, w.savour if opts & J.TASTE else r, al)")])
