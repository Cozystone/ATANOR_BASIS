"""fast9: the childhood setting `small` (small fruit, no use: tight2, 12-25 16:13) gives its place to `steady` = the share of a birth's lives in the room of ripening food whose looks come once a second, evenly."""
from pathlib import Path
R = Path('fast9')
def ch(f, pairs):
    p = R / f; t = p.read_text(encoding='utf-8')
    for x in pairs: a, b, n = (*x, 1)[:3]; assert t.count(a) == n, (f, t.count(a), a[:110]); t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n'); print(f, 'changed in', len(pairs), 'places')
c = (R / 'life.cu').read_text(encoding='utf-8'); i = c.index('      // small fruit (setting small'); j = c.index('\n', i); old = c[i:j]
ch('life.cu', [
 (' int ti = form[1] >> 25 & 15; if (ti && g.f() < .125f * ti) mealw = fminf(.4f, .028f * m); }', ' }'), (old, ''),
 ('(uneven[m] >= 1 || g.f() < uneven[m])); bool steady', '(uneven[m] >= 1 || g.f() < uneven[m])); { int st = form[m * 4 + 1] >> 25 & 15; if (thin && gap == 0 && kd == RN && st && g.f() < .125f * st) thin = false; }      // setting steady (childhood only, 12-25 16:30): in this share of the lives in the room of ripening food the looks come once a second, evenly\n  bool steady')])
ch('rear.py', [('dict(small=0, gifts=0', 'dict(steady=0, gifts=0'), ("round(8 * float(j['small'])) << 25", "round(8 * float(j['steady'])) << 25"), ("('gifts', 'small', 'own'", "('gifts', 'steady', 'own'")])
