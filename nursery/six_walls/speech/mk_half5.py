import ast
s = open('half2_np_run4.py', encoding='utf-8').read()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:60]); s = s.replace(a, b)
r("WAYS   whole: her brain", "           (12-30 09:36, asked for by the memory seat) at the end also: how she spends her looks in the second half of life, hungry (belly under .7: a meal fits) or not, with the food in view or not:\n           rests | eats | grabs a thing that has not yet given her nothing since the food last moved | grabs one that has (a repeat)\nWAYS   whole: her brain")
r("PARTS = 6; Q_ = T // PARTS;", "HOW, dud = np.zeros((2, 2, 4, M)), np.zeros((n, KT), bool); PARTS = 6; Q_ = T // PARTS;")
r("    fg = firstgrab & isin & (got >= 0); R['see'] += by(fg)", """    if t >= T // 2: hu9 = store - dv + BELLY < .7; kind9 = np.select([a == 3, fed, dud[i, np.maximum(got, 0)]], [0, 1, 3], 2); np.add.at(HOW, (hu9.astype(int), isin.astype(int), kind9, i // N), 1)
    dud[i[got >= 0], got[got >= 0]] = ~fed[got >= 0]
    fg = firstgrab & isin & (got >= 0); R['see'] += by(fg)""")
r("    waited = np.where(ch, sn9 < 99, waited)", "    dud &= ~moved[:, None]; waited = np.where(ch, sn9 < 99, waited)")
r("if E('NOEXAM') == '1': json.dump(dict(ways=WAYS,", """for m_, k in enumerate(WAYS):
    H9 = HOW[..., m_]; print(f"  how she spends her looks, {k}: " + ' | '.join(f"{'hungry' if u else 'full'}, food {'there' if w else 'not there'} ({100 * H9[u, w].sum() / H9.sum():.0f} of 100 looks): rests {H9[u, w, 0] / max(H9[u, w].sum(), 1):.2f} eats {H9[u, w, 1] / max(H9[u, w].sum(), 1):.2f} other {H9[u, w, 2] / max(H9[u, w].sum(), 1):.2f} again an empty one {H9[u, w, 3] / max(H9[u, w].sum(), 1):.2f}" for u, w in ((1, 1), (1, 0), (0, 1), (0, 0))), flush=True)
if E('NOEXAM') == '1': json.dump(dict(how=HOW.tolist(), ways=WAYS,""")
r("json.dump(dict(ways=WAYS, res=res.tolist(),", "json.dump(dict(how=HOW.tolist(), ways=WAYS, res=res.tolist(),")
ast.parse(s); open('half2_np_run5.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok')
