import ast, os
f = 'half2_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
r("fi = np.concatenate([pic, E4[p_], np.repeat(E4[IMGA][None], n, 0), 3 * gx[:, None]], 1)", "fi = np.concatenate([pic, np.repeat(EVEN[None], n, 0) if IMGE == 'even' else E4[p_], np.repeat(E4[IMGA][None], n, 0), 3 * gx[:, None]], 1)")
r("SEENLAMP = E('SEENLAMP', '0') == '1';", "SEENLAMP = E('SEENLAMP', '0') == '1'; EVEN = np.array([1 / 3, 1 / 3, 1 / 3, 0], f32);")
r("if IMGE == 'any' else np.full(n, int(IMGE))", "if IMGE in ('any', 'even') else np.full(n, int(IMGE))")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
