import ast, os
f = 'half_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("        s2 = mix(im, s3, s2)\n", "        if FIRST: l3, s3 = beat(look, store_, O_, REST, s3); lg = np.where(im[:, None], l3, lg)      # first she calls it to mind, then she looks again and acts\n        s2 = mix(im, s3, s2)\n")
r("IMGN, IMGM =", "FIRST = E('FIRST', '1') == '1'; REST = np.zeros((n, 17), f32); REST[:, 11] = REST[:, 15] = 1.; IMGN, IMGM =")
r("Nothing is held for her: if she goes there later, her own brain's memory did it", "Then she looks again and acts (FIRST=1).  Nothing is held for her: if she goes there later, her own brain's memory did it")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
