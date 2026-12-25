"""the 462 edge cases of edges.py once more, read by the guarded proposal"""
import os; os.environ['CLERK_TEST_TAG'] = 'syn'
import edges as G, verdict_guarded as VG
B = {b: '18614529' for b in G.nums}; z1, z2 = VG.read(G.d1, 7800, 5521, B), VG.read(G.d2, 8000, 5522, B); wrong, told = [], 0
for b, (name, _, exp, key) in G.nums.items():
    missed = {k for z in (z1, z2) for k in VG.KEYS if not z[b][k][1]}; got = 'miss' if missed else 'pass'; r = any(z[b][key][2] == 'R' for z in (z1, z2)); told += r
    if got != exp or not missed <= {key}: wrong.append((name, exp, got, 'marked R' if r else 'NOT MARKED'))
print('guarded, files with', G.DG if hasattr(G, 'DG') else '?', 'digits:', len(G.nums), 'cases,', len(wrong), 'not as published,', told, 'marked R (digits cannot tell)'); [print('  ', *w, sep=' | ') for w in wrong]
