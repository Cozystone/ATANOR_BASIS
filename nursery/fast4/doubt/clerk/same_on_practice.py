"""do verdict.py and the guarded proposal say the same for real readings?  (the sixteen practice infants, u600, sheet 7, 2000 lives; Nasked is not in that older file, Nasks is put in its place, as verdict.py itself does)"""
import os, json, shutil, sys; os.environ['CLERK_TEST_TAG'] = 'tp'
import verdict_copy as V, verdict_guarded as VG
src, d = '../../../trial/hard4_tp_u600_7', 'syn/practice'; shutil.rmtree(d, ignore_errors=True); shutil.copytree(src, d); r = json.load(open(d + '/lines.json'))
for x in r: x.setdefault('Nasked', x['Nasks'])
json.dump(r, open(d + '/lines.json', 'w')); VG.LIVES = 2000; h = open(d + '/rooms.txt', encoding='utf-8').readline(); B = dict(x.split(':') for x in h.split('births')[1].split()); a, b = V.read(d), VG.read(d, 600, 7, B); n = diff = 0
for i in B:
    for k in VG.KEYS: n += 1; same = a[i][k][0] == b[i][k][0] and a[i][k][1] == b[i][k][1]; diff += not same; same or print(i, k, a[i][k], b[i][k])
print(n, 'cells,', diff, 'different; within two chance errors of a line:', sum(b[i][k][2] == '~' for i in B for k in VG.KEYS), '; digits cannot tell:', [(i, k, b[i][k][0]) for i in B for k in VG.KEYS if b[i][k][2] == 'R']); print('keys the same:', all(set(a[i]) == set(VG.KEYS) for i in B))
