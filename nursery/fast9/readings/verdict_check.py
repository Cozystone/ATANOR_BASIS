"""does the second judgement's clerk say of the first judgement's papers exactly what the first clerk said?   python tmp/verdict_check.py"""
import os; os.environ['CLERK_TEST_TAG'] = 'g3u'; os.environ['CLERK_TEST_RUN'] = 'fast4/runs/gate3u.txt'
import sys, io, contextlib, re; sys.path.insert(0, 'fast9'); from pathlib import Path; import verdict_second as V
def born():
    g = {}
    for x in Path('fast4/runs/gate3u.txt').read_text(encoding='utf-8').splitlines():
        q = x.split('#')[0].split()
        if q and q[0] == 'g3u': g[q[1]] = dict(y.split('=') for y in q[3:])['gifts']
    return g
V.TAG, V.AGES = 'g3u', ((7800, 5521), (8000, 5522)); B = born(); s = io.StringIO()
with contextlib.redirect_stdout(s): V.verdict([V.read(d, u, x, B) for d, (u, x) in zip(('trial/hard4_g3u_u7800_5521', 'trial/hard4_g3u_u8000_5522'), V.AGES)], B)
a, b = '\n'.join(l for l in s.getvalue().replace('## gifts=', '## gifts ').splitlines() if 'higher lines missed' not in l).split(), Path('trial/judge_g3u/verdict.txt').read_text(encoding='utf-8').split(); print('infants', len(B), '| the same words:', a == b, len(a), len(b)); print([l for l in s.getvalue().splitlines() if l.startswith('**')])
