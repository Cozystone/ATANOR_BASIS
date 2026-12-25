"""room D's two harder lines (D3: all three places solved; F: right the first time the good look stands at a crossed place although the act leading there was pressed before and the look has paid before), age by age.   python tmp/handF.py fastN LIVES SEED TAG BIRTHS(comma) GIFTS AGES(comma)"""
import sys; V, n, seed, tag, bs, op, ages = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5].split(','), int(sys.argv[6]), sys.argv[7].split(','); sys.argv = ['x', str(n), str(seed), '0', 'none']; sys.path.insert(0, V)
import torch
from engine import *
import lines as LNS
for u in ages:
    r = [LNS.room_D2(load([f'out/snap/{tag}_ADGHKNPR_{b}_u{u}.pt']), n, seed, op, 1.) for b in bs]
    th = named(load([f'out/snap/{tag}_ADGHKNPR_{b}_u{u}.pt' for b in bs])); hp = th['hand.pace'].sigmoid()
    print(f'{tag} u{u}', 'right', ' '.join('%.3f' % x[0] for x in r), '| D3', ' '.join('%.2f' % x[1] for x in r), '| F', ' '.join('%.2f' % x[2] for x in r), '| one try moves the belief by', ' '.join('%.2f' % float(x) for x in hp[:, 0]), 'and it holds a second', ' '.join('%.3f' % float(x) for x in hp[:, 1]), flush=True)
