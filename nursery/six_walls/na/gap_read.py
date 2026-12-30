"""gap_read.py (12-30 11:50, seat na, written before the numbers of gap_home were there): several dice of gap_home.py put together, brain by brain.   python -X utf8 gap_read.py FILE.pt [FILE.pt ..]     (the same brains in every file)
   LINE of hill one (my third line, not moved): after 24 looks with the hand led by lot >= .20 and at least half of what it is right after the rounds.    WRITTEN: with the sixteen sheets exchanged between the twins the count turns round:
   'where' = (own - exchanged) / (2 own): 1 it lies there and nowhere else, 0 it does not lie there."""
import sys, numpy as np, torch
Z = [torch.load(f, map_location='cpu', weights_only=False) for f in sys.argv[1:]]; BR = Z[0]['brains']; assert all(z['brains'] == BR for z in Z); print(' + '.join(f"{z['order']} dice {z['seed']}" for z in Z), '| twins a brain', sum(z['said']['before'].shape[1] for z in Z))
D = lambda k, b: np.concatenate([z['said'][k][b].double().numpy() for z in Z]); m = lambda k, b: D(k, b).mean(); e = lambda k, b: D(k, b).std() / len(D(k, b)) ** .5; WAYS = ('lot', 'eats', 'eats, 1 in 8 else', 'own'); PARTS = ('the thought', 'two old sheets', 'sixteen sheets')
nm = lambda b: 'birth ' + BR[b] if '#' not in BR[b] else BR[b].split('/')[-1].replace('.pt', '').replace('#', ' ').split(' ')[0] + ' ' + BR[b].split('@')[1]
print('brain          | before, after 1 4 8 rounds   || then nothing covered for 24 48 96 looks: by lot (+-) | eats only | eats, one in eight else | her own hand || new food | LINE | where it lies after 24 by lot: thought, two old, sixteen')
for b in range(len(BR)):
    at, l = m('round 8', b), m(('lot', 24), b); ok = l >= .20 and l >= .5 * at; w = [(l - m(('lot', 24, p), b)) / (2 * l) for p in PARTS] if abs(l) >= 3 * e(('lot', 24), b) and abs(l) > .06 else None
    print(f"{nm(b):15s}| " + ' '.join(f'{m(k, b):+.2f}' for k in ('before', 'round 1', 'round 4', 'round 8')) + ' || ' + ' | '.join(' '.join(f'{m((h, t), b):+.2f}' for t in (24, 48, 96)) + (f" (+-{e(('lot', 24), b):.2f})" if h == 'lot' else '') for h in WAYS) + f" || {m('new food', b):+.2f} | {'YES' if ok else 'no '} | " + (' '.join(f'{x:+.1f}' for x in w) if w else 'too small to say'))
