"""The moving test, priced before the line is written (12-30 09:32, seat na).  Hands without a brain that have HER senses: a covered thing looks as ever, only a hand that slides off tells (price_move.py's hands see the glass).  numpy, the laws as in life_home/rooms/home_move.py.
   n k: it is named k times, whoever comes is busy BUSY looks after each ; p k: k pushes one after the other ; q k: k looks without a push and without a word ; two acts in a row.  She may speak and push in the same look.
   knows    knows the law of the house, not whether the glass still stands
   insists  says its name and pushes, always        peace  keeps away W looks, then feels again
   round    insists 5 looks, keeps away 8, insists, keeps away 12, .. the same at every glass (needs no memory of the house)
   memory   as round, but begins with what opened the last one (insisting, or the length of peace that was enough)
   each in houses that keep their law, and in the same houses with the law dealt anew at every glass: the difference is what it is worth to know the house
   python price_blind.py LIVES"""
import sys, re, numpy as np; N, GL = int(sys.argv[1]), 24; BUSY, LONG = 4, 60; ACT = dict(n=0, p=1, q=2)
def law(t): a = [(ACT[x], int(c)) for x, c in re.findall(r'([npq])(\d+)', t)]; return a + [(-1, 0)] * (2 - len(a))
def stands(laws, how, g):      # laws: list ; one life: GL glasses ; -> how long each stood after her hand first slid off it
    out = np.zeros(GL); mem = None
    for j in range(GL):
        L = laws[j]; stage = did = 0; busy = 0; peace = 0; run = 0; t = 0; done = False; plan = []; opened_by = None; k = 0
        def blocks():
            if how == 'knows':
                while True:
                    for a, c in L:
                        if a < 0: continue
                        yield ('in', 2 * BUSY + 2 if a == 0 and c > 1 else c) if a < 2 else ('out', c)
            elif how == 'insists':
                while True: yield ('in', 1)
            elif how.startswith('peace'):
                while True: yield ('out', int(how[5:]))
            else:
                if how == 'memory' and mem is not None: yield mem
                w = 8
                while True: yield ('in', 5); yield ('out', w); w = 12 if w == 8 else 8
        it = blocks(); kind, left = next(it); feel = False
        while t < LONG:      # the glass stands ; at every look: insist (word and push) or keep away ; at the end of a stay away one push feels whether it is open
            say = push = kind == 'in' or feel; say = say and kind == 'in' and not (how == 'knows' and L[stage][0] == 2); t += 1; busy = max(busy - 1, 0); a, c = L[stage]; last = L[1][0] < 0 or stage == 1
            come = say and any(x[0] == 0 for x in L) and busy == 0
            if come: busy = BUSY
            if come and a == 0:
                did += 1
                if did >= c:
                    if last: opened_by = ('in', 5); break
                    stage, did, run, peace = 1, 0, 0, 0; a, c = L[1]; last = True
            if push: run += 1; peace = 0
            elif say: peace = 0; run = 0
            else: run = 0; peace += 1
            if a == 1 and push and run >= c or a == 2 and peace >= c:
                if last: opened_by = ('in', 5) if a == 1 else ('out', c); t += 0 if a == 1 else max(0, (left - 1 if kind == 'out' else 0)); break      # it is open ; whoever keeps away finds out at the end of his stay
                stage, did, run, peace = 1, 0, 0, 0
            if feel: feel = False; kind, left = next(it); continue
            left -= 1
            if left <= 0: feel = kind == 'out'; (kind, left) = (kind, 0) if feel else next(it)
        out[j] = min(t, LONG)
        if opened_by is not None and how == 'memory': mem = ('in', 5) if kind == 'in' or opened_by[0] == 'in' else ('out', opened_by[1])
    return out
def many(house, how, mixed, seed=3):      # house: a list of laws ; every life lives in one of them ; mixed: at every glass another of the list
    g = np.random.default_rng(seed); return np.stack([stands([law(house[g.integers(len(house))] if mixed else house[i % len(house)]) for _ in range(GL)], how, g) for i in range(N)])
if __name__ == '__main__':
    ONE = ['n1', 'p3', 'q8']; ALL1 = ['n1', 'n2'] + [f'p{i}' for i in range(2, 6)] + [f'q{i}' for i in range(4, 13)]; TWO = [a + b for a in ('n1', 'n2', 'p2', 'p4', 'q4', 'q8') for b in ('n1', 'p3', 'q4', 'q8') if a[0] != b[0]]; HOW = ['knows', 'insists', 'peace8', 'peace12', 'round', 'memory']
    print('how long a glass stands after the hand first slid off it (looks ; glasses 7-24 of a house) | ' + ' | '.join(HOW) + ' || memory in mixed houses | what knowing the house is worth to it')
    for nm, H in [('n1', ['n1']), ('p3', ['p3']), ('q8', ['q8']), ('n2', ['n2']), ('p5', ['p5']), ('q4', ['q4']), ('q12', ['q12']), ('p2q4', ['p2q4']), ('q8n1', ['q8n1']), ('the three open', ONE), ('all of one act', ALL1), ('of two acts', TWO)]:
        r = [many(H, h, False)[:, 6:].mean() for h in HOW]; f = [many(H, h, False)[:, 0].mean() for h in ('memory',)]; m = many(H, 'memory', True)[:, 6:].mean(); print(f'{nm:15s} | ' + ' | '.join('%5.1f' % x for x in r) + f' || {m:5.1f} | {m - r[-1]:+.1f}   (first glass {f[0]:.1f})', flush=True)
