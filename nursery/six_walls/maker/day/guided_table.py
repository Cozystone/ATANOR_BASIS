"""seat maker, 12-30 10:12: the lead's GUIDED ruler (nursery/night/calm/guided.py, read as it stands, nothing of it changed but where the looks come from), laid at the table: three things as the taught eye truly saw them (day/unseen.npz: film pieces nobody met, on the simulated table; alike, wavering, now and then pushed elsewhere), the lamp while it is closed.  Only the looks at which all three are in view, one after the other (what is lost or a place taken for a thing would keep the led hand from doing the same in every cell).
   python guided_table.py SHEET LIVES brain-files..      with the environment of guided.sh ; LOOKS=table (left out) or codes (the lead's own things: must give his numbers)"""
import os, sys, numpy as np; HERE_ = 'WORK/'; PAID = os.environ.get('PAID') == '1'; src = open(HERE_ + ('na_check/guided_paid.py' if PAID else 'nursery/night/calm/guided.py'), encoding='utf-8').read()      # PAID=1 (10:22): na's mended ruler: every life lives both what worked and what did not
def put(a, b, n=1):
    global src; assert src.count(a) == n, (src.count(a), a[:80]); src = src.replace(a, b)
put("w = I.WORLDS['㋐'](n, g, False);", "w = ROOM(n, g, False);", 1 + PAID); put("o = torch.rand(n, 3, generator=G2, device=DEV).argsort(1); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2);", "see, o = w.peek(G2);", 1 + PAID)
a = src.index("def flat(z):"); src = src[:a] + '''
class Codes(H.How):
    def peek(s, G2): o = torch.rand(s.n, 3, generator=G2, device=DEV).argsort(1); return torch.cat([s.shape[s.i[:, None], o], s.colour[s.i[:, None], o]], 2), o
def tables(name='unseen'):
    d = np.load(HERE_ + f'maker/day/{name}.npz'); L, Q = torch.from_numpy(d['look'].astype(np.float32)), torch.from_numpy(d['near'].astype(np.int64)); all3 = torch.stack([(Q == k).any(2) for k in range(3)], 2).all(2); keep = all3.sum(0) >= 24; L, Q, all3 = L[:, keep], Q[:, keep], all3[:, keep]; n_ = all3.sum(0); ix = torch.zeros(L.shape[1], 64, dtype=torch.long)
    for t in range(L.shape[1]): w_ = all3[:, t].nonzero()[:, 0]; ix[t] = w_[torch.arange(64) % len(w_)]
    print(f'tables {L.shape[1]}, looks with all three in view {n_.float().mean():.1f} of 64', flush=True); return L.to(DEV), Q.to(DEV), ix.to(DEV)
class Table(H.How):
    def start(s): super().start(); s.L_, s.Q_, s.ix_ = TABLES; s.tab = s.ri(s.L_.shape[1], s.n); s.u = 0; s.nick = s.r(s.n, 3).argsort(1)      # nick: which of the three is called 0, the one that feeds
    def at(s, u): k = s.ix_[s.tab, u % 64]; return s.L_[k, s.tab], s.nick.gather(1, s.Q_[k, s.tab])
    def sense(s): L, s.o = s.at(s.u); super().sense(); s.look = L
    def step(s, a): out = super().step(a); s.u += 1; return out
    def peek(s, G2): return s.at(s.u)
ROOM = Codes if os.environ.get('LOOKS') == 'codes' else Table; TABLES = tables()
''' + src[a:]
exec(compile(src, 'guided_table', 'exec'), globals())

# and beside it the same brains left to themselves at the table that asks how (exam_how.py), in the ENGINE THEY WERE TAUGHT IN (10:14: my first reading of them, bench/two_in/w2_how1.txt, laid them in the older engine, which drops five of their parts: bank.mind, bank.mear, bank.old, pair.pace, pair.trust; not a reading of these brains)
if os.environ.get('FREE', '1') == '1':
    import time; t0 = time.time(); NS = {'__name__': 'x'}; exec(compile(open(HERE_ + 'maker/day/exam_how.py', encoding='utf-8').read(), 'exam_how', 'exec'), NS); NS['OP'] = gift.OP; NB = ['4286', '4283', '4284', '4285']; files = [x for x in ARG[2:] if not x.startswith('-')]
    P_ = {'as born': NS['stack'](NS['BIRTHS']), **{'/'.join(x.split('/')[-2:]): NS['stack']([x]) for x in files if 'one5_' not in x}}
    for p in P_.values(): p['bank.trust'][:, 0] = math.log(.3)
    for letter, nm in (('빛', 'clean codes, lamp'), ('켬', 'TRUE LOOKS, lamp')):
        print('--- left to themselves,', nm, flush=True); NS['ask_']('hand: finds', NS['how'](None, letter=letter, hand='finds', n=600)[0])
        for who, p in P_.items(): [NS['ask_'](f'{who} {b}', d) for b, d in zip(NB, NS['how'](p, letter=letter, n=256))]
        print(f'   {time.time() - t0:.0f} s', flush=True)
