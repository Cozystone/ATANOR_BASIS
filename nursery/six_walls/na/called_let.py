"""Does a child that lets go still come when it is called, back from an outing?  (12-30 05:10, seat na; the lead's question 2.)  The life seat's own exam (life_home/called2.py, the same memory, belly and moment of the home child, taken by maker/take.py), with other hearing instead of other links.
   GIFTDIR=pair_live PAIRS=1 SHEETS=16 CPU=1 python called_let.py LIVES WARM SEED [let_DICE.pt]        from nursery"""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['../na_check']; import gift
SRC = open('../life_home/called2.py', encoding='utf-8').read(); N, WARM, SEED = ARG[:3]; LETF = os.path.abspath(ARG[3]) if len(ARG) > 3 else None; OUT = 'yN8G' + '①③⑤Ⓐ'
def R(s, a, b): assert s.count(a) >= 1, a; return s.replace(a, b)
def go(op, arms, let):
    s = SRC.replace("sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); HERE = os.path.dirname(os.path.abspath(__file__))", f"'hearing', '-', {N}, {WARM}, {SEED}; HERE = '../life_home'"); assert "'hearing'" in s
    s = R(s, "OP = 1901858568", f"import roomLot; OP = {op}"); i = s.index("B = torch.load(f'{HERE}/{TAG}/d{PART}.pt'"); j = s.index("; n = M * N;", i); s = s[:i] + f"arms = {arms!r}; M = len(arms); P = {{k: v[:1].float().repeat(M, *[1] * (v.dim() - 1)) for k, v in P0.items()}}; LET = {let!r}; P.update({{'pair.let': torch.tensor(LET)}} if LET else {{}})" + s[j:]
    s = R(s, "enumerate('8GyN')", f"enumerate({OUT!r})"); s = R(s, "sum(o[m] for o in outs) / 4", f"sum(o[m] for o in outs) / {len(OUT)}"); s = R(s, "(rooms 8 G y N)", f"(rooms {' '.join(OUT)}; the last four are pair rooms)"); exec(compile(s, 'called2', 'exec'), {'__name__': 'called2', '__file__': '../life_home/called2.py'})
if os.environ.get('PAIRS') == '0': go(1901858568, ['the old self alone'], None)      # a run of its own: with the board built in, the old listening cannot be asked
else:
    go(gift.OP, ['with the board', 'board, lets go 6/6'], [[0., 6.], [6., 6.]])
    if LETF:
        import torch; z = torch.load(LETF); k = [i for i, f in enumerate(z['files']) if '4286_u300' in f][0]; ks = [x for x in z if x != 'files']; go(gift.OP, ['board, lets go, ' + x for x in ks], [z[x][k].tolist() for x in ks])
