"""(seat 기억, 12-30 06:52) life's called2.py for a flock of several births.  The child's own memory (life_now.pt) was written by 4286 and says nothing to its sisters ; so here every birth first lives OLD looks at a home of its own, N lives, from a newborn memory, with its links as they were at birth: the hand's touches name themselves, and one move of food in four is called out truly.  Then every copy of that birth, and the birth itself, gets those same memories, homes and bellies, and the same visitor comes as in called2.py.  Only the links differ.
BIRTHS=4283,4284,.. ; the copies of the file are dealt to them in order.  ONLY=0,3: only these copies.  Environment of the gift as they were lived with.   python called_births.py FOLDER PART LIVES WARM SEED OLD"""
import os, sys; S = 'WORK'; sys.path.insert(0, S + '/na_check'); import gift
OLD = int(sys.argv.pop()); BIRTHS = os.environ['BIRTHS'].split(','); t = open(S + '/life_home/called2.py', encoding='utf-8').read(); os.environ['CPU'] = '1'
def put(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:80]); t = t.replace(a, b)
put('OP = 1901858568;', 'OP = gift.OP;'); put("HERE = os.path.dirname(os.path.abspath(__file__));", "HERE = '" + S + "/life_home';")
put("P0 = J.load([Z['brain']]);", "P0 = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTHS]); P0['bank.trust'][:, 0] = __import__('math').log(.3); NB_ = len(BIRTHS);")
a = t.index("arms = ['as it is'] +"); b = t.index("n = M * N;"); t = t[:a] + """A_ = list(torch.load(f'{HERE}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); rows = [(b, None) for b in range(NB_)] + [(m * NB_ // len(B), m) for m in range(len(B)) if not os.environ.get('ONLY') or str(m) in os.environ['ONLY'].split(',')]; rows.sort(key=lambda r: (r[0], -1 if r[1] is None else r[1])); WHO = [r[0] for r in rows]; arms = [f'{BIRTHS[b]} ' + ('as born' if m is None else A_[m].split('grow')[-1]) for b, m in rows]; M = len(arms); P = {k: torch.stack([(B[m][k] if m is not None and k in B[m] else P0[k][b]).float() for b, m in rows]) for k in P0}; """ + t[b:]
put("s.st = tuple(x.repeat(M, N, *[1] * (x.dim() - 2)) for x in Z['st'])", "s.st = J.fresh(M, N, opts=OP)")
put("        if not OWN: return\n", """        for m, b in enumerate(WHO):
            c, h = slice(m * N, m * N + N), slice(b * N, b * N + N); bw = BORN[0]; s.w.role[c], s.w.o[c], s.w.mean[c], s.w.heard[c], s.w.store[c], s.felt[c] = bw.role[h], bw.o[h], bw.mean[h], bw.heard[h], bw.store[h], BORN[2][h]
            for x, y in zip(s.st, BORN[1]): x[m] = y[b]
        return
""")
put("l = Lives(); S = torch.zeros(3, M)\n", """def grow_up():      # the births at their homes
    k = NB_ * N; e4 = lambda x: x.view(NB_, N, *x.shape[1:]).float(); w = I.WORLDS['^'](k, torch.Generator().manual_seed(SEED + 3), True); w.floor, w.harm, w.NAP, w.TELL = .2, 1., 0, .25; st, felt = J.fresh(NB_, N, opts=OP), torch.zeros(k, 17); g = torch.Generator().manual_seed(SEED + 4); S_ = torch.zeros(3, NB_)
    for t in range(OLD):
        w.sense(); lk = w.look.clone(); f = w.role.argmin(1); lg, _, _, st = J.beat(P0, e4(lk), e4(w.store), e4(w.lamp), e4(w.sound), e4(felt), st, OP); a = torch.multinomial(lg.reshape(k, 4).softmax(1), 1, generator=g)[:, 0]; r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour, torch.ones(k)); by_ = lambda x: x.float().view(NB_, N).mean(1); S_ += torch.stack([by_(I.whole(w.store)), by_(w.met == f), by_(w.met < 0)]) / OLD
    print('the births at their homes,', OLD, 'looks: belly, on what feeds, rests', ' / '.join(' '.join('%.2f' % float(v) for v in S_[:, b]) for b in range(NB_)), '| names heard', w.heard.float().mean(0).tolist(), f'| {time.time() - t0:.0f} s', flush=True); return w, st, felt
BORN = grow_up(); l = Lives(); S = torch.zeros(3, M)
""")
put("'all with the memory of the child'", "'each with the memory its birth wrote in ' + str(OLD) + ' looks'")
exec(compile(t, 'called_births', 'exec'), dict(__name__='__main__', __file__=S + '/life_home/called2.py', gift=gift, OLD=OLD, BIRTHS=BIRTHS))
