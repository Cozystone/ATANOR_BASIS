"""both13.py (ga, 12-30 09:16; asked by seat life 09:01, his third exchange, in ga's harness: ear_break13_0850.py, numpy, frozen brain).
Two brains stand beside each other, the one as born and the one with the links of its day.  Both see, hear and feel everything the body does and each keeps a memory of its own.  One is the body, the other the shadow.
   ... lived            the body is the lived one (without: as born)
   ... bothY            at looks at which the food stands under a glass the hand's four leanings and the name are the SHADOW's ; what the ear adds, whether she speaks, everything else stays the body's          handY | nameY   one of the two       openY   both, but at the looks at which the food lies OPEN
   LINKS2=FILE#K        the lived links       SELF=1: the shadow has the body's own links: every row must then be the same as its own to the last digit
   python both13.py LIVES LOOKS SEED      BRAIN=4283"""
import os; S = 'WORK/'; os.environ.pop('LINKS', None); os.environ.setdefault('WAYS', '|'.join('recall ear one news2' + w for w in ('', ' lived', ' bothY', ' handY', ' nameY', ' openY', ' lived bothY', ' lived openY'))); txt = open(S + 'ga_wall3/ear_break13_0850.py', encoding='utf-8').read(); cut = "compile(src, 'ear_break', 'exec'); exec("; assert txt.count(cut) == 1; exec(txt.split(cut)[0])
rep("F0 = fresh(n)\nfor t in range(T):", """F0 = fresh(n); LIVED, BOTHY, HANDY, NAMEY, OPENY = (has(k) for k in ('lived', 'bothY', 'handY', 'nameY', 'openY')); PA = dict(port['P']); f_, k_9 = E('LINKS2').split('#'); dl = ptnp.load(f_)[int(k_9)]; PB9 = dict(PA) if E('SELF') == '1' else {**PA, **{k: np.asarray(dl[k], f32) for k in PA if k in dl}}; OA, OB = (np.repeat(sg(q['bank.ear']), port['CB'], axis=1) for q in (PA, PB9)); MEM = [st, st]; print('links that differ', sum(np.abs(PA[k] - PB9[k]).max() > 0 for k in PA), 'of', len(PA))
def two(*x):
    out = []
    for z, (p_, o_) in enumerate(((PA, OA), (PB9, OB))): port['P'], port['OPEN'] = p_, o_; l_, MEM[z] = beat(*x, MEM[z]); out.append(l_)
    port['P'], port['OPEN'] = PA, OA; w_ = lambda a, b: np.where(LIVED.reshape(-1, *[1] * (a.ndim - 1)), b, a).astype(a.dtype); return w_(out[0], out[1]), tuple(w_(a, b) for a, b in zip(*MEM)), w_(out[1], out[0])
for t in range(T):""")
rep("lg, st = beat(look, np.where(OFEEL, store[nxt], store).astype(f32), sn_, np.where(OFEEL[:, None], felt[nxt], felt).astype(f32), st);", "lg, st, lgS = two(look, np.where(OFEEL, store[nxt], store).astype(f32), sn_, np.where(OFEEL[:, None], felt[nxt], felt).astype(f32));")
rep("lg[:, :3] += (gh * lb).sum(1)[:, None] * hk;", "cv9 = under[i, food]; nh9 = cv9 & (BOTHY | HANDY) | ~cv9 & OPENY; nn9 = cv9 & (BOTHY | NAMEY) | ~cv9 & OPENY; ln9 = np.where(nn9[:, None], lgS, lg)[:, :3] + (gh * lb).sum(1)[:, None] * hk; lg = np.where(nh9[:, None], lgS, lg); lg[:, :3] += (gh * lb).sum(1)[:, None] * hk;")
rep("j = np.where(BRNLS & (a < 3), np.minimum(a, 2), lg[:, :3].argmax(1));", "j = ln9.argmax(1);")
rep("v = (rs.rand(n) < p)", "v = (np.tile(rs.rand(N), M) < p)"); rep(".15 * rs.randn(n, 8) / 1.4", ".15 * np.tile(rs.randn(N, 8), (M, 1)) / 1.4"); rep("x = VA[k_, rs.randint(0, 9, n)]", "x = VA[k_, np.tile(rs.randint(0, 9, N), M)]")
src += """
w9 = {k: W2[m_] for m_, k in enumerate(WAYS)}; B9 = WAYS[0]; lo, hi = w9[B9], w9[B9 + ' lived']; print('SHARE', f'born {lo.mean():.4f} lived {hi.mean():.4f} rise {(hi - lo).mean():+.4f} (+-{(hi - lo).std() / N ** .5:.4f})', '|', ' | '.join(f"{k[len(B9):]} {w9[k].mean():.4f}: {(w9[k] - lo).mean() / (hi - lo).mean():.2f} of the rise" for k in WAYS if k not in (B9, B9 + ' lived')))
"""
compile(src, 'both13', 'exec'); exec(compile(src, 'both13', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
