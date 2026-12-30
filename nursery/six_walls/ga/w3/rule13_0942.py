"""rule13.py (ga, 12-30 09:58; the judge's and the lead's question, 09:46): CAN WHAT THE DAY TAUGHT BE SAID IN ONE SENTENCE?   both13.py unchanged (the body as born ; at looks at which the food stands under a glass the hand's leanings AND the name are lent), but the lender is a sentence and not a brain:
   ... two      'two are empty, so the third'         when both others have been touched since the last meal and gave nothing: she wants the one that is left ; before that her own leanings
   ... stop     'where the hand was stopped, there it is'    since the hand slid off a thing: she wants that thing, until it has been touched open
   ... true     she always wants what lies under the glass
   ... p1 p2 p5 the sentence speaks only at one look in ten, in five, in two (a draw of its own)
   ... lived, bothY   as in both13: the lived brain itself ; the lived brain lending
   a wish lent: that thing's leaning is put 4 above her strongest (she goes there 95 in 100)
   TABLE   at the covered looks of the born body: how often the born and the lived brain (its shadow, same looks) want most what lies under the glass, by what has happened since the last meal: has the hand been stopped there, how many of the others were touched and empty
   python rule13.py LIVES LOOKS SEED      BRAIN LINKS2 as in both13"""
import os; S = 'WORK/'; B9_ = 'recall ear one news2'; os.environ.setdefault('WAYS', '|'.join(B9_ + w for w in ('', ' lived', ' bothY', ' two', ' two p2', ' two p5', ' stop', ' stop p1', ' stop p2', ' stop p5', ' true'))); tb = open(S + 'ga_wall3/both13_0922.py', encoding='utf-8').read(); cutb = "compile(src, 'both13', 'exec'); exec("; assert tb.count(cutb) == 1; exec(tb.split(cutb)[0])
rep("MEM = [st, st];", "MEM = [st, st]; TWO9, STOP9, TRUE9 = (has(k) for k in ('two', 'stop', 'true')); RULES = TWO9 | STOP9 | TRUE9; BOTHY = BOTHY | RULES; tried9 = np.zeros((n, 3), bool); stop9 = np.full(n, -1); LEN9 = np.zeros((M, 3)); PP9 = np.where(has('p1'), .1, np.where(has('p2'), .2, np.where(has('p5'), .5, 1.))); R9 = np.random.RandomState(SEED + 905); TAB = np.zeros((M, 2, 3, 3));")
rep("cv9 = under[i, food]; nh9 =", "cv9 = under[i, food]; tg9 = np.where(TRUE9, food, np.where(STOP9, stop9, np.where(TWO9 & (tried9.sum(1) == 2), (~tried9).argmax(1), -1))); on9 = RULES & cv9 & (tg9 >= 0) & (np.tile(R9.rand(N), M) < PP9); lgR = lg.copy(); pz_ = (o == tg9[:, None]).argmax(1); lgR[i[on9], pz_[on9]] = lg.max(1)[on9] + 4; ws9 = [o[i, x_[:, :3].argmax(1)] == food for x_ in (lg, lgS)]; lgS = np.where(RULES[:, None], lgR, lgS); nh9 =")
rep("    for k, x in dict(belly=whole(store)", """    ate9 = dv > 0; bad9 = (met >= 0) & ~ate9; sl9 = (a < 3) & (e == 3)
    if t >= T // 3:
        s1, s2 = (stop9 == food).astype(int), np.minimum((tried9 & (np.arange(3) != food[:, None])).sum(1), 2)
        for m_ in range(M):
            z = np.zeros(n, bool); z[m_ * N:m_ * N + N] = True; LEN9[m_] += [cv9[z].sum(), on9[z].sum(), (on9 & (tg9 == food))[z].sum()]; z &= cv9
            if m_ < 2: np.add.at(TAB[m_], (s1[z], s2[z]), np.stack([np.ones(z.sum()), ws9[0][z], ws9[1][z]], 1))
    tried9[i[bad9], met[bad9]] = True; full9 = tried9.all(1); tried9[full9] = False; tried9[i[full9 & bad9], met[full9 & bad9]] = True; tried9[ate9] = False; stop9 = np.where(ate9 | (met >= 0) & (met == stop9), -1, np.where(sl9, th_, stop9))
    for k, x in dict(belly=whole(store)""")
src += """
for m_, k in enumerate(WAYS):
    if LEN9[m_, 1] > 0: print('LENT', k[21:].ljust(8), f'the sentence spoke at {LEN9[m_, 1] / LEN9[m_, 0]:.2f} of the covered looks, right at {LEN9[m_, 2] / LEN9[m_, 1]:.2f} of them')
for m_, (own, oth) in enumerate((('born', 'lived'), ('lived', 'born'))):
    tt = TAB[m_].reshape(-1, 3).sum(0); print('TABLE', f"body {own}: wants most what lies under the glass, {own} / {oth} at the same looks: all {tt[1] / tt[0]:.2f} / {tt[2] / tt[0]:.2f}", '|', ' | '.join(f"{('not stopped', 'stopped')[a_]}, {b_} other(s) empty ({TAB[m_, a_, b_, 0] / tt[0]:.2f} of looks) {TAB[m_, a_, b_, 1] / max(TAB[m_, a_, b_, 0], 1):.2f} / {TAB[m_, a_, b_, 2] / max(TAB[m_, a_, b_, 0], 1):.2f}, share of the difference {(TAB[m_, a_, b_, 2] - TAB[m_, a_, b_, 1]) / (tt[2] - tt[1]):.2f}" for a_ in (0, 1) for b_ in (0, 1, 2)))
"""
compile(src, 'rule13', 'exec'); exec(compile(src, 'rule13', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
