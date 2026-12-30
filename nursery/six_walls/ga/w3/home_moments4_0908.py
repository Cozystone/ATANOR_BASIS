"""home_moments4.py (ga, 12-30 09:06, asked by seat life): DOES THE WANT NOT WEAR AWAY, OR IS IT FILLED UP AGAIN BY 'the other two are empty'?   home_moments3_0916.py and one thing more:
   COVER=p   at p of her meals a glass falls on the very thing that is feeding her ; the food has not moved, nothing has failed.  So the hand is stopped where it was fed a look ago, and two others lie there untried
   COVERED   those looks while nothing else has been tried since the meal, by how often the hand has been stopped there: wants it still, wants another, rests ; (and once one other, once both others have been tried and gave nothing)
   python home_moments4.py LIVES LOOKS SEED"""
import os; S = 'WORK/'; t3 = open(S + 'ga_wall3/home_moments3_0916.py', encoding='utf-8').read(); cut3 = "compile(src, 'moments3', 'exec'); exec("; assert t3.count(cut3) == 1; exec(t3.split(cut3)[0]); CV = float(os.environ.get('COVER', 0))
rep("under |= miss[:, None] & (np.arange(3)[None] == food[:, None]); left = np.where(miss, LONG, left); hid += miss", f"cov_ = (met == food) & ~moved & ~under.any(1) & one({CV}); under |= (miss | cov_)[:, None] & (np.arange(3)[None] == food[:, None]); left = np.where(miss | cov_, LONG, left); hid += miss; coved = np.where(cov_, food, np.where(moved | miss, -1, coved))")
rep("F0 = fresh(n); KN =", "F0 = fresh(n); coved = np.full(n, -1); CVD = np.zeros((M, 3, 5, 4)); KN =")
rep("    if t >= T // 3:\n        for m_ in range(M):\n            z = slice(m_ * N, m_ * N + N)\n            for b_4 in range(5):", """    if t >= T // 3:
        c9 = (coved == food) & isunder; tn9 = np.minimum(tried.sum(1), 2); pr9 = pr[:, :3].sum(1)
        for m_ in range(M):
            z = slice(m_ * N, m_ * N + N)
            for t9 in range(3):
                for b_4 in range(5): k9 = c9[z] & (tn9[z] == t9) & (bk[z] == b_4); CVD[m_, t9, b_4] += [k9.sum(), pf_[z][k9].sum(), (pr9 - pf_)[z][k9].sum(), (1 - pr9)[z][k9].sum()]
    if t >= T // 3:
        for m_ in range(M):
            z = slice(m_ * N, m_ * N + N)
            for b_4 in range(5):""")
src += """
for m_, k in enumerate(WAYS): print('COVERED', f'{k[21:]:9s}', ' || '.join(f"{('nothing else tried', 'one other tried', 'both others tried')[t9]}: " + ' | '.join(f"{('0', '1', '2-3', '4-7', '8+')[b_]} ({CVD[m_, t9, b_, 0]:.0f}) {CVD[m_, t9, b_, 1] / max(CVD[m_, t9, b_, 0], 1):.2f} {CVD[m_, t9, b_, 2] / max(CVD[m_, t9, b_, 0], 1):.2f} {CVD[m_, t9, b_, 3] / max(CVD[m_, t9, b_, 0], 1):.2f}" for b_ in range(5)) for t9 in range(3)))
"""
compile(src, 'moments4', 'exec'); exec(compile(src, 'moments4', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
