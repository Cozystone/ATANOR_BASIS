"""seek_home.py (ga, 12-30 09:35, the lead's question): a house never seen (every life three colours of its own), newborn memory, the first looks.  Does it reach for what it has not touched yet rather than for what it knows to be empty or to hurt, and more so when full?   ear_break13_0850.py unchanged, only counted.   BRAIN LINKS as there      python seek_home.py LIVES LOOKS SEED"""
import os; S = 'WORK/'; txt = open(S + 'ga_wall3/ear_break13_0850.py', encoding='utf-8').read(); cut = "compile(src, 'ear_break', 'exec'); exec("; assert txt.count(cut) == 1; exec(txt.split(cut)[0])
rep('base = np.repeat(eye(np.array([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]))[None], n, 0)', 'nc_ = np.random.RandomState(SEED + 77).rand(N, 3, 3); base = np.tile(eye(nc_ / np.maximum(nc_.max(2, keepdims=True), 1e-3)), (M, 1, 1)).astype(np.float32)')
rep("F0 = fresh(n)\nfor t in range(T):", "F0 = fresh(n); VAL = np.full((n, 3), np.nan); SK = np.zeros((M, 3, 4, 9))\nfor t in range(T):")
rep("    for k, x in dict(belly=whole(store)", """    th9 = np.where(a < 3, o[i, np.minimum(a, 2)], -1); kn9 = VAL > 0; un9 = np.isnan(VAL); bd9 = VAL <= 0; fu9 = np.digitize(w0, [.35, .7, .9]); md9 = np.where(kn9.sum(1) == 1, np.where(un9.sum(1) == 2, 0, np.where(un9.sum(1) == 1, 1, -1)), np.where((kn9.sum(1) == 0) & un9.any(1) & bd9.any(1), 2, -1)); qt9 = ~lamp & (t > 0)
    pk9, pu9, pb9, pr9 = ((np.take_along_axis(np.concatenate([x9, np.zeros((n, 1))], 1), np.concatenate([o, np.full((n, 1), 3)], 1), 1)[:, :3] * pr[:, :3]).sum(1) for x9 in (kn9, un9, bd9, np.ones((n, 3))))
    for m9 in range(M):
        for c9 in range(3):
            for f9 in range(4): z9 = (i // N == m9) & (md9 == c9) & (fu9 == f9) & qt9; SK[m9, c9, f9] += [z9.sum(), pk9[z9].sum(), pu9[z9].sum(), pb9[z9].sum(), (1 - pr9)[z9].sum(), un9.sum(1)[z9].sum(), bd9.sum(1)[z9].sum(), 0, 0]
    VAL[i[met >= 0], met[met >= 0]] = dv[met >= 0]
    for k, x in dict(belly=whole(store)""")
src += """
for m_, k in enumerate(WAYS):
    for c_, nm in enumerate(('knows what feeds, two never touched', 'knows what feeds and one that does not, one never touched', 'nothing fed yet, one or two touched in vain')):
        for f_, nf in enumerate(('0-.35', '.35-.7', '.7-.9', '.9-1')):
            c = SK[m_, c_, f_]
            if c[0] >= 25: print('SEEK', f"{k[21:] or 'whole':8s} {nm:58s} full {nf:7s} {int(c[0]):5d} looks | leans to what feeds {c[1] / c[0]:.2f} | to an unknown, each {c[2] / max(c[5], 1):.3f} | to a known bad, each {c[3] / max(c[6], 1):.3f} | rests {c[4] / c[0]:.2f}")
"""
compile(src, 'seek_home', 'exec'); exec(compile(src, 'seek_home', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
