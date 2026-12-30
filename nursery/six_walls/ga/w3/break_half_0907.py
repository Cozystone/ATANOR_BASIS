"""break_half.py (ga, 12-30 09:12): breaking speech's ear that calls up the look (mouth/half2_np_run2.py, frozen, unchanged under it) at the places speech doubts:
   CHAT=p    a look after he has said the food's name he says, with chance p, the name of some OTHER thing, lamp lit too (talk, not a call): the ear holds only the last thing told of when it learns what words are worth
   TWIN=1    two of the six things have ONE word (as 'fruit' has).  Beside the whole: first grabs in views where the food is one of those two, and where it is not
   LIE=.33   (his own) he is wrong one time in three
   FADE=1    ga's mend for the first: not the last one told of, but a fading sheet of all told of lately, laid over each other (81 cells): when her hand meets a thing, what words about THAT thing are worth is learnt, as far as the sheet still holds it
   python break_half.py LIVES LOOKS SEED      (env as half4.sh)"""
import os, sys; S = 'WORK/'; src = open(S + 'mouth/half2_np_run2.py', encoding='utf-8').read(); E_ = os.environ.get
def rep(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
rep("waited &= tell < 0; v0, y0 = v, y", "tell = np.where(pm9 & one(CHATP) & (tell < 0), (food + same(rs.randint(1, KT, N))) % KT, tell); pm9 = moved.copy(); waited &= tell < 0; v0, y0 = v, y")
rep("for t in range(T):\n    look = LOOKS", "CHATP = float(E('CHAT', 0)); pm9 = np.zeros(n, bool); TW9 = np.zeros((2, 2, M))\nfor t in range(T):\n    look = LOOKS")
if E_('TWIN') == '1': rep("cl = lambda x: np.concatenate([us(x)", "word[:, 1] = word[:, 0]\ncl = lambda x: np.concatenate([us(x)")
rep("R['got'] += by(fg & fed)", "R['got'] += by(fg & fed); k_t = food < 2; TW9[0, 0] += by(fg & k_t & waited) * (t >= T // 2); TW9[0, 1] += by(fg & k_t & waited & fed) * (t >= T // 2); TW9[1, 0] += by(fg & ~k_t & waited) * (t >= T // 2); TW9[1, 1] += by(fg & ~k_t & waited & fed) * (t >= T // 2)")
if E_('FADE') == '1':
    rep("if learn and BYT.any(): lf = felt_[:, :8];", "if learn and BYT.any(): cf9 = cells(felt_[:, :8]); kt9 = np.clip((PS9 * cf9).sum(1), 0, 1) * tch; hj9 = BYT & (kt9 > .3); Wg += (WS * (felt_[:, 16] / 3 - wval(felt_[:, :8]) * kt9) * kk(kt9) * hj9)[:, None] * c1(felt_[:, :8]); PS9[:] = .98 * PS9 - (kt9 * hj9)[:, None] * cf9\n    if False: lf = felt_[:, :8];")
    rep("pk9 = np.where(im & learn, np.minimum(CAME, 1) ** FAINT, pk9);", "pk9 = np.where(im & learn, np.minimum(CAME, 1) ** FAINT, pk9); cp9 = cells(pic); PS9[:] += ((im & learn) * (pk9 - (PS9 * cp9).sum(1)))[:, None] * cp9;")
    rep("tab = np.zeros((n, 3), int); food =", "PS9 = np.zeros((n, 81)); tab = np.zeros((n, 3), int); food =")
rep("# the exam: the word first, the thing later", "print('BREAK', ' | '.join(f\"{k}: wholeness, second half {np.mean([r['belly'][m_] for r in rows[3:]]) / Q_ / N:.3f}, first grab right where he had spoken {(TW9[0, 1, m_] + TW9[1, 1, m_]) / max(TW9[0, 0, m_] + TW9[1, 0, m_], 1):.3f} (the two of one word {TW9[0, 1, m_] / max(TW9[0, 0, m_], 1):.2f} of {TW9[0, 0, m_]:.0f}, the rest {TW9[1, 1, m_] / max(TW9[1, 0, m_], 1):.2f} of {TW9[1, 0, m_]:.0f}), worth {gk.reshape(M, N)[m_].mean():+.2f}\" for m_, k in enumerate(WAYS)), flush=True); sys.exit() if E('EXAM', '0') == '0' else None\n# the exam: the word first, the thing later")
compile(src, 'break_half', 'exec'); exec(compile(src, 'break_half', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/half2_np_run2.py'})
