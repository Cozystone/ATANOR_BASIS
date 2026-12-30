"""kinds_break11.py (12-30 11:40, seat na): trying to break speech's gain in living (kinds_life11.py, dice 293: a half-moved eye makes her +.040 .035 .053 .037 more whole than a still eye).  The program itself, read and not copied ; four things are put in:
  way 'tastes'   names are heard as ever, but only the taste teaches the eye      way 'words'   only the names teach it      way 'other'   she LIVES looking through the half-moved eye of the next life (in speech's run the stranger's eye was put in at the exam only)
  counts         of the looks with the food in view: how often it is taken ; of the looks without it: how often she lies still.   env HURT=0: a wrong touch does not hurt
python kinds_break11.py LIVES HOMES LOOKS SEED   env as in kinds_life11.py"""
import re; P = 'WORK/mouth/kinds_life11.py'; s = open(P, encoding='utf-8').read()
def put(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
put("STRANGE = has('strange');", "STRANGE = has('strange'); TASTES, WORDS_, OTHER = has('tastes'), has('words'), has('other'); HM_ = np.ones((M * N, 9)); HM_[TASTES, :8] = 0; HM_[WORDS_, 8] = 0;")
put("np.ones((n, 1), bool)], 1) * gs[:, None]; want", "np.ones((n, 1), bool)], 1) * gs[:, None] * HM_; want")
put("B['L'] = np.where(TRUE_[:, None, None], B['L'], eff(Lk[i, h9]))", "E_ = eff(Lk[i, h9]); B['L'] = np.where(TRUE_[:, None, None], B['L'], np.where(OTHER[:, None, None], np.roll(E_.reshape(M, N, 8, 8), 1, 1).reshape(E_.shape), E_))")
put("bel, eat, rst = ", "inv, hitv, out_, reso = [np.zeros((HOMES, M)) for _ in range(4)]; bel, eat, rst = ")
put("eat[pt] += by(fed);", "eat[pt] += by(fed); vw_ = (tab == food[:, None]).any(1); inv[pt] += by(vw_); hitv[pt] += by(vw_ & fed); out_[pt] += by(~vw_); reso[pt] += by(~vw_ & (a == 3));")
put("open(S_ + f\"mouth/klife11_{BRAIN}_{SEED}{E('TAG', '')}.json\", 'w')", "open(S_ + f\"na_check/kb11_{BRAIN}_{SEED}{E('TAG', '')}.json\", 'w')")
put("slow=(SI / np.maximum(SC, 1)).tolist())", "slow=(SI / np.maximum(SC, 1)).tolist(), inv=inv.tolist(), hitv=hitv.tolist(), out=out_.tolist(), reso=reso.tolist(), looks=Qn, hurt=HURT)")
s = re.sub(r"\nnp\.savez_compressed\(S_ \+ f\"mouth/klife11_.*\n", "\n", s); assert 'savez' not in s and "mouth/klife11" not in s
exec(compile(s, 'kinds_break11', 'exec'))
