"""(12-30 09:02, seat ga) own21.py: THE MOUTH THAT SPOKE BY ITSELF  (the lead, 08:58, after Kalckert and Ehrsson 2012: a finger moved FOR you, in time, keeps 'my hand' and loses 'I did it').
   own19_0905.py unchanged under it, two ways more:
   ... tongue        her own word for X does nothing (as for Y).  But whenever her double would have lifted X, HER MOUTH says X, unchosen: she hears it in her own voice, pays the price of a word, and X goes up at the same look.  Her law of learning is told what the mouth said, as of any word
   ... tongue told   the same, and her body tells her that this word was not of her choosing: the look teaches her nothing about what to say (as a hand that is held does in the ruler of the hand)
   Y goes up by itself, at the double's word, in both.   Beside them: what own (hers), what own sync (somebody's hand in time with her own chosen word), what own given2 (by itself, no word)
   python own21.py LIVES LOOKS SEED      SHOW=1: print the places changed and stop"""
import os; S = 'WORK/'; t19 = open(S + 'ga_wall3/own19_0905.py', encoding='utf-8').read()
def sub(a, b):
    global t19; assert t19.count(a) == 1, (t19.count(a), a[:60]); t19 = t19.replace(a, b)
sub("SYNC, ANYN, THEN = has('sync'), has('any'), has('then');", "SYNC, ANYN, THEN, TNG, TOLD_ = has('sync'), has('any'), has('then'), has('tongue'), has('told');")
sub("if {'sync'} & set(WAYS[m_].split(' '))", "if {'sync', 'tongue'} & set(WAYS[m_].split(' '))"); sub("if x not in ('sync', 'any', 'then'))", "if x not in ('sync', 'any', 'then', 'tongue', 'told'))")
sub("gv_ = GIV2 | SYNC | then_;", "gv_ = GIV2 | SYNC | then_ | TNG;")
sub("compile(src, 'own19', 'exec');", """a1 = "p2 = np.where(WHAT[:, None], P2, sg((f * th2).sum(1))[:, None] * (np.arange(3)[None] == j[:, None]));"; assert src.count(a1) == 1, src.count(a1)
src = src.replace(a1, a1 + " pfx = (o == food[:, None]).argmax(1); fw_ = TNG & (food == xx) & under[i, food] & (np.tile(rs2.rand(N), M) < p2[i, pfx]) & (busy2 == 0) & ~MUTE; et += (np.where((fw_ & TOLD_)[:, None], np.einsum('nk,nkc->nc', P3, ck), ck[i, pfx]) - v[:, None] * ck[i, j2]) * (fw_ & WHAT)[:, None] - 0.; v = np.where(fw_, 1., v); j2 = np.where(fw_, pfx, j2); m = np.where(fw_[:, None], (QE @ cells(look[i, pfx])[..., None])[..., 0], m); kn_ = fw_ & TOLD_; FWN[:] += fw_;")
a2 = "((v - p) * ~MUTE)[:, None] * f"; assert src.count(a2) == 1, src.count(a2); src = src.replace(a2, "((v - p) * ~MUTE * ~kn_)[:, None] * f")
a3 = "(np.tile(rs2.rand(N), M) < p2[i, pf_])"; assert src.count(a3) == 1, src.count(a3); src = src.replace(a3, "np.where(TNG & (food == xx), fw_, np.tile(rs2.rand(N), M) < p2[i, pf_])")
a4 = "lifted = np.zeros(n, bool); C_ ="; assert src.count(a4) == 1, src.count(a4); src = src.replace(a4, "FWN = np.zeros(n); lifted = np.zeros(n, bool); C_ =")
src = src.replace("print(f\\"  {tag} {name:22s}", "print(f\\"  mouth by itself {FWN[al].mean():.0f} times | {tag} {name:22s}")
compile(src, 'own19', 'exec');""")
exec(compile(t19, 'own21', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
