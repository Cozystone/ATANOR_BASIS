"""(12-30 08:20, seat ga) own18.py: line 17c's home (own16_0802.py) with the lead's two twins of 08:12, side numbers, no line.
   ... after    Y goes up right after SHE HAS CALLED SOMETHING ELSE (her word for X or for the third thing), never at Y's own name and never by itself.  Must what came be what she named, or is it enough that something good came after she called?      look at the third thing's number and at how often its name is said
   ... often    Y is where the food goes twice as often as X (OFT times): does the reason give way to the worth?
   python own18.py LIVES LOOKS SEED     (COLS, BRAIN and the rest as own17c.sh)"""
import os; S = 'WORK/'; t16 = open(S + 'ga_wall3/own16_0802.py', encoding='utf-8').read(); cut16 = "compile(src, 'own16', 'exec'); exec("; assert t16.count(cut16) == 1; exec(t16.split(cut16)[0])
rep("busy2 = np.zeros(n, int); src_ =", "AFT, OFT, OF = has('after'), has('often'), float(E('OFT', 2)); busy2 = np.zeros(n, int); src_ =")
rep("und = np.where(OWN & (und != xx) | GIV2, -1, und); pf_", "af_ = AFT & (und >= 0) & (und != yy) & (food == yy); und = np.where(OWN & (und != xx) | GIV2, -1, und); pf_")
rep("& (busy2 == 0) & ~MUTE; busy2 =", "& (busy2 == 0) & ~MUTE; by2 = np.where(AFT, af_ & (busy2 == 0), by2); busy2 =")
rep("r_own[i, np.where(food == xx, xx, yy)] = 1;", "r_own[i, np.where(food == xx, xx, yy)] = 1; st_ = OFT & (food == yy) & one(1 - 1 / OF); r_own = np.where(st_[:, None], role, r_own);")
src += """
print('  morning, memory emptied, belly full: X (her word) ; Y ; the third thing'); a = asked(True, 1.); zz = 3 - xx - yy; ck_ = lambda z: (cells(base[i, z]) * tk).sum(1)
for m_, k in enumerate(WAYS):
    if 'own' in k.split(' '): s_ = G2(m_); nm = np.stack([a[1][i, z] for z in (xx, yy, zz)], 1)[s_]; hd = np.stack([a[2][i, z] for z in (xx, yy, zz)], 1)[s_]; print(f"  {k[len(F_) + 1:]:24s} names {' '.join('%.3f' % x for x in (nm / nm.sum(1, keepdims=True)).mean(0))} | hand {' '.join('%.3f' % x for x in (hd / hd.sum(1, keepdims=True)).mean(0))} | the 81 {' '.join('%+.2f' % ck_(z)[s_].mean() for z in (xx, yy, zz))} | speaks {a[0][s_].mean():.2f}")
"""
compile(src, 'own18', 'exec'); exec(compile(src, 'own18', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
