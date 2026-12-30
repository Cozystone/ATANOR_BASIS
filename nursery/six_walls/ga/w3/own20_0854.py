"""(12-30 08:53, seat ga) own20.py: DOES SHE WAKE FROM THE RUBBER HAND?  (asked by the lead, 08:50: 'the name somebody kept in time with, lived for a day when it comes just as well uncalled: is it called less, and is the name that comes only at her own word called as before?')
   own19_0905.py unchanged under it, one thing more:   ... yown   Y is hers all her life: her own word for Y lifts Y's glass at once.   So the two names stand beside each other in ONE child:
   what own yown              X hers, Y hers                                     what own yown sync         X somebody else's hand, kept in time with her word, all her life ; Y hers
   what own yown sync then    X kept in time, and from the middle of life on it comes by itself, called or not ; Y hers
   what own yown then         X hers, and from the middle on by itself ; Y hers       what own yown given2       X by itself all her life ; Y hers
   python own20.py LIVES LOOKS SEED"""
import os; S = 'WORK/'; t19 = open(S + 'ga_wall3/own19_0905.py', encoding='utf-8').read()
def sub(a, b):
    global t19; assert t19.count(a) == 1, (t19.count(a), a[:60]); t19 = t19.replace(a, b)
sub("SYNC, ANYN, THEN = has('sync'), has('any'), has('then');", "SYNC, ANYN, THEN, YOWN = has('sync'), has('any'), has('then'), has('yown');")
sub("und = np.where(OWN & (und != xx) | gv_, -1, und); pf_\")", "und = np.where(OWN & ~((und == xx) & ~gv_ | (und == yy) & YOWN), -1, und); pf_\")")
sub("\"by2 = OWN & (((food == yy) | gv_))\"", "\"by2 = OWN & np.where(YOWN, (food == xx) & gv_, (food == yy) | gv_)\"")
sub("compile(src, 'own19', 'exec');", "q14 = \"p1, p2 = WAYS.index(F_ + ' what own'), WAYS.index(F_ + ' what own turned')\"; assert src.count(q14) == 1; src = src.replace(q14, \"p1, p2 = WAYS.index(F_ + ' what own yown'), WAYS.index(F_ + ' what own turned yown')\"); compile(src, 'own19', 'exec');")
exec(compile(t19, 'own20', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
