"""(12-30 09:05, seat ga) own22.py: WHO, OR ONLY HOW OFTEN?   In line 19 somebody else's hand, in time with her word, moved her less than her own word did.  But that hand answered her word only half as often (it waited for her double to want it first).
   own19_0905.py unchanged under it, one way more:   ... dim   her own word lifts X, but only one time in 1/DIMP (DIMP: how often 'sync' was followed by a lifting against how often 'own' was, that birth, line 19).  Nothing comes unless she calls
   If she then calls X as she does in 'sync', the hand made no difference, only the number of answers.  If more, she had noticed that it also comes uncalled
   DIMP=.. python own22.py LIVES LOOKS SEED"""
import os; S = 'WORK/'; t19 = open(S + 'ga_wall3/own19_0905.py', encoding='utf-8').read()
def sub(a, b):
    global t19; assert t19.count(a) == 1, (t19.count(a), a[:60]); t19 = t19.replace(a, b)
sub("SYNC, ANYN, THEN = has('sync'), has('any'), has('then');", "SYNC, ANYN, THEN, DIM_ = has('sync'), has('any'), has('then'), has('dim'); DIMP = float(E('DIMP', .5)); rs3 = np.random.RandomState(SEED + 9);")
sub("und = np.where(OWN & (und != xx) | gv_, -1, und); pf_\")", "und = np.where(OWN & (und != xx) | gv_, -1, und); und = np.where(DIM_ & (und == xx) & (np.tile(rs3.rand(N), M) > DIMP), -1, und); pf_\")")
exec(compile(t19, 'own22', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
