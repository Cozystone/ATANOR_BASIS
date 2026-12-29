"""(seat 기억, 12-30 06:26) life's called2.py, word for word, for brains with na's board of pairs: how they come when called, at the child's own home, with the child's memory (its board is still empty: 300 looks at home fill it).  Args and environment as in called2.py, and GIFTDIR PAIRS SHEETS FOOD as the brains were lived with ; ONLY=0,3,5: only these copies.  python called_board.py FOLDER PART LIVES WARM SEED (FOLDER holds dPART.pt and now.pt with arms)"""
import os, sys; S = 'WORK'; sys.path.insert(0, S + '/na_check'); import gift
t = open(S + '/life_home/called2.py', encoding='utf-8').read(); os.environ['CPU'] = '1'
def put(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:80]); t = t.replace(a, b)
put('OP = 1901858568;', 'OP = gift.OP;')
put("P0 = J.load([Z['brain']]);", "Z['st'] = J.wide_state(tuple(x if x.dim() > 1 else x for x in Z['st'])); P0 = J.load([Z['brain']]); P0['bank.trust'][:, 0] = __import__('math').log(.3);")
put("HERE = os.path.dirname(os.path.abspath(__file__));", "HERE = '" + S + "/life_home';")
if os.environ.get('ONLY'): put("arms = ['as it is'] +", "ONLY = [int(x) for x in os.environ['ONLY'].split(',')]; B = [B[i] for i in ONLY]; arms = ['as it is'] +"); put("M = len(arms);", "arms = arms[:1] + [arms[1 + i] for i in ONLY]; M = len(arms);")
exec(compile(t, 'called_board', 'exec'), dict(__name__='__main__', __file__=S + '/life_home/called2.py', gift=gift))
