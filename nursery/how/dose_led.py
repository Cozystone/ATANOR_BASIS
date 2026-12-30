# (lead, 12-30 10:18) dose.py with one thing more: in rooms that ask for it the parent leads the hand now and then while she learns (how_gap.py)
"""(lead, 12-30 08:58)  far.py with two changes made in memory: a copy may be taught in SEVERAL kinds (every push has as many visits of each), and its links are kept at the updates named in KEEP, to be asked afterwards in kinds nobody taught ; - = the sixteen kinds of childhood once more.
KEEP=5,10,20,40 python night/calm/dose.py TAG UPDATES DICE FILES"""
import os, sys; KEPT_AT = os.environ['KEEP'].split(',')      # (09:43) read before the living program is loaded: that one writes a KEEP of its own, and dose1 kept nothing between its first and its last push
S_ = open('night/calm/far.py', encoding='utf-8').read(); one_ = lambda s, a, b: s.replace(a, b) if s.count(a) == 1 else sys.exit('not found once: ' + a[:80])
S_ = one_(S_, '[(k, LIVES)], OP, seed', "[(x_, LIVES // len(CHILD if k == '-' else k)) for x_ in (CHILD if k == '-' else k)], OP, seed")
S_ = one_(S_, '[(KINDS[m], n)], OP, SHEET, True, floors=(.2,))[KINDS[m]]', "[(KINDS[m][0].replace('-', '9'), n)], OP, SHEET, True, floors=(.2,))[KINDS[m][0].replace('-', '9')]")
S_ = one_(S_, 'if u % (EVERY * 4) == 0 or u == UPS: c = child(); keep(u);', "if str(u) in KEPT_AT and u % (EVERY * 4) and u != UPS: keep(u)\n    if u % (EVERY * 4) == 0 or u == UPS: c = child(); keep(u);")
S_ = one_(S_, 'UPS, LIVES, EVERY, PARTS_ = PARTS,', 'import how_gap as GP_, gift as GI_; GP_.open_the_door(Y, GI_.G); UPS, LIVES, EVERY, PARTS_ = PARTS,')
exec(compile(S_, 'night/calm/far.py+several', 'exec'), globals())
