# the held floors as the helper found them by climbing (12-25, tmp/g3sec/ceilings), and room N counted so that a question a timely eater would have been asked and the infant was not counts as wrong
import sys
from pathlib import Path
A_, D_, R_, NM = [float(x) for x in sys.argv[1:5]]
p = Path('fast4/lines.py'); s = p.read_text(encoding='utf-8')
def r(a, b): global s; assert s.count(a) == 1, (s.count(a), a[:100]); s = s.replace(a, b)
r("PLAIN = dict(A=.727, D=.4815, G=.5, K=.6, N=.69, P=.4675, R=.643)      # the best memoryless habit of each room, belly held (E31 03:48 and 04:12)", f"PLAIN = dict(A={A_}, D={D_}, G=.5, K=.6, N=.69, P=.4675, R={R_}); NMARK = {NM}      # the best memoryless habit of each room, belly held and read as a notebook (E31, found by climbing before the judged births were born)")
r("float(free[:, 3].mean()), float(free[:, 0].sum() / flawless[:, 1].sum())]", "float(free[:, 3].mean()), float(free[:, 0].sum() / flawless[:, 1].sum())]\n            if k == 'N': r['Nmark'] = float(fed[:, 0].sum() / flawless[:, 1].sum())")
r("line = {'A': r['A'][0] >= .877,", "line = {'A': r['A'][2] >= .15, 'Nm': r['Nmark'] >= NMARK + .15,")
r("| N1 {r['N1']:.2f} {r['Nasks']:.1f} |", "| N1 {r['N1']:.2f} {r['Nasks']:.1f} mark {r['Nmark']:.2f} |")
r("| N1 {m(lambda r: r['N1']):.2f} |", "| N1 {m(lambda r: r['N1']):.2f} mark {m(lambda r: r['Nmark']):.2f} |")
p.write_text(s, encoding='utf-8', newline='\n')
