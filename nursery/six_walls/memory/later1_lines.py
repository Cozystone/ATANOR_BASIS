"""later1_lines.py [NAME]    (seat 기억, 12-30 11:39, before anything of later1 is seen)   reads later1 by the lines written in kt/later1_run.sh ; writes kt/NAME_word (how the later self's arm goes on in later2) ; ends with 0 if line 1 stands"""
import re, sys, os, statistics as st; sys.stdout.reconfigure(encoding='utf-8'); N = sys.argv[1] if len(sys.argv) > 1 else 'later1'; S = 'WORK/'; K_ = S + 'memory_seat/kt/'
def table(f):
    t = open(f, encoding='utf-8').read().split('\n'); K = t[0].split('|')[0].split()[1:]; now, R = None, {}
    for l in t:
        if l.startswith('=='): now = l.split()[1].split('/')[-1]; R[now] = []
        elif l.startswith('copy'): R[now].append([[float(x) for x in re.match(r'([\d.]+)>([\d.]+)\(([\d.]+)\)/([\d.]+)>([\d.]+)', y).groups()] for y in l.split('|')[1].split()])
    return K, R
K, R = table(K_ + N + '_both.txt'); b = next(v for k, v in R.items() if '9283' in k)[0]; W = '㊁㊁㊁㊁㊃㊃㊃㊃wwww'; F = ['own +night @mixed', 'later +night @mixed', 'later, no night, @mixed', 'later, no night, @faded']; ST = [j for j, k in enumerate(K) if k in '㊀㊁㊂㊃㊄㊅']; f = lambda v: ' '.join('%+.3f' % x for x in v); Z = {}
for d in ('d8.pt', 'd32.pt'):
    if d not in R: continue
    print(f'== {d}: the room lived in, over birth: as she lives, hungry ; looks 9-16 hungry | rests there | w and p hungry')
    for m, c in enumerate(R[d]): i = K.index(W[m]); Z[d, m] = (c[i][1] - b[i][1], c[i][4] - b[i][4], c[i][3] - b[i][3], c[i][2]); print(f'  {W[m]} {F[m % 4]:26s} {f(Z[d, m][:3])} | rests {c[i][2]:.2f} (birth {b[i][2]:.2f}) | ' + ' '.join(f'{k} {c[K.index(k)][4] - b[K.index(k)][4]:+.3f}' for k in 'wp'))
g = lambda x, y, d='d32.pt', q=1: [Z[d, 4 * r + x][q] - Z[d, 4 * r + y][q] for r in range(3)]; one = g(1, 0) + g(2, 0); ok1 = st.mean(one) >= .03 and sum(x > 0 for x in one) >= 5
print(f'1  later over own, hungry (1-0, 2-0): {f(one)} mean {st.mean(one):+.3f} -> {"STANDS" if ok1 else "no"} ; as she lives {f(g(1, 0, q=0) + g(2, 0, q=0))}')
two = [Z['d32.pt', m][1] for m in (1, 2, 5, 6)]; print(f'2  later over birth in the two weak stairs: {f(two)} mean {st.mean(two):+.3f} -> {"STANDS" if st.mean(two) >= .10 else "no"}'); print(f'3  faded over mixed (3-2) from an empty mind, hungry: {f(g(3, 2))} (the line itself is on living on: {N}_on.txt)')
if ('d8.pt', 0) in Z: a, c_ = [Z['d8.pt', m][1] for m in (1, 2, 5, 6, 9, 10)], [Z['d32.pt', m][1] for m in (0, 0, 4, 4, 8, 8)]; print(f'6  later after one day {f(a)} mean {st.mean(a):+.3f} against own after four {st.mean(c_):+.3f} -> {"STANDS" if st.mean(a) >= st.mean(c_) else "no"}')
h = [[float(x) for x in re.search(r'of the touches on what hurts here ([\d. ]+) \|', l).group(1).split()] for l in open(S + f'nursery/night/live/{N}.txt', encoding='utf-8') if 'before the night: of the touches' in l]
if h: e = h[-1]; dh = [e[4 * r + 2] - e[4 * r + 1] for r in range(3)]; s7 = g(2, 1); ok7 = st.mean(s7) >= -.02 and st.mean(dh) <= .05; print(f'7  nothing copied over (2) against copied (1): rooms {f(s7)} mean {st.mean(s7):+.3f} ; at home before the last night, touches on what hurts: {" ".join("%.2f" % x for x in e)}, more by {f(dh)} mean {st.mean(dh):+.3f} -> {"STANDS: +night can go" if ok7 else "no: the copying over stays"}')
else: ok7 = False
open(K_ + N + '_word', 'w').write('+later@mixed' if ok7 else '+night+later@mixed'); sys.exit(0 if ok1 else 1)
