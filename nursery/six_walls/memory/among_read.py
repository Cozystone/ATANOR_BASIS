"""among_read.py FILE LEFT WORDS     (seat 기억, 12-30 11:18)  a table of both_counts.py by the lines of among1: the stair left out against the five lived in, over birth ; LEFT: the letters in the order of the copies ; WORDS: names of the forms, dealt round the copies"""
import re, sys, statistics as st; t = open(sys.argv[1], encoding='utf-8').read().split('\n'); K = [x for x in t[0].split('|')[0].split()[1:]]; LEFT, FORMS = sys.argv[2], sys.argv[3].split(','); F = len(FORMS); now, R = None, {}
for l in t:
    if l.startswith('=='): now = l.split()[1].split('/')[-1]; R[now] = []
    elif l.startswith('copy'): R[now].append([[float(x) for x in re.match(r'([\d.]+)>([\d.]+)\(([\d.]+)\)/([\d.]+)>([\d.]+)', y).groups()] for y in l.split('|')[1].split()])
b = list(R.values())[0][0]; S = [j for j, k in enumerate(K) if k in '㊀㊁㊂㊃㊄㊅']; print('birth (as she lives: looks 9-16 > asked (rests) / hungry: the same)', ' '.join(f'{k} {x[0]:.2f}>{x[1]:.3f}({x[2]:.2f})/{x[3]:.2f}>{x[4]:.3f}' for k, x in zip(K, b)))
for f, z in list(R.items())[1:]:
    if not z: continue
    print('==', f, '| over birth, had she to pick: as she lives, hungry ; looks 9-16 as she lives, hungry | rests in the stairs, birth %.2f' % st.mean(b[j][2] for j in S)); L = {q: [] for q in range(F)}; V = {q: [] for q in range(F)}; O = {q: [] for q in range(F)}
    for m, c in enumerate(z):
        i = K.index(LEFT[m]); d = [[x - y for x, y in zip(p, q)] for p, q in zip(c, b)]; o = [j for j in S if j != i]; lv = [st.mean(d[j][q] for j in o) for q in (1, 4, 0, 3)]; le = [d[i][q] for q in (1, 4, 0, 3)]; q = m % F; L[q].append(le); V[q].append(lv); O[q].append([d[j][4] for j in range(len(K)) if j not in S])
        print(f'  {m:2d} {LEFT[m]} {FORMS[q]:12s} this one {le[0]:+.3f} {le[1]:+.3f} ; {le[2]:+.2f} {le[3]:+.2f} | the five others {lv[0]:+.3f} {lv[1]:+.3f} ; {lv[2]:+.2f} {lv[3]:+.2f} | others hungry {" ".join("%s %+.3f" % (K[j], d[j][4]) for j in range(len(K)) if j not in S)} | rests {st.mean(c[j][2] for j in S):.2f}')
    for q in range(F): print(f'   mean {FORMS[q]:12s}', 'this one', ' '.join('%+.3f' % st.mean(x[j] for x in L[q]) for j in range(4)), f'(hungry above nought {sum(x[1] > 0 for x in L[q])} of {len(L[q])}) | the five others', ' '.join('%+.3f' % st.mean(x[j] for x in V[q]) for j in range(4)))
