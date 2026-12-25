import sys, re
L = open('D:/ATANOR-experiments/ATANOR_BASIS_eval/research/E31-small-gates.md', encoding='utf-8').read().split('\n')
for w in sys.argv[1:]:
    print('=====', w)
    n = 0
    for i, l in enumerate(L, 1):
        for m in re.finditer(w, l):
            n += 1
            if n <= 40: print(i, '|', l[max(0, m.start() - 110):m.end() + 130].replace('\n', ' '))
    print('hits', n)
