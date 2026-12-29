import sys, re
for f in sys.argv[1:]:
    try: L = open(f, encoding='utf-8', errors='replace').read().split('\n')
    except OSError: print(f, '-'); continue
    for l in L[2:]:
        if 'lures, ' in l: print(' ' * 26, 'goes where told: food is there / it would cost her: ' + l.split('part by part:')[1].split('|')[0].split()[-1], '|', l.split('lures, ')[1].split('|')[0].strip())
        elif ' ear' in l[:20] and '|' in l and 'heeds,' not in l:
            c = [x.strip() for x in l.split('|')]; print(f"{f[:-4]:26s} {c[0]:22s} {c[1]} | words {c[2].split()[-1]} right {c[3].split()[-1]} | eats {c[5]} | told {c[6]} | first call {c[-1]}")
        elif l.startswith('how much') and "'recall ear': [" in l: print(' ' * 26, 'heeds', re.search(r"'recall ear': \[([^\]]*)\]", l).group(1)[:80])
        elif 'heeds,' in l and 'recall ear  ' in l: print(' ' * 26, l.strip()[:300])
