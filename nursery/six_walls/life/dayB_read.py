"""dayB_read.py FILE: birth by birth, what each day gave, and what of it the day without a glass gave"""
import sys, re; B = ['4286', '4283', '4284', '4285']; W = {}; h = None
for l in open(sys.argv[1], encoding='utf-8'):
    if l.startswith('== '): h = l[3:].strip(); W[h] = {}
    m = re.match(r'\s+(\S+) .*?\| from a third on: (.*)', l)
    if m and h: W[h][m[1].replace('homen', '4286').replace('home', '4286')] = {k: float(v) for k, v in re.findall(r'(\S) (\d\.\d+)', m[2])}
for h, w in W.items():
    print(f'\n{h}: birth | after the first day (gain) | new dice, with a glass (gain) | its twin that never saw one (gain) | share of the gain that came without a glass'); own = dict(zip(B, 'ㅏㅑㅏㅑ')) if 'glass home' in h else dict.fromkeys(B, 'ㄷ')
    for i, b in enumerate(B):
        f = lambda pre: next((v[own[b]] for k, v in w.items() if k.startswith(pre)), float('nan')); P = re.search(r'dayB_read_d(\d+)', sys.argv[1])[1]; o, a, g, n = f(b), f(f'day1/d{P}.pt#{4 * i}@'), f(f'dayB/d{P}.pt#{2 * i}@'), f(f'dayB/d{P}.pt#{2 * i + 1}@')
        print(f"  {'child' if b == '4286' else b} | {o:.3f} | {a:.3f} ({a - o:+.3f}) | {g:.3f} ({g - o:+.3f}) | {n:.3f} ({n - o:+.3f}) | {(n - o) / (g - o) if abs(g - o) > .005 else float('nan'):+.2f}")
