L = 'WORK/nursery/night/live/'
for n in ('join_life.py', 'join_life2.py'):
    t = open(L + n, encoding='utf-8', newline='').read(); a = "| rests {f(q[:, 3])}', flush=True); return q"; assert t.count(a) == 1, n
    t = t.replace(a, "| rests {f(q[:, 3])}, with the belly at .3 {f(roomTie.asked(J, OP, E.named(th), belly=.3).cpu()[:, 3])}', flush=True); return q"); compile(t, n, 'exec'); open(L + n, 'w', encoding='utf-8', newline='').write(t); print(n, 'written')
