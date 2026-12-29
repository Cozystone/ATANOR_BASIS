"""makes home_life3.py from home_life2.py (seat life, 12-30 03:27): the same learning, other days.  In a rule:
  @once    the share of the day in rooms of childhood in one go, at the end of every day (EVEN parts), instead of a minute here and a minute there
  @hour    the same in one go at the end of every hour (3584 looks)
  @new=c   half of the outings go to a kind never lived in childhood
Brains are kept only at the parts named in KEEPD."""
d = 'WORK/life_home/'; s = open(d + 'home_life2.py', encoding='utf-8').read()
def put(a, c):
    global s; assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, c)
put('"""(seat life: made by make_life2.py', '"""(seat life: made by make_life3.py from home_life2.py: @once @hour @new=c, told there)\n(seat life: made by make_life2.py')
put("NEW = sorted(set(''.join(KINDS)) - {'-'})", "NEWK = [(re.search(r'@new=(.)', r) or [0, ''])[1] for r in RULE]; NEW = sorted(set(''.join(KINDS) + ''.join(NEWK)) - {'-'})")
a = s.index('def plan(d):'); b = s.index('brain = lambda:'); s = s[:a] + '''def plan(d):      # the visits of part d: a letter for every copy at every visit
    V = PART // 64; rg = torch.Generator().manual_seed(DICE * 100000 + d); child = [CHILD[(j + d * 5) % 16] for j in range(V)]; o = torch.randperm(V, generator=rg).tolist(); turn = torch.randperm(V, generator=rg).tolist(); out = []
    for t, i in enumerate(turn):
        at = (d - 1) * V + t; row = []
        for m in range(M):
            new_, s_ = KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)], float(OLD[m]); off = (at % (EVEN * V)) >= (1 - s_) * EVEN * V if '@once' in RULE[m] else (at % 56) >= (1 - s_) * 56 if '@hour' in RULE[m] else (i + .5) / V < s_; row.append((NEWK[m] if NEWK[m] and o[i] % 2 else child[o[i]]) if off or new_ == '-' else new_)
        out.append(''.join(row))
    return out
''' + s[b:]
put("    torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')", "    if str(d) in os.environ.get('KEEPD', str(PARTS)).split(','): torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')")
compile(s, 'home_life3.py', 'exec'); open(d + 'home_life3.py', 'w', encoding='utf-8', newline='\n').write(s); print('home_life3.py made')
