"""makes home_life5.py from flock_life.py as it is now (seat life, 12-30 04:12), so that the learning is theirs to the letter, the new rule turn*x of the seat of memory included.  Other than theirs, as in home_life2/3: the walker (home_flock.py: the home goes on from visit to visit), the folder, @out @once @hour @new=c, EXAMN lives a new room in the exam, brains kept at KEEPD.  New:
  dreamC*x   as dreamR, but half of the dream is the home of nobody ('$' in rooms/home_ways.py): three things never seen, named with words never heard when they are touched, and then called by that name"""
import hashlib; d = 'WORK/'; b = open(d + 'nursery/night/live/flock_life.py', 'rb').read(); s = b.decode('utf-8').replace('\r\n', '\n'); own = hashlib.md5(b).hexdigest()[:8]
def put(a, c):
    global s; assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, c)
put('"""Uncut lives whose links change while they live', f'"""(seat life: made by make_life5.py from flock_life.py {own}; what is other is told there)\nUncut lives whose links change while they live')
put("W = f'night/live/{TAG}'", f"W = f'{d}life_home/{{TAG}}'"); put("'night/live/flock.py', pipe", f"'{d}life_home/home_flock.py', pipe")
put('def exam(n=150, nn=1000, sheet=None, reset=False)', "def exam(n=150, nn=int(os.environ.get('EXAMN', 300)), sheet=None, reset=False)")
put('mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0;', "mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; mk[OUT_[:, None, None] & ~torch.isin(q[..., 55].round().long(), torch.tensor([ord(c) for c in CHILD], device=DEV))] = 0;")
put('mu = s2(adv * m_) / s2(m_); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt() + 1e-6)', 'mu = s2(adv * m_) / s2(m_).clamp(min=1); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_).clamp(min=1)).sqrt() + 1e-6)')
put('cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float())', 'cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float().clamp(min=1))')
put('@torch.no_grad()\ndef learn(L, Dm):', "OUT_ = has('@out')\n@torch.no_grad()\ndef learn(L, Dm):")
e = "; torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')"; put(e, '')
put('    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(', "    if str(d) in os.environ.get('KEEPD', str(PARTS)).split(','): " + e[2:] + '\n    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(')
put("NEW = sorted(set(''.join(KINDS)) - {'-'})", "NEWK = [(re.search(r'@new=(.)', r) or [0, ''])[1] for r in RULE]; NEW = sorted(set(''.join(KINDS) + ''.join(NEWK)) - {'-'})")
a = s.index('def plan(d):'); z = s.index('brain = lambda:'); p = open(d + 'life_home/make_life3.py', encoding='utf-8').read(); i = p.index("s[:a] + '''") + len("s[:a] + '''"); s = s[:a] + p[i:p.index("''' + s[b:]")] + s[z:]
put("+ many('dreamF')", "+ many('dreamF') + many('dreamC')"); put("Dx = torch.cat([Dk, Dr])", "Dc = has('dreamC').nonzero()[:, 0]; Dx = torch.cat([Dk, Dr, Dc])"); put("(Dr, [('~', ND)])):", "(Dr, [('~', ND)]), (Dc, [('~', ND // 2), ('$', ND // 2)])):")
compile(s, 'home_life5.py', 'exec'); open(d + 'life_home/home_life5.py', 'w', encoding='utf-8', newline='\n').write(s); print('home_life5.py made from', own)
