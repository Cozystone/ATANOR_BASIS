"""makes home_flock_twins.py from home_flock.py and home_life4.py from home_life3.py (seat life for ga, wall 3, 12-30 03:44).
Twins: TWINS copies in a row are one birth in one world: the same room at every visit, every room throwing the very same dice for all of them (each copy has its own room, made from the same seed), the same home to begin with.  Only the lot that picks the hand is their own.  The learning throws one dice for all copies as it always did (and with the rule 'plain' there is no dream).
The home '"': two of the three feed alike, nothing ever moves (ga's Pair).  The second world has the things one place round.
Kept at every part named in KEEPD: d{part}.pt the brains, s{part}.pt {'st', 'plays'}: how often red, blue, yellow were touched at home in that part."""
d = 'WORK/life_home/'
def make(src, dst, puts):
    s = open(d + src, encoding='utf-8').read()
    for a, c in puts: assert s.count(a) == 1, (src, s.count(a), a); s = s.replace(a, c)
    compile(s, dst, 'exec'); open(d + dst, 'w', encoding='utf-8', newline='\n').write(s); print(dst, 'made')
make('home_flock.py', 'home_flock_twins.py', [
    ("EACH, SAY = int(", "TW, PLAYS, KEEPD = int(os.environ['TWINS']), torch.zeros(M, 3), os.environ.get('KEEPD', '').split(','); EACH, SAY = int("),
    ("            for k in sorted(set(ks)):\n                ix = torch.tensor([i for i, x in enumerate(ks) if x == k]); w = I.WORLDS[k](len(ix), g, False);",
     "            for k, i_ in enumerate(ks):\n                k, ix = i_, torch.tensor([k]); w = I.WORLDS[k](1, torch.Generator(device=DEV).manual_seed(DICE * 1000003 + visit * 1009 + int(ix) // TW), False);"),
    ("Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard'])", "Z['role'].roll(int(ix) // TW, -1), Z['o'], Z['mean'], torch.tensor(Z['heard'])"),
    ("met = w.met; T_['looks'][ix] += 1;", "met = w.met; PLAYS[ix, met.clamp(min=0)] += (met >= 0).float(); T_['looks'][ix] += 1;"),
    ("; [v.zero_() for v in T_.values()]", "; [v.zero_() for v in T_.values()]; str(visit // EACH) in KEEPD and torch.save(dict(st=[x.clone() for x in st], plays=PLAYS.clone(), store=store.clone(), felt=felt.clone()), f\"{SAY}/s{visit // EACH}.pt\"); PLAYS.zero_()")])
make('home_life3.py', 'home_life4.py', [('home_flock.py', 'home_flock_twins.py')])
