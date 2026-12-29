# seat life, 12-30 08:40, the lead's word of 08:37: the mindless rule, raised as far as what ga found in the child after a day ('two are empty, so the third'), so that the comparison is fair
D = 'WORK/life_home/'
def patch(name, pairs):
    s = open(D + name, encoding='utf-8').read()
    for a, b in pairs: assert s.count(a) == 1, (name, s.count(a), a[:90]); s = s.replace(a, b)
    compile(s, name, 'exec'); open(D + name, 'w', encoding='utf-8', newline='\n').write(s); print(name, 'ok')
patch('one_child.py', [
 ("s.lastf, s.kind, s.way = z().long() - 1, z().long() - 1, z(), torch.arange(K, device=s.dev).repeat(s.N, 1), z().long() + 1;", "s.lastf, s.kind, s.way = z().long() - 1, z().long() - 1, z(), torch.arange(K, device=s.dev).repeat(s.N, 1), z().long() + 1; s.empt, s.hurt = z(K, ).bool(), z().long() - 1;"),
 ("what learning that order could give at most) ;", "what learning that order could give at most ; 5 (the lead, 08:37) stays with what feeds, and when that is empty leaves out what it has found empty since its last meal: two empty, so the third ; of two that are left not the one that hurt last ; what its hand slides off tells it nothing ; 6 as 5, and what its hand slides off is what feeds: in that home a glass never stands over anything else) ;"),
 ("s.know = torch.where(ate, e_, torch.where(met & (e_ == s.know),", "s.tried(L, met, e_, ate); s.know = torch.where(ate, e_, torch.where(met & (e_ == s.know),"),
 ("    def wants(s, L):", """    def tried(s, L, met, e_, ate):      # no brain, 5 and 6: what has been found empty since the last meal, and what hurt last
        hot = lambda x: torch.nn.functional.one_hot(x, K).bool(); s.empt = (s.empt | hot(e_) & met[:, None]) & ~ate[:, None]; s.empt = torch.where(s.empt.all(1)[:, None], hot(e_), s.empt); s.hurt = torch.where(met & (L.sav < 0), e_, s.hurt); slid = (L.a < K) & ~met & (s.dull == 6); s.empt = torch.where(slid[:, None], ~hot(L.a.clamp(max=K - 1)), s.empt)
    def wants(s, L):"""),
 ("return torch.where((s.dull > 2)[:, None], lg2, lg)", "left = K - s.empt.sum(1); lg5 = torch.cat([torch.where((s.lastf > 0)[:, None] & ~s.empt.any(1)[:, None], one(s.last) * 4, -4. * s.empt.float() - 2. * (one(s.hurt) * ~s.empt) * (left > 1)[:, None]), torch.full_like(full, -9.)[:, None]], 1); lg2 = torch.where((s.dull > 4)[:, None], lg5, lg2); return torch.where((s.dull > 2)[:, None], lg2, lg)"),
])
patch('make_flock5.py', [
 ("n3_, n4_ = mark('ONELINE'), mark('KNOWS'); me.dull = None if all(x is None for x in (n1_, n2_, n3_, n4_)) else sum(j_ * x.long() for j_, x in ((1, n1_), (2, n2_), (3, n3_), (4, n4_)) if x is not None)", "n3_, n4_ = mark('ONELINE'), mark('KNOWS'); n5_, n6_ = mark('LEFTONE'), mark('LEFTGLASS'); me.dull = None if all(x is None for x in (n1_, n2_, n3_, n4_, n5_, n6_)) else sum(j_ * x.long() for j_, x in ((1, n1_), (2, n2_), (3, n3_), (4, n4_), (5, n5_), (6, n6_)) if x is not None)"),
 ("zip('ⓓⓑⓛⓠⓝⓞⓢⓡ', ('DEAF', 'BLANK', 'LOT', 'BARE', 'NOBRAIN', 'NOBRAIN2', 'ONELINE', 'KNOWS'))", "zip('ⓓⓑⓛⓠⓝⓞⓢⓡⓣⓤ', ('DEAF', 'BLANK', 'LOT', 'BARE', 'NOBRAIN', 'NOBRAIN2', 'ONELINE', 'KNOWS', 'LEFTONE', 'LEFTGLASS'))"),
])
