p = 'roomLot.py'; s = open(p, encoding='utf-8').read(); R = lambda a, b: (_ for _ in ()).throw(AssertionError(a[:60])) if s.count(a) != 1 else s.replace(a, b)
s = R('''told = True: every clue''', '''    'Ⓑ'     the lottery with a sixth clue (asked for by the seat of speech): B, the sound of the look BEFORE; now another sounds, so it must have been held.  Pairs BS BC BP: circled 10 11 12
    'Ⓦ'     two words: the sound before says which colour, the sound now says which shape; one thing has both, one only the colour, one only the shape.  Three of the nine word pairs are never heard before look 40 (s.fresh)
    kind(seed, table)      an endless source of new kinds (for the seat that watches growth): which clues count, the looks and the sounds are the kind's own and the same at every visit; with table=True also what goes with what.  Returns the key of the room
told = True: every clue''')
s = R("S, C, P, L_, N_, O = range(6); LET = 'SCPLN'", "S, C, P, L_, N_, B_, O = range(7); LET = 'SCPLNB'")
s = R("LIVED = [p for p in PAIRS if p not in HELD]\n", "LIVED = [p for p in PAIRS if p not in HELD]; BEFORE = [(S, B_), (C, B_), (P, B_)]; ALL = PAIRS + BEFORE\n")
s = R("bag = None      # one: share of lives with a single clue; bag: the pairs drawn from", "bag = None; held = HELD; own = None      # one: share of lives with a single clue; bag: the pairs drawn from; held: the pairs of the exam form; own: what a kind keeps for itself (pair, codes, table)")
s = R("[s.only] if s.only else HELD if s.hid else", "[s.only] if s.only else s.held if s.hid else")
s = R("s.still = s.ri(3, n, 4); s.right = []\n", "s.still = s.ri(3, n, 4); s.right = []; s.prev = s.ri(3, n)\n        if s.own: s.shape, s.colour, s.codes = (x.expand(n, 3, -1) for x in s.own[:3]); s.tab = s.tab if s.own[3] is None else s.own[3].expand(n, 3)\n")
s = R("snd[:, None, None].expand(n, m, 3), torch.zeros_like(pl)], 0)", "snd[:, None, None].expand(n, m, 3), s.prev[:, None, None].expand(n, m, 3), torch.zeros_like(pl)], 0)")
s = R("s.cue = val[:5, i, j].permute(1, 2, 0)      # n, thing, clue", "s.cue = val[:6, i, j].permute(1, 2, 0); s.prev = snd      # n, thing, clue")
s = R('''CIRC = '①②③④⑤⑥⑦⑧⑨'; CIRC1''', '''class Words(I.Base):
    hold = True
    def start(s):
        n = s.n; s.t1, s.t2 = PERM3[s.ri(6, n)], PERM3[s.ri(6, n)]; s.shape, s.colour = frame(s, 3, 4) * .7, frame(s, 3, 4) * .7; s.codes = 1.2 * frame(s, 3, W); s.shift = s.ri(3, n); s.good = .16 + .1 * s.r(n); s.bad = .06 + .08 * s.r(n); s.drain = .03 + .02 * s.r(n); s.prev = s.ri(3, n); s.right, s.fresh = [], []
    def sense(s):
        n, i = s.n, s.i; snd = s.ri(3, n); late = s.t >= 40 or not s.hold; bad = (snd - s.prev) % 3 == s.shift; snd = snd if late else torch.where(bad, (s.prev + s.shift + 1 + s.ri(2, n)) % 3, snd); bad = (snd - s.prev) % 3 == s.shift
        c_, s_ = s.t1[i, s.prev], s.t2[i, snd]; c2, s2 = (c_ + 1 + s.ri(2, n)) % 3, (s_ + 1 + s.ri(2, n)) % 3; o = s.order(); sh, co = torch.stack([s_, s_, s2], 1).gather(1, o), torch.stack([c_, c2, c_], 1).gather(1, o)
        s.cue = torch.stack([sh, co, torch.arange(3, device=DEV).expand(n, 3), torch.zeros_like(sh), snd[:, None].expand(n, 3), s.prev[:, None].expand(n, 3)], 2); s.prev = snd; s.look = torch.cat([s.shape[i[:, None], sh], s.colour[i[:, None], co]], 2); s.lamp = torch.zeros(n, device=DEV); s.sound = s.codes[i, snd]
        ok = o == 0; s.v = torch.where(ok, s.good[:, None], -s.bad[:, None]); s.best = ok.float().argmax(1); s.fresh.append(bad if s.t >= 40 else torch.zeros_like(bad)); s.probe = torch.full((n,), s.t >= 32, device=DEV)
    step = Lot.step
I.WORLDS['Ⓦ'] = Words; I.FLOOR['Ⓦ'] = .5
def kind(seed, table=True, told=False):
    import random; r = random.Random(seed); g = torch.Generator().manual_seed(seed); q = lambda d: torch.linalg.qr(torch.randn(d, 3, generator=g))[0].T.to(DEV); pr = r.choice(ALL + ONES); key = chr(0xE000 + 2 * (seed % 3000) + int(table)); tab = PERM3[r.randrange(6)] if table else None
    I.WORLDS[key] = type(f'Kind{seed}_{NAME(pr)}', (Lot,), dict(only=pr, told=told, own=(q(4) * .7, q(4) * .7, 1.2 * q(W), tab))); I.FLOOR[key] = 1 / 3; return key
CIRC = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫'; CIRC1''')
s = R("for k_, p_ in list(zip(CIRC, PAIRS)) +", "for k_, p_ in list(zip(CIRC, ALL)) +")
s = R("I.WORLDS['Ⓐ'] = Lot; I.FLOOR['Ⓐ'] = 1 / 3\n", "I.WORLDS['Ⓐ'] = Lot; I.FLOOR['Ⓐ'] = 1 / 3\nclass LotB(Lot): bag = LIVED + [(S, B_), (P, B_)]; held = HELD + [(C, B_)]\nI.WORLDS['Ⓑ'] = LotB; I.FLOOR['Ⓑ'] = 1 / 3\nTABLES = ALL + ONES; NT = len(TABLES)\n")
s = R("RULES = [(p, t) for p in PAIRS + ONES for t in", "RULES = [(p, t) for p in ALL + ONES for t in")
s = R("s.T = torch.zeros(n, 12, 9, 2, device=DEV); s.E = torch.zeros(n, 12, device=DEV); s.own = torch.tensor([[(PAIRS + ONES).index(p) for p, _ in RULES]], device=DEV)", "s.T = torch.zeros(n, NT, 9, 2, device=DEV); s.E = torch.zeros(n, NT, device=DEV); s.own = torch.tensor([[TABLES.index(p) for p, _ in RULES]], device=DEV)")
s = R("for a, b in PAIRS + ONES], 1)      # n, 12 tables, 3 things", "for a, b in TABLES], 1)      # n, tables, 3 things")
s = R("me = torch.tensor([(PAIRS + ONES).index(tuple(x))", "me = torch.tensor([TABLES.index(tuple(x))")
s = R("s.T[i[:, None, None], torch.arange(12, device=DEV)[None, :, None], s.at]", "s.T[i[:, None, None], torch.arange(NT, device=DEV)[None, :, None], s.at]")
s = R("if s.how == 'one clue': err[:, :9] = 99.", "if s.how == 'one clue': err[:, :len(ALL)] = 99.")
s = R("torch.where(torch.arange(12, device=DEV)[None] == me[:, None], 0., 99.)", "torch.where(torch.arange(NT, device=DEV)[None] == me[:, None], 0., 99.)")
s = R("t = torch.arange(12, device=DEV); s.E +=", "t = torch.arange(NT, device=DEV); s.E +=")
s = R("def price(n=3000, T=64, seed=5, hid=True, only=None, told=False, minds=", "def price(n=3000, T=64, seed=5, hid=True, only=None, told=False, room=None, minds=")
s = R("w = Lot(n, torch.Generator(device=DEV).manual_seed(seed), hid) if only is None else", "w = (room or Lot)(n, torch.Generator(device=DEV).manual_seed(seed), hid) if only is None else")
s = R("    for hid in (False, True):\n        for k, v in price(hid=hid).items(): print('never lived pairs' if hid else 'lived lots       ',", "    for hid, rm in ((False, Lot), (True, Lot), (True, LotB)):\n        for k, v in price(hid=hid, room=rm).items(): print(rm.__name__, 'never lived pairs' if hid else 'lived lots       ',")
s = R("    for p in PAIRS + ONES: r = price(1500,", "    for p in ALL + ONES: r = price(1500,")
open(p, 'w', encoding='utf-8').write(s)
