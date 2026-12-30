"""makes kinds_break.py out of speech's kinds_life5.py (12-30 10:50, seat na ; the original is not touched).  What is added:
   the FOOD exam is asked of the same child four ways: as she stands | her eye put back as at birth, all else kept | only her eye kept, all else as at birth | a perfect eye put in (only the half that is the kind) ; and what a rule without a brain says with her eye: go to what looks most like what fed me
   every single question is kept (how likely she goes to SAME, LIKE, stranger, how likely she rests ; how near the new values lie to any value this life has met before)
   FLIP=1: which half is the kind is drawn anew at every door (nothing is common to the homes: nothing may be carried over)      LOT=1: which half is the kind is drawn by lot, not by the number of the child"""
S = 'WORK/'; s = open(S + 'mouth/kinds_life5.py', encoding='utf-8').read()
def put(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
put("shape_is = np.arange(N) % 2 == 1;", "lot_ = np.random.RandomState(SEED + 5); shape_is = lot_.rand(N) < .5 if E('LOT', '0') == '1' else np.arange(N) % 2 == 1;")
put("    if h_ == SWAP: shape_is = ~shape_is\n", "    if h_ == SWAP: shape_is = ~shape_is\n    if E('FLIP', '0') == '1': shape_is = lot_.rand(N) < .5\n    global PASTK; PASTK = np.concatenate([PASTK, kinds, others], 1)\n")
put("h_ = 0\nstore = np.full(n, .7, f32)", "h_ = 0; PASTK = np.zeros((N, 0, 4))\nstore = np.full(n, .7, f32)")
put("    B, rs = keep, rs0; Lk = B['L'] @ same(TURN)", """    B, rs = keep, rs0; asked(age); Lk = B['L'] @ same(TURN)""")
put("# ---- her life\n", """ITEMS = []; VAR = ('as she stands', 'eye as at birth', 'only her eye', 'a perfect eye'); BORN = {a: cp(b) for a, b in B.items()}
def asked(age):      # (na) the food question alone, the same questions for every way and every kind of asking
    global B, rs
    keep, rs0 = B, rs; rs = np.random.RandomState(SEED + 77777 + age); none = np.full(n, -1); no = np.zeros(n, bool); z8, z9 = np.zeros((n, 8), f32), REST[:, 8:]; hungry = np.full(n, .4, f32); u = lambda: same(rs.rand(N)); half = np.where(shape_is[:, None], np.array([0.] * 4 + [1.] * 4)[None], np.array([1.] * 4 + [0.] * 4)[None]) * 2 ** .5; perfect = same(np.einsum('nji,nj,njk->nik', TURN.transpose(0, 2, 1), half, TURN.transpose(0, 2, 1)))
    for g in range(ASK):
        k, o = apart(rs, 3, .5, kinds), apart(rs, 3, .5, others); jj = rs.rand(N, KT).argsort(1)[:, :4]; oth = look(kinds[np.arange(N)[:, None], jj], others[np.arange(N)[:, None], rs.rand(N, KT).argsort(1)[:, :4]]); e1 = look(k[:, :1], o[:, :1]); three = look(k, np.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); pl = rs.rand(N, 3).argsort(1); X3 = same(three[np.arange(N)[:, None], pl]); h = same(rs.randint(0, 3, N)); first = oth[:, :3].copy(); first[np.arange(N), h[:N]] = e1[:, 0]; X1, X2 = same(first), same(oth[:, 1:]); us = [u() for _ in range(5)]; st_ = rs.get_state(); got = np.zeros((5, 4, n))
        near = lambda v: np.einsum('nd,nmd->nm', v, PASTK).max(1) if PASTK.shape[1] else np.full(N, -1.)
        for x, nm in enumerate(VAR):
            rs.set_state(st_); B = {a: cp(b) for a, b in (BORN if x == 2 else keep).items()}; B['pend'] = np.zeros((n, 8)); B['L'] = np.repeat(np.eye(8)[None], n, 0) if x == 1 else keep['L'].copy() if x == 2 else perfect.copy() if x == 3 else B['L']
            if x == 0: V3, v1 = see(X3), see(same(e1[:, 0])); r_ = (V3 * v1[:, None]).sum(2).argmax(1); [got[4].__setitem__((c,), (r_ == (same(pl) == c).argmax(1)).astype(float)) for c in range(3)]
            fl = np.concatenate([E4[h], E4[h], np.full((n, 1), 3.)], 1); look_at(X1, hungry, none, no, same(e1[:, 0]), fl, us[0]); look_at(X2, hungry, none, no, z8, z9, us[1]); look_at(X2, hungry, none, no, z8, z9, us[2]); look_at(X2, hungry, none, no, z8, z9, us[3]); _, pr = look_at(X3, hungry, none, no, z8, z9, us[4])
            for c in range(3): got[x, c] = pr[i, (same(pl) == c).argmax(1)]
            got[x, 3] = pr[:, 3]
        ITEMS.append(dict(age=age, home=age // T1, got=got.reshape(5, 4, M, N).astype(np.float32), same_near=near(k[:, 0]), like_near=near(k[:, 1]), half=shape_is.copy()))
    B, rs = keep, rs0
# ---- her life
""")
put('open(S_ + f"mouth/klife5_{BRAIN}_{SEED}{E(\'TAG\', \'\')}.json", \'w\')', 'open(S_ + f"na_check/kb_{BRAIN}_{SEED}{E(\'TAG\', \'\')}.json", \'w\')')
s += """
np.savez_compressed(S_ + f"na_check/kb_{BRAIN}_{SEED}{E('TAG', '')}.npz", got=np.stack([x['got'] for x in ITEMS]), home=np.array([x['home'] for x in ITEMS]), same_near=np.stack([x['same_near'] for x in ITEMS]), like_near=np.stack([x['like_near'] for x in ITEMS]), half=np.stack([x['half'] for x in ITEMS]), ways=np.array(WAYS), bel=bel / Qn, eat=eat / Qn, eye=B['L'].reshape(M, N, 8, 8), last_half=shape_is)
"""
import ast; ast.parse(s); open(S + 'na_check/kinds_break.py', 'w', encoding='utf-8', newline='\n').write(s); print('made', len(s))
