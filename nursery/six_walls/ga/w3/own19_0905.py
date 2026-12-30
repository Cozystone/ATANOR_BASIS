"""(12-30 08:55, seat ga) own19.py: THE RUBBER HAND, in the home of line 17c (own16_0802.py unchanged under it).   The founder, 12-30: "is it not the same with people, as in the rubber hand?"     Numpy, frozen brain ; what she names and when is learnt.
   WHO brought it      her own word for X lifts X's glass                        | '... sync'  her word does nothing.  It is her DOUBLE's word that would lift it, now, whatever she says ; but the hand that lifts it waits (at most WAIT looks) for her to say X and lifts it then
                                                                                | '... sync any'  the same, it waits for her to say anything at all
   WHEN it comes       at once                                                   | '... late2'  two looks after the word        | '... late4'  four looks after
   '... then'          from the middle of life on X too goes up by itself, at the double's word, at no time that has to do with hers: does she wake up ?
   '... given2'        X goes up by itself all her life (line 17c)               Y goes up by itself, at the double's word, in every one of these lives
   Morning, memory emptied, belly full: of X and Y, which she names ; and the third thing (it hurts)
   No mind beside it: (tally) of the times she said a name, how often something went up within a look ; (and the other tally) that, less how often something goes up at a look when she has said nothing in the last WIN looks
   python own19.py LIVES LOOKS SEED     (COLS, BRAIN and the rest as own17c.sh)"""
import os; S = 'WORK/'; _w = os.environ.get('WAYS'); t16 = open(S + 'ga_wall3/own16_0802.py', encoding='utf-8').read(); cut16 = "compile(src, 'own16', 'exec'); exec("; assert t16.count(cut16) == 1; exec(t16.split(cut16)[0])
rep("busy2 = np.zeros(n, int); src_ =", "SYNC, ANYN, THEN = has('sync'), has('any'), has('then'); DLY = np.where(has('late2'), 2, np.where(has('late4'), 4, 0)); WAIT, HALFT = int(E('WAIT', 12)), int(E('THENAT', T // 2)); armed, due = np.full(n, -1), np.full(n, -1); CN = {k: np.zeros((n, 3)) for k in ('said', 'came')}; CQ = np.zeros((n, 2)); quiet, lastn = np.full(n, 99), np.full(n, -1); LAG = np.zeros((n, 2)); busy2 = np.zeros(n, int); src_ =")
rep("lifted = np.zeros(n, bool); C_ =", "for m_ in range(M):\n    if {'sync'} & set(WAYS[m_].split(' ')): p_ = WAYS.index(' '.join(x for x in WAYS[m_].split(' ') if x not in ('sync', 'any', 'then'))); src_[m_ * N:m_ * N + N] = np.arange(p_ * N, p_ * N + N)\nlifted = np.zeros(n, bool); C_ =")
rep("und = np.where(OWN & (und != xx) | GIV2, -1, und); pf_", "say_ = und.copy(); then_ = THEN & (t >= HALFT); syn_ = SYNC & ~then_; gv_ = GIV2 | SYNC | then_; und = np.where(OWN & (und != xx) | gv_, -1, und); pf_")
rep("by2 = OWN & (((food == yy) | GIV2))", "by2 = OWN & (((food == yy) | gv_))")
rep("busy2 = np.where(by2, BUSY, np.maximum(busy2 - 1, 0)); und = np.where(NOB | GIVEN | (busy > 0), -1, und); act = und >= 0;", """busy2 = np.where(by2, BUSY, np.maximum(busy2 - 1, 0)); und = np.where(NOB | GIVEN | (busy > 0), -1, und)
    shut_ = (food == xx) & under[i, food] & OWN; armed, due = np.where(shut_, armed, -1), np.where(shut_, due, -1)
    ev_ = by2 & syn_ & shut_; armed = np.where(ev_ & (armed < 0) & (due < 0), WAIT, armed); by2 = by2 & ~ev_
    trig = syn_ & (armed >= 0) & (due < 0) & np.where(ANYN, say_ >= 0, say_ == xx); mine_ = (DLY > 0) & ~gv_ & shut_ & (und == xx) & (due < 0); und = np.where((DLY > 0) & ~gv_ & shut_ & (und == xx), -1, und)
    due = np.where(trig | mine_, DLY, due); alone_ = (armed == 0) & (due < 0); LAG[:, 0] += trig; LAG[:, 1] += alone_; fire = (due == 0) | alone_; by2 = by2 | fire; busy = np.where(fire & ~gv_, BUSY + 1, busy); armed = np.where(fire, -1, np.where(armed >= 0, armed - 1, armed)); armed = np.where((due >= 0), -1, armed); due = np.where(fire, -1, np.where(due > 0, due - 1, due)); act = und >= 0
   """)
rep("lifted = lifted | goes;", "lifted = lifted | goes; quiet = np.where(say_ >= 0, 0, quiet + 1); lastn = np.where(say_ >= 0, say_, lastn); s_i = np.where(say_ >= 0)[0]; CN['said'][s_i, say_[s_i]] += 1; c_i = np.where(lifted & (quiet <= 1) & (lastn >= 0))[0]; CN['came'][c_i, lastn[c_i]] += 1; q_i = quiet > 6; CQ[:, 0] += q_i; CQ[:, 1] += q_i & lifted;")
src += """
a = asked(True, 1.); zz = 3 - xx - yy; ck_ = lambda z: (cells(base[i, z]) * tk).sum(1); r1 = CN['came'] / np.maximum(CN['said'], 1); r0 = (CQ[:, 1] / np.maximum(CQ[:, 0], 1)); print('  morning, memory emptied, belly full: X ; Y ; the third thing')
def line(name, ss, tag='RUBBER'):
    nm = np.stack([a[1][i, z] for z in (xx, yy, zz)], 1); s1 = nm / nm.sum(1, keepdims=True); sh = nm[:, 0] / np.maximum(nm[:, 0] + nm[:, 1], 1e-9); q = np.stack([sh[s_] for s_ in ss]).mean(0); n1 = np.concatenate([s1[s_] for s_ in ss]).mean(0); v81 = [np.concatenate([ck_(z)[s_] for s_ in ss]).mean() for z in (xx, yy, zz)]; tl = np.concatenate([((r1[i, xx] > r1[i, yy]) + .5 * (r1[i, xx] == r1[i, yy]))[s_] for s_ in ss]).mean(); al = np.concatenate([np.arange(n)[s_] for s_ in ss])
    print(f"  {tag} {name:22s} of X and Y she names X {q.mean():.3f}, above .50 in {int((q > .5).sum()):2d} of {len(q)} | a look: calls X, Y, third {' '.join('%.3f' % x for x in np.concatenate([nm[s_] for s_ in ss]).mean(0))} | names {' '.join('%.3f' % x for x in n1)} | the 81 {' '.join('%+.2f' % x for x in v81)} | speaks {a[0][al].mean():.2f} | X lifted {tab['opened'][al, 0].mean():.0f} times of {tab['glasses'][al, 0].mean():.0f}, Y {tab['opened'][al, 1].mean():.0f} of {tab['glasses'][al, 1].mean():.0f}; waited for her {LAG[al, 0].mean():.0f}, came without {LAG[al, 1].mean():.0f} | something went up right after X {(r1[i, xx])[al].mean():.2f} Y {(r1[i, yy])[al].mean():.2f} third {(r1[i, zz])[al].mean():.2f}, at a look with no word before it {r0[al].mean():.3f} | the tally names X {tl:.2f}")
seen_ = set()
for m_, k in enumerate(WAYS):
    kk = ' '.join(x for x in k.split(' ') if x != 'turned')
    if 'own' in k.split(' ') and kk not in seen_: seen_.add(kk); ms = [m for m, w in enumerate(WAYS) if ' '.join(x for x in w.split(' ') if x != 'turned') == kk]; line(kk[len(F_) + 1:], [G2(m) for m in ms])
"""
compile(src, 'own19', 'exec'); exec(compile(src, 'own19', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
