"""pair_three -> pair_push (12-30 07:35, seat na): the push knows folded voices (LPS~64).   python give_push.py      (from na_check)
   What the push needs of a voice is only how like two touches, or a question and a touch, are in its cells.  For a plain product of senses that is the product of the likenesses, sense by sense; for a folded one the cells themselves are laid out (always by the same lots as in life, J.fold) and multiplied.
   kept_board.py (seat of memory) has a board of its own, which starts from the memory of then: fold_kept(KB) gives it the same knowledge, in this process only."""
import os, shutil
OLD = """    for v, x in enumerate(PAT):
        G, H_ = 1., 1.
        for c in x: G, H_ = G * TT[c], H_ * TA[c]
"""
NEW = """    for v, y in enumerate(PAT):
        x, _, w_ = y.partition('~'); G, H_ = 1., 1.
        if w_:      # a folded voice: its cells laid out
            five = lambda z_: z_ if z_.dim() == 5 else z_[:, :, :, None]; u, a = touch[x[0]], five(ask[x[0]])
            for c in x[1:]: u = (u[..., None] * touch[c][..., None, :]).flatten(-2); a = (a[..., None] * five(ask[c])[..., None, :]).flatten(-2)
            u, a = fold(y, u), fold(y, a); G, H_ = u @ u.transpose(2, 3), torch.einsum('mbtkc,mbsc->mbtks', a, u)
        else:
            for c in x: G, H_ = G * TT[c], H_ * TA[c]
"""
def fold_kept(KB, J):      # the same for the board that starts from a kept memory
    src = open(KB.__file__, encoding='utf-8').read(); i = src.index('def board_of(J):'); t = src[i:src.index('\ndef use(E, J):')]; ind = '    '
    a = ''.join(ind + l + '\n' for l in OLD.rstrip('\n').split('\n')); b = ''.join(ind + l + '\n' for l in NEW.rstrip('\n').split('\n')); assert t.count(a) == 1, 'kept_board.py has changed'; t = t.replace(a, b)
    a = "                S0 = start['board'][..., CUT[v]:CUT[v + 1]].float(); u, a = touch[x[0]], ask[x[0]]\n"; assert t.count(a) == 1; i = t.index(a); j = t.index("                a = a if a.dim() == 5 else a[:, :, :, None]; new = post"); body = t[i + len(a):j]
    t = t[:i] + "                S0 = start['board'][..., CUT[v]:CUT[v + 1]].float()\n                if not w_:\n                    u, a = touch[x[0]], ask[x[0]]\n" + ''.join('    ' + l + '\n' for l in body.rstrip('\n').split('\n')) + t[j:]
    G_ = dict(KB.__dict__); G_['fold'] = J.fold; exec(compile(t, 'kept_board_folded', 'exec'), G_); KB.board_of = G_['board_of']; return KB
if __name__ == '__main__':
    os.makedirs('pair_push', exist_ok=True)
    for f in os.listdir('pair_three'): os.path.isfile(f'pair_three/{f}') and shutil.copy(f'pair_three/{f}', f'pair_push/{f}')
    e = open('pair_three/engine.py', encoding='utf-8', newline='').read(); nl = '\r\n' if '\r\n' in e else '\n'; o, n = OLD.replace('\n', nl), NEW.replace('\n', nl); assert e.count(o) == 1, e.count(o); e = e.replace(o, n)
    p = open('pair_three/plain_5.py', encoding='utf-8').read(); i = p.index('FOLDS = {}'); j = p.index('\n', p.index("    v = u @ FOLDS[y].to(u.dtype);")); FOLD = p[i:j + 1]
    k = 'def board(JL, X, tau, pace, EL, left):'; assert e.count(k) == 1; e = e.replace(k, FOLD.replace('\n', nl) + k); compile(e, 'engine', 'exec'); open('pair_push/engine.py', 'w', encoding='utf-8', newline='').write(e); print('pair_push written'); print(FOLD[:300])
