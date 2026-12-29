"""If the home's ear is changed for the maker's one ear, does the child still come when called, and does she find the names again?  (12-30 06:05, speech; asked by the maker)     python newear.py COPIES SEED [LOOKS]
Copies of the child of the home live LOOKS (600) looks more with the OLD ear (names told at touches); then the ear is changed and nothing else.   Called by name, belly full, lamp on: does she go to the called one (share of her leaning to the three things, lot .33), does she come at all.
  old      eight directions by lot, less the usual sound of her home, x 1.4                (the ear as it is)
  new      one_ear.hear(shape 128) x 1.4                                                 (the maker's; its own mean is taken off inside)
  new home the same eight lines, but less what is usual in HER home (one voice), x 1.4
  strange  the old ear, but three words she has never heard for the three things: what a wholly new name costs
then each thing is touched and named again once, 3, 10, 30 times (hands led, in chance order), and she is called again.  SAYS: hearing turned round, the word she would say is right, of twelve."""
import os, sys; N_, SEED_, T_ = int(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '600'; os.environ.update(NAMES='sheet', FIRM='.2', TAG='newear', GR='heard'); sys.argv = ['x', 'home', str(N_), T_, SEED_]
exec(open('WORK/mouth/life_np.py', encoding='utf-8').read()); print()
q = U.spec_from_file_location('one_ear', S_ + 'maker/ear/one_ear.py'); sys.path.append(S_ + 'nursery/body'); O1 = U.module_from_spec(q); q.loader.exec_module(O1); X128 = np.stack([np.stack([Ea.shape(Ea.load(f)) for f in sorted(glob.glob(S_ + f'nursery/body/ear/v2_w{w}_p*.wav'))]) for w in (0, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11)]); f8 = np.load(S_ + 'maker/ear/one_ear.npz'); Zr = (X128 - f8['mean']) @ f8['lines']; three = Zr[:3].mean((0, 1))
EARS = {'old': un(X128 @ Ea.MIX[:, :8] - OFF), 'new': un(O1.hear(X128)), 'new home': un(Zr - three * 60 / 80), 'strange': un(X128 @ Ea.MIX[:, :8] - OFF)[[3, 4, 5, 0, 1, 2, 6, 7, 8, 9, 10, 11]]}
for k, x in EARS.items(): W_ = unit(x.mean(1)); L = W_ @ W_.T; print(f'{k:9s} likeness of two recordings of a word {np.mean([unit(x[w, a]) @ unit(x[w, b]) for w in range(12) for a in range(9) for b in range(a)]):.2f}, of her three names to each other {np.mean([L[0, 1], L[0, 2], L[1, 2]]):.2f}, of two words at most {(L - 9 * np.eye(12)).max():.2f} | the same three words, old ear and this one {np.mean([unit(EARS["old"][w].mean(0)) @ W_[w] for w in range(3)]):.2f}')
O6 = np.array(list(itertools.permutations(range(3)))); B_ = base
def called(sts, X, belly=1.):      # n copies x 12 words -> to: n x 12 x 3 (mean over the six orders), one recording a copy
    fl = np.zeros((n, 17), f32); fl[:, 11] = fl[:, 15] = 1.; to = np.zeros((n, 12, 3)); q_ = np.repeat(np.arange(n), 12); v_ = np.random.RandomState(3).randint(6, 9, (n, 12)); snd_ = X[np.arange(12)[None], v_].reshape(-1, 8)
    for oo in O6:
        lk = B_[np.arange(n)[:, None], np.repeat(oo[None], n, 0)]; port['LAMP'] = 1.; lg, _ = beat(lk[q_], np.full(n * 12, belly, f32), snd_, fl[q_], tuple(x[q_] for x in sts)); port['LAMP'] = 0.; p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); to += np.stack([(p[:, :3] * (oo[None] == k)).sum(1) for k in range(3)], 1).reshape(n, 12, 3) / 6
    sh = to / to.sum(2, keepdims=True); return np.mean([sh[:, k, k].mean() for k in range(3)]), np.mean([to[:, k].sum(1).mean() for k in range(3)]), float((sh.argmax(1) == np.arange(3)).mean())
f_ = lambda r: f'goes to it {r[0]:.2f}, comes {r[1]:.2f}, says {r[2]:.2f}'
print(f'{n} copies after {T} looks with the old ear, called by recordings 6..8'); r2 = np.random.RandomState(11)
for k, X in EARS.items():
    s_, fe, sto = tuple(x.copy() for x in st), felt.copy(), store.copy(); out = ['at once: ' + f_(called(s_, X))]; done_ = 0
    for rounds in (1, 3, 10, 30):
        for _ in range(rounds - done_):
            order = r2.rand(n, 3).argsort(1)
            for c_ in range(3):      # she touches one (hand led), and at the next look its name sounds
                oo = r2.rand(n, 3).argsort(1); lk = B_[np.arange(n)[:, None], oo]; th_ = order[:, c_]; _, s_ = beat(lk, sto, np.zeros((n, 8), f32), fe, s_); pos_ = (oo == th_[:, None]).argmax(1); dv_ = PAY[(th_ - food) % 3].astype(f32); E4 = np.eye(4, dtype=f32)[pos_]; fe = np.concatenate([lk[np.arange(n), pos_], E4, E4, dv_[:, None] * 10], 1).astype(f32); _, s_ = beat(lk, sto, X[th_, r2.randint(0, 6, n)], fe, s_); fe = np.zeros((n, 17), f32); fe[:, 11] = fe[:, 15] = 1.
        done_ = rounds; out.append(f'{rounds}x: ' + f_(called(s_, X)))
    print(f'{k:9s}', ' | '.join(out), flush=True)
