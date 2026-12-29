"""seat maker, 12-30 05:20: the ear's exam again, with scissors that do not make likeness (align.py).  24 words drawn by lot, 14 people never heard, both kept out of every learning (scissors and ear).
Three words heard once each, by three people; one of them is said again by a fourth: which was it?  (guess .33)
Three questions side by side for every way of hearing:   true   the sayings as they are     false   sentences without the word, told that it is there (must be near .33: else the scissors make the answer)     true, its place slipped   the same window moved by a third of a second (what is left when the cut is wrong)
python exam2.py WAYS..        lines written before looking (05:14): false below .40; the learnt ear above .70 and .10 above the unlearnt one and above pitch only"""
import os, sys; os.environ['CUT'] = '2'; os.environ.setdefault('CPU', '1')
if os.environ['CPU'] == '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np, torch, hear as He; torch.set_num_threads(3); torch.set_grad_enabled(False); HERE = He.HERE
S0 = He.sounds(); P, L, W, WHO, ex, quiet, names, exw = S0; N = len(W); Fz = np.load(HERE + 'false2.npz')
def pics(wav, n):
    P_, L_ = np.zeros((len(n), 88, He.SIDE), np.float32), np.zeros(len(n), int)
    for j in range(len(n)): b = He.picture(wav[j, :max(n[j], 1600)] / 32768.); L_[j] = min(len(b), 88); P_[j, :L_[j]] = b[:88]
    return torch.from_numpy(P_), torch.from_numpy(L_)
Pf, Lf = pics(Fz['wav'], Fz['n']); Wf, WHOf = torch.from_numpy(Fz['word']), torch.from_numpy(Fz['who']); Sf = (torch.cat([P, Pf]), torch.cat([L, Lf]), torch.cat([W, Wf]), torch.cat([WHO, WHOf]), torch.cat([ex, torch.ones(len(Wf), dtype=torch.bool)]), torch.cat([quiet, torch.ones(len(Wf), dtype=torch.bool)]), names, exw); He.sounds = lambda: Sf
i_ = torch.where(ex & quiet)[0].numpy(); w_, p_ = W[i_].numpy(), WHO[i_].numpy(); wf, pf = Wf.numpy(), WHOf.numpy(); print('exam words', ' '.join(names[exw]), '| true sayings', len(i_), 'by', len(set(p_)), 'people | false', len(wf))
def three(A, wa, pa, B, wb, pb, n=12000, seed=2):      # A heard first, B heard again
    r = np.random.default_rng(seed); ba, bb = {w: np.where(wa == w)[0] for w in exw}, {w: np.where(wb == w)[0] for w in exw}; ok = [w for w in exw if len(set(pa[ba[w]])) >= 2 and len(set(pb[bb[w]])) >= 2]; h, own, per = [], [], {w: [] for w in ok}
    while len(h) < n:
        a = [ok[k] for k in r.permutation(len(ok))[:3]]; i = r.choice(ba[a[0]]); m = bb[a[0]][pb[bb[a[0]]] != pa[i]]
        if not len(m): continue
        j = r.choice(m); v = [float(B[j] @ A[x]) for x in (i, *[r.choice(ba[x]) for x in a[1:]])]; h.append(v[0] > max(v[1:])); own.append(v[0]); per[a[0]].append(h[-1])
    q = np.array([np.mean(x) for x in per.values()]); return f'{np.mean(h):.3f} (likeness {np.mean(own):+.2f}; worst word {q.min():.2f}, best {q.max():.2f})'
for how in sys.argv[1:]:
    z = He.codes(how); Zt, Zf = z[i_].numpy(), z[N:].numpy(); print(f'{how:22s} true {three(Zt, w_, p_, Zt, w_, p_)} | FALSE {three(Zf, wf, pf, Zf, wf, pf)} | true first, false again {three(Zt, w_, p_, Zf, wf, pf)}', flush=True)
