"""seat maker, 12-30: the eyes, the finders and the hands that grew up inside one life (one_life.py), taken out and asked alone, beside the ones taught apart.   python grown.py life_TAG.pt ..     (on the processor)
eye: three things on a table that wears any cloth, then moved, turned and up to a second on: which is which (exam films; tables found by find_2)      finder: exam tables with cloths of three kinds (checks: never met), flat pictures among the things      hand: 256 tables, things found by the old rule on bare wood, reach for one by lot: is it met first?"""
import sys, os; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; sys.path[:0] = [HERE, HERE + '../eye']; ARG = sys.argv[1:]; os.environ['CPU'] = '1'
import numpy as np, torch, time; from torch.nn import functional as F; import eye as Ey, find as Fd, hand as Hd, arms as A
torch.set_num_threads(4); torch.set_grad_enabled(False); Z = np.load(HERE + 'table_ce.npz'); C, ok = torch.from_numpy(Z['C']), torch.from_numpy(Z['ok']).all(2)
def which(e, scenes=1):
    z = e(Ey.pic(C.reshape(-1, 24, 24, 3))).view(*C.shape[:3], 8); r = []
    for u in range(C.shape[1] - 1):
        m = ok[:, u] & ok[:, u + 1]; a, b = z[m, u], z[m, u + 1]
        if scenes == 3: k = torch.arange(len(a)); q = lambda x: torch.stack([x[(k + 7 * j) % len(k), j] for j in range(3)], 1); a, b = q(a), q(b)
        r.append((torch.einsum('fid,fjd->fij', b, a).argmax(2) == torch.arange(3)).float().mean(1))
    return float(torch.cat(r).mean())
if __name__ == '__main__':
    def plain_eye(k): e = Ey.Eye(); e.load_state_dict(torch.load(Ey.HERE + k, weights_only=True, map_location='cpu')); return e.eval()
    def one_eye(sd, i, N):
        e = Ey.Eye(); s = e.state_dict()
        for a, b in ((0, 0), (2, 2), (4, 4), (6, 7), (8, 9)):
            w = sd[f'see.{a}.weight']; w = w.view(N, len(w) // N, *w.shape[1:])[i]; s[f'see.{b}.weight'] = w.reshape(s[f'see.{b}.weight'].shape); s[f'see.{b}.bias'] = sd[f'see.{a}.bias'].view(N, -1)[i]
        s['even.running_mean'], s['even.running_var'] = sd['even.running_mean'].view(N, 8)[i], sd['even.running_var'].view(N, 8)[i]; e.load_state_dict(s); return e.eval()
    def one_find(sd, i, N):
        f = Fd.Find(); s = f.state_dict()
        for a in (0, 2, 4, 6, 8): w = sd[f'{a}.weight']; s[f'net.{a}.weight'] = w.view(N, len(w) // N, *w.shape[1:])[i]; s[f'net.{a}.bias'] = sd[f'{a}.bias'].view(N, -1)[i]
        f.load_state_dict(s); return f.eval()
    def one_hand(sd, i):
        h = Hd.Hand(); s = h.state_dict()
        for k in s: q, n_, kind = k.split('.'); w = sd[f"{q}.{n_}.{'w' if kind == 'weight' else 'b'}"][i]; s[k] = w.T if kind == 'weight' else w[0]
        h.load_state_dict(s); return h.eval()
    print(time.strftime('%F %T'), 'eye (one scene / three scenes)'); [print(f'   {k:12s} {which(e):.3f} / {which(e, 3):.3f}', flush=True) for k in ('eye_2.pt', 'eye_t21.pt', 'eye_t31.pt') for e in [plain_eye(k)]]
    T = np.load(Hd.EYE + 'e2_pic.npy', mmap_mode='r')[:len(np.load(Hd.EYE + 'e2_len.npy'))]; t = A.Arms(1, 4242, cloth=True); EX = {k: Fd.tables(t, T, 96, k, False, 1.)[:2] + (t.flat.copy(),) for k in ('plain', 'film', 'checks')}; a = A.Arms(256, 999); seen = Hd.looks_at(a, T, 256); pick = np.array([a.r.choice(np.where(w >= 0)[0]) for w in seen[2]]); seen = (*seen, pick)
    def finds(f): out = []; [out.append((Fd.score(P, (pk := Fd.centred(f(torch.from_numpy(X)))[0])), Fd.on_flat(fl, pk))) for P, X, fl in EX.values()]; return np.array(out)
    f = Fd.Find(); f.load_state_dict(torch.load(HERE + 'find_2.pt', weights_only=True)); print('finder taught apart (find_2): of three things its three places fall on, (on flat ones):', ' '.join('%s %.2f (%.2f)' % (k, *v) for k, v in zip(EX, finds(f))), flush=True); h = Hd.Hand(); h.load_state_dict(torch.load(HERE + 'hand_1.pt', weights_only=True)); print('hand taught apart (hand_1): meets the one it goes to first %.3f' % Hd.judge(a, h, seen)[0], flush=True)
    for name in ARG:
        L = torch.load(HERE + name, map_location='cpu', weights_only=False); N = len(L['hand']['net.0.w']); E1 = [(which(e), which(e, 3)) for e in (one_eye(L['eye'], i, N) for i in range(N))]; F1 = np.stack([finds(one_find(L['find'], i, N)) for i in range(N)]); H1 = [Hd.judge(a, one_hand(L['hand'], i), seen)[0] for i in range(N)]
        print(name, 'bodies', N, '| eye %.3f / %.3f' % tuple(np.mean(E1, 0)), '(least %.2f, most %.2f)' % (min(x[0] for x in E1), max(x[0] for x in E1)), '| finder', ' '.join('%s %.2f (%.2f)' % (k, *v) for k, v in zip(EX, F1.mean(0))), '(least %.2f)' % F1[..., 0].mean(1).min(), '| hand %.3f (least %.2f)' % (np.mean(H1), min(H1)), flush=True)
