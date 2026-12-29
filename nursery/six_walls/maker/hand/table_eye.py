"""seat maker, 12-30: the eye goes on learning at the table.  The same rule as before and nothing else: what I follow is the same thing a moment later, and not the other two.  At the table the thing is moved and turned while the eye follows it (that it is the same one is known by following, not by a name).
python table_eye.py make    -> what the eye sees of 6,000 tables, each looked at twice (skins out of learning films), and of the 577 exam films
python table_eye.py learn FROM STEPS DICE -> eye_t<DICE>.pt, half films, half table
python table_eye.py clothes N FINDER   -> the same on tables that wear any cloth (one for each table), with flat pictures printed on it; what is a thing is told by the eye the hand has taught (find.py)      [env EXAM=table_ce.npz SEE=.. for learn and exam]
python table_eye.py exam WAYS..   three things on the table, then moved, turned and a second on in their film: which is which"""
import sys, os, time; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; sys.path[:0] = [HERE, HERE + '../eye']; ARG = sys.argv[1:]
import numpy as np, torch; from torch.nn import functional as F; import eye as Ey
DEV = Ey.DEV
def crop(pic, b):
    import cv2; c, r = (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1]) * .55; q = cv2.getRectSubPix(pic, (int(2 * r) + 1,) * 2, (float(c[0]), float(c[1]))); return cv2.resize(q, (24, 24), interpolation=cv2.INTER_AREA if len(q) >= 24 else cv2.INTER_LINEAR)
def make(tag, n, looks, seed, out):
    import arms as A, hand as Hd; a = A.Arms(1, seed); P = np.load(Ey.HERE + tag + 'pic.npy', mmap_mode='r'); L = np.load(Ey.HERE + tag + 'len.npy').astype(int); T = P.shape[2]; near = 4 if tag == 'e2_' else 2; r = np.random.default_rng(seed); C = np.zeros((n, looks, 3, 24, 24, 3), np.uint8); ok = np.zeros((n, looks, 3), bool); t0 = time.time(); good = np.where(L.min(1) >= 8)[0]; f_ = good[np.arange(n) % len(good)] if tag == 'e2_' else good[r.integers(len(good), size=n)]
    for k in range(n):
        f, end = f_[k], min(L[f_[k]].min(), T - 1); t = r.integers(end + 1)
        for u in range(looks):
            p = a.places(1)[0]; pic = a.picture(p, [P[f, j, t] for j in range(3)]); b = A.things(pic, a.bare); S = Hd.spot(p)
            for q in b:
                d = np.linalg.norm(S - (q[:2] + q[2:]) / 2, axis=1); j = d.argmin()
                if d[j] < 12: C[k, u, j] = crop(pic, q); ok[k, u, j] = True
            t = int(np.clip(t + r.integers(-near, near + 1), 0, end))
    np.savez(HERE + out, C=C, ok=ok, f=f_); print(out, 'tables', n, 'looks', looks, 'seen', ok.mean().round(3), round(time.time() - t0), 's', flush=True); a.see_.close()
def clothes(tag, n, looks, seed, out, finder):
    import arms as A, hand as Hd, find as Fd; torch.set_num_threads(4); a = A.Arms(1, seed, cloth=True); P = np.load(Ey.HERE + tag + 'pic.npy', mmap_mode='r'); L = np.load(Ey.HERE + tag + 'len.npy').astype(int); P = P[:len(L)]; T = P.shape[2]; near = 4 if tag == 'e2_' else 2; r = np.random.default_rng(seed); C = np.zeros((n, looks, 3, 24, 24, 3), np.uint8); ok = np.zeros((n, looks, 3), bool); t0 = time.time(); good = np.where(L.min(1) >= 8)[0]; f_ = good[np.arange(n) % len(good)] if tag == 'e2_' else good[r.integers(len(good), size=n)]; net = Fd.Find(); net.load_state_dict(torch.load(HERE + finder, weights_only=True)); net.eval(); far = np.full((1, 2), 9.); took = 0
    for k0 in range(0, n, 32):
        X, S, K = [], [], []
        for k in range(k0, min(n, k0 + 32)):
            f, end = f_[k], min(L[f_[k]].min(), T - 1); t = r.integers(end + 1); c = Fd.cloth(a.r, P); a.lay(Fd.printed(a.r, c, P, far)[0] if a.r.random() < .6 else c)
            for u in range(looks): p = a.places(1)[0]; X.append(a.picture(p, [P[f, j, t] for j in range(3)])); S.append(Hd.spot(p)); K.append((k, u)); t = int(np.clip(t + r.integers(-near, near + 1), 0, end))
        with torch.no_grad(): xy, v = Fd.centred(net(torch.from_numpy(np.stack(X))))
        for x, s_, (k, u), q, w in zip(X, S, K, xy.numpy(), v.numpy()):
            for m, b in zip(q[w > 0], Fd.box(q[w > 0])):
                took += 1; d = np.linalg.norm(s_ - m, axis=1); j = d.argmin()
                if d[j] < 15 and not ok[k, u, j]: C[k, u, j] = crop(x, b); ok[k, u, j] = True
    np.savez(HERE + out, C=C, ok=ok, f=f_); print(out, 'tables', n, 'looks', looks, 'things found', ok.mean().round(3), 'of what it took for things', round(ok.sum() / took, 3), 'are', round(time.time() - t0), 's', flush=True); a.see_.close()
TAB, HEAT, NEAR, KEEP = os.environ.get('TAB', 'table_l.npz'), float(os.environ.get('HEAT', .15)), float(os.environ.get('NEAR', 1)), int(os.environ.get('KEEP', 0))      # which tables, how sharp, how much 'not the two beside it' weighs, how many of the tables are lived (0: all but the last 500, which only choose between ways of learning)
def learn(frm, steps, dice):
    P, L = Ey.films(Ey.LEARNT); Z = np.load(HERE + TAB); C, ok = torch.from_numpy(Z['C']), torch.from_numpy(Z['ok']); C = C[ok.all(2).all(1)]; V, C = C[-500:].to(DEV), C[:-500]; C = (C[:KEEP] if KEEP else C).to(DEV); P = P.to(DEV) if DEV == 'cuda' else P; Ey._kept.clear() if DEV == 'cuda' else None; torch.manual_seed(dice); g = torch.Generator(device=DEV).manual_seed(dice); c = torch.Generator().manual_seed(dice); eye = Ey.Eye().to(DEV)
    if frm != 'none': eye.load_state_dict(torch.load(Ey.HERE + frm, weights_only=True))
    opt = torch.optim.AdamW(eye.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps); t0 = time.time(); B = 96; three = torch.arange(3, device=DEV).repeat(2 * B); m_ = 0.
    for u in range(1, steps + 1):
        f = torch.randperm(len(P), generator=c)[:B]; q = f[:, None].expand(B, 3).reshape(-1); j = torch.arange(3).repeat(B); last = L[q, j]; ta, tb = ((torch.rand(len(q), generator=c) * (last + 1)).long() for _ in '12'); k = torch.randperm(len(C), generator=c)[:B]; u_ = torch.randperm(C.shape[1], generator=c)[:2]
        q, j, ta, tb, k = (x.to(P.device) for x in (q, j, ta, tb, k)); a = eye(Ey.wander(Ey.pic(torch.cat([P[q, j, ta], C[k, int(u_[0])].flatten(0, 1)])), g)); b = eye(Ey.wander(Ey.pic(torch.cat([P[q, j, tb], C[k, int(u_[1])].flatten(0, 1)])), g)); z = torch.cat([a, b]); s = z @ z.T / HEAT; n = len(a); s.fill_diagonal_(-1e9); y = torch.cat([torch.arange(n) + n, torch.arange(n)]).to(DEV); w = torch.einsum('fid,fjd->fij', a.view(2 * B, 3, 8), b.view(2 * B, 3, 8)) / HEAT
        loss = F.cross_entropy(s, y) + NEAR * (F.cross_entropy(w.reshape(-1, 3), three) + F.cross_entropy(w.transpose(1, 2).reshape(-1, 3), three)) / 2; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); h = (w.argmax(2).view(-1) == three).float()[3 * B:].mean(); m_ = m_ * .98 + .02 * float(h) if u > 1 else float(h)
        if u % (steps // 6) == 0: print(time.strftime('%T'), 'step', u, 'right of three at the table (learning films) %.3f' % m_, round(time.time() - t0), 's', flush=True)
    eye.eval()
    with torch.no_grad(): z = eye(Ey.pic(V.reshape(-1, 24, 24, 3))).view(len(V), 2, 3, 8); w = torch.einsum('fid,fjd->fij', z[:, 1], z[:, 0]); q = torch.einsum('fid,fjd->fij', z[:, 0], z[:, 0]); o = torch.stack([q[:, 0, 1], q[:, 0, 2], q[:, 1, 2]], 1); print('dice', dice, 'on 500 tables kept back: which is which %.3f' % (w.argmax(2) == torch.arange(3, device=DEV)).float().mean(), '| to itself %.3f' % torch.diagonal(w, dim1=1, dim2=2).mean(), '| to the others %.2f' % o.mean(), 'scenes with a pair above .9: %.2f' % (o.amax(1) > .9).float().mean(), '| from', frm, steps, 'steps, tables', len(C), 'heat', HEAT, 'near', NEAR, flush=True)
    torch.save({k: v.cpu() for k, v in eye.state_dict().items()}, Ey.HERE + f'eye_t{dice}.pt')
@torch.no_grad()
def exam(ways):
    Z = np.load(HERE + os.environ.get('EXAM', 'table_e.npz')); C, ok = torch.from_numpy(Z['C']), torch.from_numpy(Z['ok']); full = ok.all(2); print(time.strftime('%F %T'), 'exam films', len(C), 'looks', C.shape[1], '| all three seen', round(float(full.float().mean()), 3), '| one look, then the next (moved, turned, up to a second on): which is which (guess .33)'); Q = np.load(HERE + 'table_l.npz')['C']; Q = torch.from_numpy(Q.reshape(-1, 24, 24, 3)); Q = Q[torch.randperm(len(Q), generator=torch.Generator().manual_seed(1))[:20000]]; X = C.reshape(-1, 24, 24, 3)
    for how in ways:
        if how == 'mean colour': z = Ey.eye8.look((X.float().mean((1, 2)) + 1) / 255)
        elif how == 'whole picture': x = X.reshape(len(X), -1).float(); z = F.normalize(x - x.mean(1, keepdim=True), dim=1)
        elif how.startswith('lines'):      # eight straight lines, of the films or of the table
            if how == 'lines film': P, L = Ey.films(Ey.LEARNT); m = torch.arange(P.shape[2])[None, None] <= L[..., None]; Y = P[m]; Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(1))[:20000]]
            else: Y = Q
            Y = Y.reshape(-1, 1728).float() / 255; mu = Y.mean(0); U, S, V = torch.pca_lowrank(Y - mu, 8, center=False); z = F.normalize((X.reshape(len(X), -1).float() / 255 - mu) @ V / S, dim=1)
        else:
            e = Ey.Eye(); e.load_state_dict(torch.load(Ey.HERE + how, weights_only=True))
            if 'born' in how: e.train(); e.even.momentum = None; [e(Ey.pic(v)) for v in Q.split(2000)]
            e.to(DEV).eval(); z = torch.cat([e(Ey.pic(x)) for x in X.split(8192)]).cpu()
        z = z.view(*C.shape[:3], -1); r = []
        for others in (0, 1):
            h = []
            for u in range(C.shape[1] - 1):
                g_ = full[:, u] & full[:, u + 1]; a, b = z[g_, u], z[g_, u + 1]
                if others: a = torch.stack([a[:, 0], a[:, 1].roll(1, 0), a[:, 2].roll(2, 0)], 1); b = torch.stack([b[:, 0], b[:, 1].roll(1, 0), b[:, 2].roll(2, 0)], 1)
                h.append((torch.einsum('fid,fjd->fij', b, a).argmax(2) == torch.arange(3)).float().mean())
            r.append(float(torch.stack(h).mean()))
        print(f'{how:16s} same scene {r[0]:.3f} | three scenes {r[1]:.3f}', flush=True)
if __name__ == '__main__':
    if ARG[0] == 'make': make('l2_', int(ARG[1]) if len(ARG) > 1 else 6000, 2, 3, 'table_l.npz'); make('e2_', 554, 4, 4, 'table_e.npz')
    elif ARG[0] == 'more': make('l2_', int(ARG[1]), 2, 33, 'table_m.npz')
    elif ARG[0] == 'clothes': clothes('e2_', 554, 4, 14, 'table_ce.npz', ARG[2]); int(ARG[1]) and clothes('l2_', int(ARG[1]), 2, 13, 'table_c.npz', ARG[2])
    elif ARG[0] == 'learn': learn(ARG[1], int(ARG[2]), int(ARG[3]))
    else: exam(ARG[1:])
