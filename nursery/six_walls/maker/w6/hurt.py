"""seat maker, 12-30, wall 6, trying to break memory's rule of turned axes: are skills hurt that nobody measured?
Copies that have learnt c and 7 (memory_seat/t1.pt) are put, without learning anything, into every room that is neither among the sixteen of childhood nor c nor 7, into the rooms with real things and real voices, and into the childhood rooms with another sheet and with the looks made blurred.  Always against the brain they all came from.
python hurt.py FILE BRAIN LIVES DICE ROOMS|all"""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, numpy as np, anyroom as Y
torch.cuda.set_per_process_memory_fraction(2 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); E, I, J, DEV = Y.E, Y.I, Y.J, Y.DEV; OP = 1901858568; CH = 'yIL892ADGHKNPRJm'
T = torch.load(ARG[0], map_location='cpu'); th = T['th'].to(DEV).float(); arm = [f'{n} {s:.0e}' for n, s in zip(T['name'], T['step'])]; b0 = E.load([ARG[1]]); th = torch.cat([b0, th]); arm = ['at first'] + arm; M, N, DICE = len(th), int(ARG[2]), int(ARG[3]); G = list(dict.fromkeys(arm)); sel = {g: [i for i, a in enumerate(arm) if a == g] for g in G}
# real things and real voices (what the small eye and the small ear make of films, words and people never met)
q = np.load(HERE + '../eye/codes_e2_eye_t21.pt.npz'); Z, L = torch.from_numpy(q['z']).to(DEV).float(), torch.from_numpy(q['l']).to(DEV).amin(1); q = np.load(HERE + '../ear/codes_ear_1.pt.npz'); W_, ex, quiet, zc = (torch.from_numpy(q[k]) for k in ('word', 'ex', 'quiet', 'z')); rows = [r for w in W_[ex & quiet].unique() if len(r := torch.where((W_ == w) & ex & quiet)[0]) >= 5]; C = torch.zeros(len(rows), max(map(len, rows)), 8); nc = torch.tensor([len(r) for r in rows], device=DEV)
for i, r in enumerate(rows): C[i, :len(r)] = zc[r]
C = C.to(DEV)
def real(k, eye=True, ear=True):
    class R(I.WORLDS[k]):
        def start(s):
            super().start(); good = torch.where(L >= 12)[0]; f = good[s.ri(len(good), s.n)]; s.f3 = f[:, None].expand(-1, 3); s.end = L[s.f3].clamp(max=Z.shape[2] - 1); s.at = torch.minimum((s.r(s.n, 1).expand(-1, 3) * (s.end + 1)).long(), s.end)
            if eye: s.stay = torch.zeros_like(s.stay)
            if k == '9': s.word = torch.rand(s.n, len(nc), generator=s.g, device=DEV).argsort(1)[:, :3]
        def sense(s):
            if eye: x = (s.at + s.ri(9, s.n, 1).expand(-1, 3) - 4).abs(); s.at = torch.where(x > s.end, 2 * s.end - x, x).clamp(min=0); s.base = Z[s.f3, torch.arange(3, device=DEV)[None], s.at]
            met = s.met.clone() if k == '9' else None; super().sense()
            if k == '9' and ear: on = (s.sound.abs().sum(1) > 0).float(); said = torch.where(s.lamp > 0, (s.role == 0).float().argmax(1), met).clamp(min=0); w = s.word[s.i, said]; s.sound = 1.4 * C[w, (s.r(s.n) * nc[w]).long()] * on[:, None]
    return R
I.WORLDS['('], I.WORLDS[')'], I.WORLDS['<'], I.WORLDS['>'] = real('9'), real('8'), real('9', ear=False), real('9', eye=False); MINE = {'(': 'real things, real voices', ')': 'real things (room 8)', '<': 'real things, painted names', '>': 'painted things, real voices'}
if __name__ == '__main__':
    rooms = [k for k in I.WORLDS if k not in CH] if ARG[4] == 'all' else list(ARG[4]); print(time.strftime('%F %T'), ARG[0], 'copies', {g: len(sel[g]) for g in G}, 'lives', N, 'dice', DICE, 'rooms', ''.join(rooms), flush=True); tot = {g: [] for g in G}; seen = {}
    for k in list(rooms):      # the same room under several letters is lived once
        c = (I.WORLDS[k], I.FLOOR.get(k)); rooms.remove(k) if c[0] in seen.values() else seen.__setitem__(k, c[0])
    rooms = [k for k in rooms if k not in 'zlCES']      # closed rooms, kept for strict readings: never opened here (12-30 03:46-03:51: C, E, S and l were opened once by mistake, copies of sib1, 300 lives, dice 901)
    print('lived once each:', ''.join(rooms), flush=True)
    for k in rooms:
        t = time.time()
        try: a, b = (torch.cat([Y.lives(E.named(th[m:m + 8]), [(k, N)], OP, DICE, True, reset=z, floors=(.2,))[k][0] for m in range(0, M, 8)]).cpu() for z in (False, True))
        except Exception as e: print(k, 'cannot be lived here:', repr(e)[:120], flush=True); continue
        skill = float(a[0] - b[0]); print(f'{k:3s} {MINE.get(k, ""):30s} at first {float(a[0]):.3f} (memory wiped {float(b[0]):.2f}) |', ' | '.join(f'{g} {float(a[sel[g]].mean() - a[0]):+.3f}~{float(a[sel[g]].std() / len(sel[g]) ** .5) if len(sel[g]) > 1 else 0:.3f}' for g in G[1:]), f'| {time.time() - t:.0f} s', flush=True)
        if skill > .08: [tot[g].append(float(a[sel[g]].mean() - a[0])) for g in G[1:]]
    print('mean over the rooms in which its memory helped at first (%d)' % len(tot[G[1]]), '|', ' | '.join(f'{g} {np.mean(tot[g]):+.3f} (worst {min(tot[g]):+.3f})' for g in G[1:]))
