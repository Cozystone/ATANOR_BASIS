"""seat maker, 12-30, wall 4: the child's room 9 with real people's voices.  Every life has three names, three words the ear never heard in learning; every time a name is said (after a touch, or as a call) another saying of it is drawn, out of the mouths of 14 people never heard in learning.  The brain is not touched.
python room_hear.py LIVES DICE BRAINS(,) EYE/EAR ..     EYE: painted | an eye of eye.py (three real things of one scene)     EAR: code (the room's own names) | deaf | ear_1.pt | born_1.pt | december | 'eight straight lines' | 'pitch only'"""
import sys, os, time; MAIN = __name__ == '__main__'; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'
if MAIN: os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE, HERE + '../eye']; sys.argv = ['x', '-']
import torch, anyroom as Y, eye as Ey, hear as He
if Y.DEV != 'cpu' and MAIN: torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
I, J, DEV = Y.I, Y.J, Y.DEV; OP = 1901858568
if MAIN: N, DICE, B, WAYS = int(ARG[0]), int(ARG[1]), ARG[2].split(','), ARG[3:]; M = len(B); p = J.load([f'out/snap/{x}.pt' for x in B])
_, _, W_, WHO, ex, quiet, names, exw = He.sounds()
def voices(how):      # exam words said by people never heard -> table of codes: word x saying x 8, how many
    z = He.codes(how); rows = [torch.where((W_ == int(w)) & quiet)[0] for w in exw]; rows = [r for r in rows if len(r) >= 5]; C = torch.zeros(len(rows), max(map(len, rows)), 8); X = torch.full(C.shape[:2], -1)
    for i, r in enumerate(rows): C[i, :len(r)] = z[r]; X[i, :len(r)] = r
    return C.to(DEV), torch.tensor([len(r) for r in rows], device=DEV), X.to(DEV)      # X: which recording it is
APART = os.environ.get('APART') == '1'      # those who call are never those who named the things (halves of the people, drawn anew for every life)
def said_by_people(R, ear, V=None):      # any room 9 -> the same room, its names out of real mouths
    C, n, X = (None, None, None) if ear in ('code', 'deaf') else (V or voices(ear))
    if APART and C is not None: folk = torch.where(X >= 0, WHO.to(DEV)[X.clamp(min=0)], -1); every = folk[folk >= 0].unique()
    class H(R):
        def start(s): super().start(); s.word = torch.rand(s.n, len(n), generator=s.g, device=DEV).argsort(1)[:, :3] if C is not None else None; s.half = torch.rand(s.n, len(every), generator=s.g, device=DEV).argsort(1).argsort(1) < len(every) // 2 if APART and C is not None else None
        def sense(s):
            met = s.met.clone(); super().sense()
            if ear == 'deaf': s.sound = torch.zeros_like(s.sound)
            elif C is not None: on = (s.sound.abs().sum(1) > 0).float(); said = torch.where(s.lamp > 0, (s.role == 0).float().argmax(1), met).clamp(min=0); w = s.word[s.i, said]; q = (s.r(s.n) * n[w]).long()
            if ear != 'deaf' and C is not None:
                if APART: ok = (X[w] >= 0) & (s.half[s.i[:, None], torch.searchsorted(every, folk[w].clamp(min=every[0]))] == (s.lamp > 0)[:, None]); q = (torch.rand(s.n, X.shape[1], generator=s.g, device=DEV) * (ok + 1e-6 * (X[w] >= 0))).argmax(1)
                s.sound = 1.4 * C[w, q] * on[:, None]; s.heard = torch.where(on > 0, X[w, q], -1)
    return H
if __name__ == '__main__':
    with torch.no_grad():
        print(time.strftime('%F %T'), 'room 9, lives', N, 'a brain, dice', DICE, '| goes first to the one called; in brackets memory wiped at every look (guess .33)'); [print('  brain', i, x) for i, x in enumerate(B)]
        Zs = {}
        for way in WAYS:
            e, ear = way.split('/'); old = I.WORLDS['9']
            if e != 'painted' and e not in Zs: z, l = Ey.codes('e2_', e); Zs[e] = z.to(DEV).float(), l.to(DEV)
            class R(old):
                def start(s):
                    super().start(); s.stay = torch.zeros_like(s.stay)
                    if e != 'painted': good = torch.where(Zs[e][1].amin(1) >= 12)[0]; s.f3 = good[s.ri(len(good), s.n)]; s.end = Zs[e][1][s.f3].amin(1); s.at = (s.r(s.n) * (s.end + 1)).long().clamp(max=39); s.at = torch.minimum(s.at, s.end)
                def sense(s):
                    if e != 'painted': x = (s.at + s.ri(9, s.n) - 4).abs(); s.at = torch.where(x > s.end, 2 * s.end - x, x).clamp(min=0); s.base = Zs[e][0][s.f3[:, None], torch.arange(3, device=DEV)[None], s.at[:, None]]
                    super().sense()
            I.WORLDS['9'] = said_by_people(R, ear)
            try: a, b = (Y.lives(p, [('9', N)], OP, DICE, True, reset=q, floors=(.2,))['9'][0] for q in (False, True))
            finally: I.WORLDS['9'] = old
            print(f'{e + " / " + ear:36s} | mean {float(a.mean()):.3f} | ' + ' '.join(f'{float(a[m]):.3f} ({float(b[m]):.2f})' for m in range(M)), flush=True)
