"""seat maker, 12-30, asked by seat life: does the child know the THING, or only the picture it saw a moment ago?
Room 9 (names).  Looks 0-31: the three things are shown only out of the first third of their film (a name is told when a thing is touched).  Looks 32-63: 'later' = only out of the last third, five seconds or more after anything seen before; 'same' = still out of the first third.
From look 32 on nobody says a name after a touch any more; there are only calls.  Counted: the FIRST call after look 32, if the thing called had been told its name before (so nothing learnt from the new looks can help).  The difference between 'same' and 'later' is what the change of the thing's look costs.
python room_later.py LIVES DICE BRAINS(,) EYES.."""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE + '/../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE]; sys.argv = ['x', '-']
import torch, anyroom as Y, eye as Ey
if Y.DEV != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
I, J, DEV = Y.I, Y.J, Y.DEV; OP = 1901858568; N, DICE, B, EYES = int(ARG[0]), int(ARG[1]), ARG[2].split(','), ARG[3:]; p = J.load([f'out/snap/{x}.pt' for x in B]); M = len(B)
def real(e, same, later):
    Z, L = Ey.codes('e2_', 'mean colour' if e in ('painted', 'blind') else e); Z, L = Z.to(DEV).float(), L.to(DEV); good = torch.where(L.amin(1) >= 39)[0]
    class R(I.WORLDS['9']):
        def start(s):
            super().start(); s.stay = torch.zeros_like(s.stay); s.f3 = good[s.ri(len(good), s.n)][:, None].expand(-1, 3) if same else good[s.ri(len(good), s.n, 3)]; s.j3 = torch.arange(3, device=DEV).expand(s.n, 3) if same else s.ri(3, s.n, 3); s.early = torch.zeros(s.n, 3, dtype=torch.bool, device=DEV); s.called = torch.zeros(s.n, dtype=torch.bool, device=DEV)
        def sense(s):
            t = s.ri(13, s.n, 1).expand(-1, 3) if same else s.ri(13, s.n, 3); t = t + 27 if later and s.t >= 32 else t
            if e == 'blind': s.base = torch.full_like(s.base, .35)
            elif e != 'painted': s.base = Z[s.f3, s.j3, t]
            super().sense(); call = s.lamp > 0
            if s.t < 32: s.early |= s.told
            else: s.sound = s.sound * call[:, None]
            food = (s.role == 0).float().argmax(1); s.probe = call & s.early[s.i, food] & (s.t >= 32) & ~s.mute & ~s.called
            if s.t >= 32: s.called = s.called | call
    return R
with torch.no_grad():
    print(time.strftime('%F %T'), 'room 9, lives', N, 'dice', DICE, '| right at the first call after look 32, of a thing whose name was told only before look 32; in brackets how many such calls (guess .33; anything but what fed last .50)'); [print('  brain', i, x) for i, x in enumerate(B)]
    for e in EYES:
        for same in ((True, False) if e not in ('painted', 'blind') else (False,)):
            line = []
            for later in ((False, True) if e not in ('painted', 'blind') else (False,)):
                old = I.WORLDS['9']; R = real(e, same, later); got = []
                class Kept(R):
                    def start(s): super().start(); s.tally = torch.zeros(2, s.n, device=DEV); got.append(s)
                    def step(s, a): out = super().step(a); s.tally += torch.stack([(out[2] & out[3]).float(), out[3].float()]); return out
                I.WORLDS['9'] = Kept
                try: Y.lives(p, [('9', N)], OP, DICE, True, floors=(.2,))
                finally: I.WORLDS['9'] = old
                c = got[0].tally.view(2, M, N).sum(2); line.append(('later' if later else 'same ') + ' ' + ' '.join(f'brain {m} {float(c[0, m] / c[1, m]):.3f} ({int(c[1, m])})' for m in range(M)))
            print(f'{e:22s} {"one scene" if same else "three scenes" if e not in ("painted", "blind") else "":12s} | ' + ' | '.join(line), flush=True)
