"""seat maker, 12-30, wall 4: the child's own rooms 8 and 9 with real things in them.  The child inside is not touched; only what stands before its eyes is.
A life has three things out of a real film never seen by the eye (three things of ONE scene, or of three scenes).  At every look the eye turns what it sees of each into eight numbers; between looks the film goes on or back by up to a second, so a thing never looks quite the same twice.
The things change places at every look, so that only seeing tells them apart (in the rooms as reared seven lives in ten keep the places, and a blind child could go by them).
Room 8: which one feeds?  it turns now and then, without a sign.  Room 9: the same, and a person says the names of things touched and calls the one that feeds.
python room_real.py LIVES DICE BRAINS(,) FILMS EYES..      EYES: painted (the room as it was) | blind | still:EYE (one moment only) | an eye of eye.py"""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE + '/../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE]; sys.argv = ['x', '-']
import torch, anyroom as Y, eye as Ey
if Y.DEV != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
I, J, DEV = Y.I, Y.J, Y.DEV; OP = 1901858568; N, DICE, B, TAG, EYES = int(ARG[0]), int(ARG[1]), ARG[2].split(','), ARG[3], ARG[4:]; p = J.load([f'out/snap/{x}.pt' for x in B]); KEEP = {}
def code(e):
    if e not in KEEP: z, l = Ey.codes(TAG, e); KEEP[e] = z.to(DEV).float(), l.to(DEV)
    return KEEP[e]
def real(k, e, same):
    old = I.WORLDS[k]; still = e.startswith('still:'); Z, L = code('mean colour' if e == 'blind' else e.replace('still:', '')) if e != 'painted' else (None, None); good = torch.where(L.amin(1) >= 12)[0] if L is not None else None
    class R(old):
        def start(s):
            super().start(); s.stay = torch.zeros_like(s.stay)
            if e == 'painted': return
            s.f3 = good[s.ri(len(good), s.n)][:, None].expand(-1, 3) if same else good[s.ri(len(good), s.n, 3)]; s.j3 = torch.arange(3, device=DEV).expand(s.n, 3) if same else s.ri(3, s.n, 3); s.end = L[s.f3, s.j3]; s.end = s.end.amin(1, keepdim=True).expand(-1, 3) if same else s.end; u = s.r(s.n, 1).expand(-1, 3) if same else s.r(s.n, 3); s.at = (u * (s.end + 1)).long().clamp(max=39); s.at = torch.minimum(s.at, s.end)
        def sense(s):
            if e != 'painted':
                if not still: d = s.ri(9, s.n, 1).expand(-1, 3) - 4 if same else s.ri(9, s.n, 3) - 4; x = (s.at + d).abs(); s.at = torch.where(x > s.end, 2 * s.end - x, x).clamp(min=0)      # up to a second on or back, turning at the ends
                s.base = Z[s.f3, s.j3, s.at] * (0. if e == 'blind' else 1.) + (.35 if e == 'blind' else 0.)
            super().sense()
    return R
with torch.no_grad():
    print(time.strftime('%F %T'), 'lives', N, 'films', TAG, 'dice', DICE, 'device', DEV, '| right in room 8 / in room 9 (names); in brackets: the same child with its memory wiped at every look'); [print('  brain', i, x) for i, x in enumerate(B)]
    for e in EYES:
        for same in ((True, False) if e not in ('painted', 'blind') else (False,)):
            keep = dict(I.WORLDS); new = {k: real(k, e, same) for k in '89'}; I.WORLDS.update(new)
            try: a, b = (Y.lives(p, [(k, N) for k in '89'], OP, DICE, True, reset=q, floors=(.2,)) for q in (False, True))
            finally: I.WORLDS.update({k: keep[k] for k in '89'})
            print(f'{e:28s} {"three of one scene" if same else "three scenes" if e not in ("painted", "blind") else "":18s} | ' + ' | '.join(f'brain {m}: 8 {float(a["8"][0][m]):.3f} ({float(b["8"][0][m]):.2f})  9 {float(a["9"][0][m]):.3f} ({float(b["9"][0][m]):.2f})' for m in range(len(B))), flush=True)
