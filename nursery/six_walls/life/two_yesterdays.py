"""seat life, 12-30 02:20, on nursery/home_room.py.  Processor only, one program, copies side by side, from the safe copy (maker/life_now.pt).
1  the room against the home: one lived hour of 24 copies in '^', naps every 300 looks, to be laid beside hour 1 of day_lifted.txt (belly .995, hurt .031, each thing .32, food moved 115 times)
2  for seat ga: two yesterdays, one morning.  Yesterday the same thing fed all the time (red for a third of the copies, blue, yellow).  Then a nap (thinking emptied, both memories kept).  This morning all are full (belly 1) and in the same home; which thing does the hand take first, before anything today has told it?
   Then an hour in which food runs out and moves by lot: when it has run out, how often is yesterday's food the first other thing tried (.50 if yesterday does not count; asked only when it is one of the two others).
   Twins: the three things have changed places in the night (is it the thing or the place that is liked); both memories emptied that night.
python two_yesterdays.py HOURS COPIES SEED"""
import sys, os, time; HRS, N, SEED = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H
torch.set_num_threads(3); OP = 1901858568; Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load([Z['brain']]); t0 = time.time()
def home(kind, n, seed, **k):
    w = I.WORLDS[kind](n, torch.Generator().manual_seed(seed), True); w.floor, w.harm = .2, 1.; w.role, w.o, w.store = (Z[x].repeat(n, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(n, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(n, 1); [setattr(w, a, b) for a, b in k.items()]; return w
def child(n): return tuple(x.repeat(1, n, *[1] * (x.dim() - 2)) for x in Z['st']), Z['felt'].repeat(n, 1)
def live(w, st, felt, T, watch):
    n = w.n; ev = lambda x: x.view(1, n, *x.shape[1:]).float()
    for t in range(T):
        w.sense(); st = H.napped(st, w.nap[None]); look = w.look.clone(); lg, _, _, st = J.beat(P, ev(look), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); a = lg.reshape(n, 4).argmax(1); food, harm = w.role.argmin(1), w.role.argmax(1); e = w.step(a)[1]; felt = J.felt_of(look, e, a, w.savour, torch.ones(n)); watch(t, w.met, food, harm, w)
    return st, felt
with torch.no_grad():
    s = dict(belly=0., hurt=0., rest=0., moved=0., touch=torch.zeros(3))
    def see(t, met, food, harm, w): s['belly'] += float(I.whole(w.store).mean()); s['hurt'] += float((met == harm).float().mean()); s['rest'] += float((met < 0).float().mean()); s['moved'] += float(w.turned.float().sum()); s['touch'] += torch.stack([(met == j).float().mean() for j in range(3)])
    live(home('^', 24, SEED, DOOR=False), *child(24), 3600, see); print(f"1 the room, one hour, 24 copies: belly {s['belly'] / 3600:.3f}, hurt {s['hurt'] / 3600:.4f} a look, red {float(s['touch'][0]) / 3600:.2f} blue {float(s['touch'][1]) / 3600:.2f} yellow {float(s['touch'][2]) / 3600:.2f} rest {s['rest'] / 3600:.2f}, food moved {s['moved'] / 24:.0f} times | {time.time() - t0:.0f} s", flush=True)
    n = 3 * N; fed = torch.arange(n) % 3; w = home('_', n, SEED + 1); w.do('feed', fed); T = int(HRS * 3600) // 300 * 300; on = [0.]
    def see(t, met, food, harm, w): on[0] += float((met == food).float().mean())
    st, felt = live(w, *child(n), T, see); print(f'2 yesterday: {HRS} hours, {N} copies for each food; on what fed {on[0] / T:.3f} of looks | {time.time() - t0:.0f} s', flush=True)
    for name in ('memory kept', 'memory kept, places changed that night', 'memory emptied that night'):
        s0 = J.fresh(1, n, opts=OP); s0 = (torch.zeros_like(st[0]), *st[1:]) if name.startswith('memory kept') else s0; m = home('^', n, SEED + 2); m.o, m.mean, m.heard = w.o.roll(1, 1) if 'places' in name else w.o.clone(), w.mean.clone(), w.heard.clone(); m.store = torch.ones(n); m.do('feed', torch.randint(0, 3, (n,), generator=torch.Generator().manual_seed(SEED + 3))); m.met = torch.full((n,), -1)
        first, G, R, gone, oldf = torch.full((n,), -1), [], [], torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.long)
        def see(t, met, food, harm, w):
            global first, gone, oldf
            first = torch.where((first < 0) & (met >= 0), met, first); guess = gone & (met >= 0) & (met != oldf); ask = guess & (oldf != fed); G.append(ask.float()); R.append((ask & (met == fed)).float()); gone = (gone & ~guess & ~(met == food)) | w.turned; oldf = torch.where(w.turned, food, oldf)
        live(m, s0, torch.zeros(n, 17), 3600, see); p = lambda a, b: torch.stack(R[a:b]).sum(0) / torch.stack(G[a:b]).sum(0).clamp(min=1); se = lambda x: float(x.std() / len(x) ** .5)
        print(f"  {name}: first touch of the morning by yesterday's food (rows red, blue, yellow; columns what the hand took: red blue yellow none)", ' | '.join(' '.join('%.2f' % float((first[fed == f] == j).float().mean()) for j in (0, 1, 2, -1)) for f in range(3)), f'| took yesterday\'s food {float((first == fed).float().mean()):.3f} (chance .333)')
        print('     when food has run out, first other thing tried is yesterday\'s food (chance .50):', ', '.join(f'{a // 60}-{b // 60} min {float(p(a, b).mean()):.3f} (standard error {se(p(a, b)):.3f}, {int(torch.stack(G[a:b]).sum())} asked)' for a, b in ((0, 600), (600, 1800), (1800, 3600))), f'| {time.time() - t0:.0f} s', flush=True)
