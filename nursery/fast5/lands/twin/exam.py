"""exam.py: a grown infant lives 128 seconds in a land it never lived (sixteen rooms of 8 seconds), one look a second, always its strongest wish, belly held at .2.
    python exam.py N SEED FILE:GIFTS [FILE:GIFTS ..]      e.g. python exam.py 400 1 out/snap/tp_ADGHKNPR_4283_u600.pt:18615561      (paths as seen from the nursery folder)
Options after the files: kinds=0 leaves out the table of the 18 kinds; kn=800 lives for each of the 18 kinds (N if not given); child=1 adds the same infant in the childhood form (twelve lived kinds, rooms of 5 to 11 s, belly held in half of the lives), 128 s.
The net is plain_5's own (beat, fresh, felt_of, load: imported, not copied). W(k): wrong acts in room k, of 8. F(k): share wrong at the first look of room k. +- is one chance error (spread over lives / root of lives).
How the memory is treated:
  plain            nothing is touched
  every look       before every look: core, both sheets, last scene, hand map AND the echo of the last act as at birth
  every look, echo the same, but the echo of the last act stays (this is what plain_5.sit(wipe=True) does)
  doors            the same full wipe as 'every look', only at the first look of every room
  lawless          nothing is wiped, but hands, sign, worth and taste are drawn again at every door among the kinds asked
Two controls that are NOT on the sheet (there the belly goes on through a door): the belly is put back to .5, its height at birth, at every door
  plain, belly .5  otherwise plain
  doors, belly .5  otherwise as 'doors': now nothing at all passes a door, so every room must come out like room 1; if it does, the wipe is whole and the belly is what makes later rooms differ from the first"""
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '6'); sys.dont_write_bytecode = True      # processor only; no cache files left in other folders
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import torch
torch.set_num_threads(6)
from lands import WV, NEVER, LIVED, NURSERY, name, DEV, K, A
sys.path.insert(0, str(NURSERY / 'fast4'))
import plain_5 as J      # changes the working folder to the nursery
torch.set_num_threads(6)
HOW = ('plain', 'every look', 'every look, echo', 'doors', 'lawless', 'plain, belly .5', 'doors, belly .5')


@torch.no_grad()
def live(p, opts, n, seed, how='plain', secs=128, hid=True, look=None, **choices):
    """n lives of the one infant in p.  wrong: n x secs (did the act miss the good place), and the room that kept track.  look(w, t, act, end, right, felt): called after every act, for the checks"""
    assert how.split(', belly')[0] in HOW, how; M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); w = WV(N, g, hid, lawless=how == 'lawless', **choices)
    V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17, device=DEV); i = torch.arange(N, device=DEV); wrong, asked, first, room, bel = [], [], [], [], []
    for t in range(secs):
        w.sense()
        if how in ('every look', 'every look, echo'): st = J.fresh(M, n, opts=opts); felt = felt * 0 if how == 'every look' else felt
        if 'belly' in how: w.store = torch.where(w.door, float(how.split()[-1]), w.store)
        bel.append(w.store * w.alive)
        if how.startswith('doors'): new = J.fresh(M, n, opts=opts); d = w.door.view(M, n); st = tuple(torch.where(d.view(M, n, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, st)); felt = torch.where(w.door[:, None], 0., felt)
        look_, al = w.look, w.alive.float()
        lg, _, _, st = J.beat(p, V(look_), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts)
        a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a)
        felt = J.felt_of(look_, e, a, r, al)      # from here as in plain_5.sit: the echo of the act, and the hand map learns where the act led
        led = st[3].view(N, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A, device=DEV)[e[on]]
        wrong.append(~ok); asked.append(pr); first.append(w.door); room.append(w.room)
        if look: look(w, t, a, e, ok, felt)
    w.bellies = torch.stack(bel, 1); return torch.stack(wrong, 1), torch.stack(asked, 1), torch.stack(first, 1), torch.stack(room, 1), w


def by_room(wrong): return wrong.view(len(wrong), -1, 8).float().sum(2), wrong[:, ::8].float()      # exam form: W and F, one row a life, one column a room
def ms(x): return float(x.mean()), float(x.std() / len(x) ** .5)
def pm(x, d=2): m, s = ms(x); return f'{m:.{d}f} +-{s:.{d}f}'
row = lambda x, d: ' '.join(f'{v:5.{d}f}' for v in x.mean(0).tolist())


def childhood(p, opts, n, seed):
    wrong, asked, first, room, w = live(p, opts, n, seed, 'plain', hid=False); f = lambda m: (lambda x, c: (lambda r: f'{float(r.mean()):.3f} +-{float(r.std() / len(r) ** .5):.3f}')((x / c)[c > 0]))((wrong & asked & m).sum(1).double(), (asked & m).sum(1).double())
    al = asked[:, -1].float() * w.alive; un = ~w.fed; age = asked.sum(1).float(); all_ = torch.ones_like(asked); print(f'childhood form, {n} lives of 128 s, always the strongest wish: share wrong of the looks lived (each life one number): room 1 {f(room == 1)}, rooms 2-4 {f((room > 1) & (room < 5))}, rooms 9 on {f(room > 8)}, first looks {f(first)}; held lives ({float(w.fed.float().mean()):.3f}): mean belly {float(w.bellies[w.fed].mean()):.3f}; not held: alive after 128 s {float(al[un].mean()):.3f} +-{float(al[un].std() / un.sum() ** .5):.3f}, seconds lived {float(age[un].mean()):.1f} +-{float(age[un].std() / un.sum() ** .5):.1f}')


def report(title, p, opts, n, seed, kn=0, only=None, child=False):
    t0 = time.time(); print(f'\n=== {title} | gifts {opts} | {n} lives of 128 s, seed {seed}, ' + ('the six kinds never lived' if only is None else f'kinds {only}'), flush=True); out = {}
    for how in HOW:
        wrong, asked, first, room, w = live(p, opts, n, seed, how, only=only); assert bool(asked.all()) and bool(first[:, ::8].all()) and int(first.sum()) == n * 16
        out[how] = by_room(wrong); bells = w.bellies[:, ::8] if how == 'plain' else bells
    print('W(k), wrong acts of 8 in room k' + ' ' * 3 + 'k = ' + ' '.join(f'{k:5d}' for k in range(1, 17)))
    for how in HOW: print(f'  {how:32s} {row(out[how][0], 2)}')
    e = out['plain'][0].std(0) / n ** .5; print(f'  one chance error of a number: {float(e.min()):.2f} to {float(e.max()):.2f} (plain)')
    print('F(k), share wrong at first look' + ' ' * 3 + 'k = ' + ' '.join(f'{k:5d}' for k in range(1, 17)))
    for how in HOW: print(f'  {how:32s} {row(out[how][1], 2)}')
    e = out['plain'][1].std(0) / n ** .5; print(f'  one chance error of a number: {float(e.min()):.3f} to {float(e.max()):.3f} (plain)')
    print(f'  {"belly at the door of room k, plain":32s}{row(bells, 2)}')
    print(f'  {"":18s} {"W(1)":>13s} {"W(2..4)":>13s} {"W(9..16)":>13s} {"fall W(1)-W(9..16)":>20s} | {"F(1)":>13s} {"F(2..4)":>13s} {"F(9..16)":>13s}')
    for how in HOW:
        w_, f_ = out[how]; print(f'  {how:18s} {pm(w_[:, 0]):>13s} {pm(w_[:, 1:4].mean(1)):>13s} {pm(w_[:, 8:].mean(1)):>13s} {pm(w_[:, 0] - w_[:, 8:].mean(1)):>20s} | {pm(f_[:, 0]):>13s} {pm(f_[:, 1:4].mean(1)):>13s} {pm(f_[:, 8:].mean(1)):>13s}')
    a, b, c, d, e = (out[h][0][:, 8:].mean(1) for h in ('plain', 'doors', 'lawless', 'plain, belly .5', 'doors, belly .5')); print(f'  same lives, rooms 9-16: wiped at the doors minus plain {pm(b - a)}, lawless minus plain {pm(c - a)}, and with the belly back to .5 at the doors: wiped minus plain {pm(e - d)}   (above 0: what was carried through the doors helps)', flush=True)
    if child: childhood(p, opts, n, seed)
    if kn:
        print(f'each of the 18 kinds, {kn} lives each: plain | wiped at the doors (* never lived)'); q = list(range(18)); T = {}
        for how in ('plain', 'doors'):
            T[how] = [by_room(live(p, opts, kn, seed + 1000 + k, how, only=[k])[0])[0] for k in q]
        print(f'  {"":25s} {"W(1)":>12s} {"W(2..4)":>12s} {"W(9..16)":>12s} | {"W(1)":>12s} {"W(2..4)":>12s} {"W(9..16)":>12s} | doors - plain, 9..16')
        f = lambda x: f'{pm(x[:, 0]):>12s} {pm(x[:, 1:4].mean(1)):>12s} {pm(x[:, 8:].mean(1)):>12s}'
        for k in q: print(f'  {k:2d}{"*" if k in NEVER else " "} {name(k):21s} {f(T["plain"][k])} | {f(T["doors"][k])} | {pm(T["doors"][k][:, 8:].mean(1) - T["plain"][k][:, 8:].mean(1))}')
        for nm, ks in (('never lived (6)', NEVER), ('lived by the sheet (12)', LIVED)): f = lambda h: torch.stack([torch.stack([T[h][k][:, 0], T[h][k][:, 1:4].mean(1), T[h][k][:, 8:].mean(1)], 1) for k in ks]); g = lambda x: ' '.join(f'{float(x[:, :, j].mean()):.2f} +-{float((x[:, :, j].var(1) / x.shape[1]).sum() ** .5 / len(ks)):.2f}'.rjust(12) for j in range(3)); print(f'  mean of {nm:23s}  {g(f("plain"))[0:]} | {g(f("doors"))}')
    print(f'({time.time() - t0:.0f} s)', flush=True); return out


if __name__ == '__main__':
    n, seed = int(sys.argv[1]), int(sys.argv[2]); files = [a for a in sys.argv[3:] if '=' not in a]; o = dict(a.split('=') for a in sys.argv[3:] if '=' in a)
    print('processor only:', not torch.cuda.is_available(), '| threads', torch.get_num_threads(), '| the net of', J.__file__, flush=True)
    for a in files:
        f, gifts = a.rsplit(':', 1); assert 'g3u' not in f, 'infants under judgement are not to be opened'
        report(os.path.basename(f)[:-3], J.load([f]), int(gifts), n, seed, kn=int(o.get('kn', n)) if o.get('kinds', '1') != '0' else 0, child=o.get('child', '0') != '0')
