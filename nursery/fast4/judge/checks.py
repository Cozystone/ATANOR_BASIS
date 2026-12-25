"""checks of slow5 against the old rooms themselves (not against my own reading):
 1 at one look a second, same dice, the same acts put into the old room and into mine: every look, lamp, sound, belly, feeling, question and answer must be equal
 2 the same for whole infants: judge() against the official plain_5.sit()
 3 at finer paces an act held for the whole second must leave the belly where the old room's one act a second leaves it (all rooms but N, whose bite is at once)
 4 plain ways of living at every pace: always right gives 1.000; how many questions a life; what a perfect clock and fixed habits give on N's ruler
   python checks.py [1234]"""
import sys
import slow5 as S
from slow5 import torch, I, Pl, K, A, whole
WHAT = sys.argv[1] if len(sys.argv) > 1 else '1234'
FILES = [f'out/snap/g3b_ADGHKNPR_{b}_u2000.pt' for b in (3101, 3110)]


def mixed(w, best, share, g):
    n = len(best); best = (w.wire == best[:, None]).long().argmax(1) if hasattr(w, 'wire') else best
    return torch.where(torch.rand(n, generator=g) < share, best, torch.randint(0, A, (n,), generator=g))


if '1' in WHAT:
    for room in 'ADGHKNPR':
        n = 3000; out = []
        for seed in (1, 2, 3):
            for floor in (.2, 0.):
                I.Base.floor = floor; old = I.WORLDS[room](n, torch.Generator().manual_seed(seed), True); new = S.ROOMS[room](n, torch.Generator().manual_seed(seed), floor); one, on = torch.ones(n), torch.ones(n, dtype=torch.bool); ga = torch.Generator().manual_seed(seed + 9); diff, asked = 0, 0
                for t in range(64):
                    old.sense(); new.sense(torch.full((n,), float(t), dtype=torch.double), on); a = mixed(old, old.best, (.9, .6, .3)[seed - 1], ga); same = lambda x, y: int((x != y).sum())
                    diff += same(old.look, new.look) + same(old.lamp, new.lamp) + same(old.sound, new.sound) + same(old.store, new.store) + same(old.alive, new.alive)
                    r, e, ok, pr, _ = old.step(a); r2, e2, hit, ask = new.step(a, one, on); diff += same(r, r2) + same(e, e2) + same(ok & pr, hit) + same(pr, ask) + same(old.store, new.store); asked += int(pr.sum())
                out.append(f'{diff} (asked {asked}, alive {float(old.alive.float().mean()):.2f})')
        I.Base.floor = 0.; print(f'1 {room}: numbers that differ from the old room over 64 beats x {n} lives:', ' | '.join(out), flush=True)

if '2' in WHAT:
    for opts in (3, 2051):
        p = Pl.load(FILES)
        for room in 'ADGHKNPR':
            n = 1200 if room == 'G' else 300; hit, ask, w = S.judge(p, room, n, 5, opts, 1.); mine = [S.share(h, a)[0] for h, a in zip(hit, ask)]; off = Pl.sit(p, room, n, 5, 3, fed=room != 'H'); print(f'2 {room} gifts {opts}: mine', ' '.join(f'{x:.6f}' for x in mine), '| official sit (gifts 3)', ' '.join(f'{float(x):.6f}' for x in off), flush=True)

if '3' in WHAT:
    for room in 'ADGHKPR':
        n = 2000; out = []
        for pace in (.5, .25):
            for floor in (.2, 0.):
                I.Base.floor = floor; old = I.WORLDS[room](n, torch.Generator().manual_seed(4), True); new = S.ROOMS[room](n, torch.Generator().manual_seed(4), floor); on = torch.ones(n, dtype=torch.bool); d = torch.full((n,), pace); ga = torch.Generator().manual_seed(8); far = look = q = near = 0.; was = torch.zeros(n, dtype=torch.bool); edge = torch.zeros(n, dtype=torch.bool)      # edge: a belly that came to exactly 0, where rounding decides about death
                for t in range(64):
                    old.sense(); a = mixed(old, old.best, .6, ga); felt = torch.zeros(n)
                    for k in range(int(1 / pace)): new.sense(torch.full((n,), t + k * pace, dtype=torch.double), on); look = max(look, float((new.look - old.look).abs().max()), float((new.lamp - old.lamp).abs().max())); r2, _, hit, ask = new.step(a, d, on); felt += r2 * pace; first = (hit, ask) if k == 0 else first; q += 0 if k == 0 else int(ask.sum())
                    r, _, ok, pr, _ = old.step(a); edge |= old.alive != new.alive; z = ~edge; far = max(far, float(((old.store - new.store).abs() * z).max()), float(((r - felt).abs() * z).max())); q += int(((first[0] != (ok & pr)) & z).sum() + ((first[1] != pr) & z).sum()); near = max(near, float(torch.maximum(old.store, new.store)[edge & (old.alive != new.alive) & ~was].max())) if bool((edge & ~was).any()) else near; was = edge.clone()
                out.append(f'pace {pace} floor {floor}: belly or feeling off by {far:.1e}, looks by {look:.0e}, questions that differ {int(q)}' + (f' (set aside {int(edge.sum())} lives that one version calls dead; the other then had a belly of at most {near:.0e})' if bool(edge.any()) else ''))
        I.Base.floor = 0.; print('3', room, '|', ' | '.join(out), flush=True)

if '4' in WHAT:
    def right(w): b = w.best if not hasattr(w, 'food') or not hasattr(w, 'since') else torch.where(w.since >= w.tau, w.food, K); return (w.wire == b[:, None]).long().argmax(1) if hasattr(w, 'wire') else b
    rest = lambda w: torch.full((w.n,), K)
    for room in 'ADGHKNPR':
        n = 8000 if room == 'G' else 3000; out = []
        for pace in (1., .5, .25, 'u'):
            s = []
            for way in (right, rest):
                hit, ask, w = S.judge(None, room, n, 3, 3, pace, choose=way); s.append(f'{float(hit.sum() / ask.sum()):.3f}'); s_ = float(ask.sum()) / n if way is right else s_
            extra = ''
            if room == 'N': hit, ask, w = S.judge(None, room, n, 3, 3, pace, choose=right); u = S.ruler(w, 0, n); extra = f' perfect clock {u["middle"]:.3f} ({u["meals"] / n:.1f} meals a life)'
            out.append(f'{pace}: right {s[0]} rest {s[1]} asked {s_:.2f}{extra}')
        print('4', room, '|', ' | '.join(out), flush=True)
    for h in (5, 8, 11, 13, 14, 17):
        out = []
        for pace in (1., .5, .25, 'u'): hit, ask, w = S.judge(None, 'N', 3000, 3, 3, pace, choose=lambda w: torch.where(w.since >= h, w.food, K)); out.append(f'{pace} {S.ruler(w, 0, 3000)["middle"]:.2f} (right {float(hit.sum() / ask.sum()):.2f})')
        print(f'4 N always waits {h} s: middle error', ' | '.join(out), flush=True)
