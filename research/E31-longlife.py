"""How much of a long uncut life stays (12-24 20:10). A being walks through R rooms of BT beats, every room with its own things and sounds; at the end it goes back, STAY beats each, to rooms it left 1, 2, 4, 8, .. rooms ago and to its first home, and to rooms never seen.
python longlife.py ruler WIRE R BT             the untrained memory with the scripted reader (organ28)
python longlife.py cells|wide SEEDS R BT       grown brains (env FROM=wide: brains reared with another organ, given the new one)      env KIND1 KIND2 N SLEEP NIGHT MC/C ..."""
import os, sys; who, seeds, R, BT = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]), int(sys.argv[4]); STAY = int(os.environ.get('STAY', 24)); sys.argv = ['x', seeds[0], 'life'] if who == 'ruler' else ['x', 'none']
import torch, time; t0 = time.time()
if who == 'ruler': import organ28 as O
import laws as Lw, infant2 as I, day; from infant2 import DEV
if os.environ.get('KIND1'): day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
back = [b for b in (1, 2, 4, 8, 16, 32, 64) if b < R - 1] + [R - 1]; order = torch.randperm(len(back) + 2, generator=torch.Generator().manual_seed(3)).tolist()
class Long(day.Day):
    def __init__(s, n, g, hid):
        day.R, day.BT = R + 1, BT; super().__init__(n, g, hid); tail = [R - 1 - b for b in back] + [R, R + 1]; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[tail[k]] for k in order for _ in range(STAY)] + [s.rooms[R + 1]]; s.w = s.plan[0]
T = R * BT + STAY * len(order); I.Base.floor = .2; f2 = lambda x: ' '.join(f'{v:.2f}' for v in x.tolist())
if who == 'ruler':
    ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), T, O.WIRE, sleep=bool(O.SLEEP)); ok = ok[None]
else:
    import importlib; Bd = importlib.import_module({'cells': 'cells', 'ears': 'ears'}.get(who, 'broad')); FROM, n = os.environ.get('FROM', who), int(os.environ.get('N', 16))
    load = lambda s: (lambda q: Bd.adopt({k: v.cpu() for k, v in q.items()}, int(s)) if FROM != who else q)(torch.load(f'out/inffull{FROM}-{FROM}_U_{s}.pt', weights_only=True, map_location=DEV)); sd = [load(s) for s in seeds]; p = {k: torch.stack([q[k].float().to(DEV) for q in sd]) for k in sd[0] if k != 'eye'}
    ok = Bd.live(who, p, [{'x': n}] * len(seeds), torch.Generator(device=DEV).manual_seed(4242), False, beats=T, worlds=Long)[9].mean(2)
m = lambda a, b: ok[:, a:b].mean(1); at = lambda b: R * BT + STAY * order.index((back + ['n1', 'n2']).index(b)); part = [(int(R * a), max(int(R * b), int(R * a) + 1)) for a, b in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, .75), (.75, 1))]
print(f'{who} {",".join(seeds)}{" in brains of " + os.environ["FROM"] if os.environ.get("FROM") else ""} | kind {os.environ.get("KIND1", "all four")} | {R} rooms of {BT} beats | cells {os.environ.get("C", os.environ.get("MC", 128))} span {os.environ.get("SPAN", "own")} | {time.time() - t0:.0f} s')
print('   a new room, first 24 beats: ' + ' | '.join(f'rooms {a + 1}-{b} {f2(torch.stack([m(r * BT, r * BT + 24) for r in range(a, b)]).mean(0))}' for a, b in part)); print('   the same, last quarter:     ' + ' | '.join(f'rooms {a + 1}-{b} {f2(torch.stack([m(r * BT + BT * 3 // 4, r * BT + BT) for r in range(a, b)]).mean(0))}' for a, b in part))
for a, b, z in ((0, 8, 'beats 1-8 '), (8, STAY, f'beats 9-{STAY}')): nv = (m(at('n1') + a, at('n1') + b) + m(at('n2') + a, at('n2') + b)) / 2; print(f'   BACK IN A ROOM, {z}: never seen {f2(nv)} | ' + ' | '.join(f'{k} rooms ago {f2(m(at(k) + a, at(k) + b))}' for k in back), flush=True)
