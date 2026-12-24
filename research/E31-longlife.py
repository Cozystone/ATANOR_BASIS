"""How much of a long uncut life stays (12-24 20:10). A being walks through R rooms of BT beats, every room with its own things and sounds; at the end it goes back, STAY beats each, to rooms it left 1, 2, 4, 8, .. rooms ago and to its first home, and to rooms never seen.
python longlife.py ruler WIRE R BT             the untrained memory with the scripted reader (organ28)
python longlife.py cells|wide SEEDS R BT       grown brains (env FROM=wide: brains reared with another organ, given the new one)      env KIND1 KIND2 N SLEEP NIGHT MC/C ..."""
import os, sys; who, seeds, R, BT = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]), int(sys.argv[4]); STAY = int(os.environ.get('STAY', 24)); sys.argv = ['x', seeds[0], 'life'] if who == 'ruler' else ['x', 'none']
import torch, time; t0 = time.time()
if who == 'ruler': O = __import__(os.environ.get('ORG', 'organ28'))
import laws as Lw, infant2 as I, day; from infant2 import DEV
if os.environ.get('KIND1'): day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
back = [b for b in (1, 2, 4, 8, 16, 32, 64) if b < R - 1] + [R - 1]; order = torch.randperm(len(back) + 2, generator=torch.Generator().manual_seed(3)).tolist()
class Long(day.Day):
    def __init__(s, n, g, hid):
        day.R, day.BT = R + 1, BT; super().__init__(n, g, hid); HOW == '2' and st.update(world=s); tail = [R - 1 - b for b in back] + [R, R + 1]; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[tail[k]] for k in order for _ in range(STAY)] + [s.rooms[R + 1]]; s.w = s.plan[0]
HOW = os.environ.get('REMIND', '0')
if HOW != '0':      # a look inside, not a being: on coming back to a room, the loudness its sheets had when it left that room is put back by hand
    cls = O.Memory if who == 'ruler' else __import__('cells').Cells; ask0, st = cls.ask, dict(t=0, kept={}, found=[])
    def ask(s, u):
        if u.shape[1] == 3:
            t = st['t']; st['t'] += 1; q, rest = divmod(t - R * BT, STAY)
            if t < R * BT and t % BT == BT - 1: st['kept'][t // BT] = (s.span.clone(), s.L.clone())
            if HOW == '2' and t >= R * BT and rest == 0 and q < len(order):      # the ceiling: only the sheets that hear just what this room's rule turns on (told by me)
                w = st['world'].rooms[([R - 1 - b for b in back] + [R, R + 1])[order[q]]]; want = torch.zeros(s.B, 6, device=s.pk.device); want[:, 0] = (w.att[:, 0] == Lw.LOOK).float(); want[:, 1] = (w.att[:, 0] == Lw.PLACE).float(); want[:, 2] = (w.when == Lw.BOTH).float(); want[:, 4] = 1.; miss = ((want[:, None] - s.pk).clamp(min=0)).sum(2) * 100 + (s.pk - want[:, None]).clamp(min=0).sum(2); m = miss.min(1, keepdim=True)[0]; s.L = (miss == m).float(); s.L = s.L / s.L.sum(1, keepdim=True); st['found'].append((q, round((m == 0).float().mean().item(), 2)))
            if HOW == '1' and t >= R * BT and rest == 0 and q < len(order) and order[q] < len(back): sp, L = st['kept'][R - 1 - back[order[q]]]; L2 = ((s.span[:, :, None] == sp[:, None]).float() * L[:, None]).sum(2); tot = L2.sum(1, keepdim=True); s.L = torch.where(tot > 1e-3, L2 / tot.clamp(min=1e-9), s.L); st['found'].append((back[order[q]], round(tot.mean().item(), 2)))
        return ask0(s, u)
    cls.ask = ask
T = R * BT + STAY * len(order); I.Base.floor = .2; f2 = lambda x: ' '.join(f'{v:.2f}' for v in x.tolist())
if who == 'ruler':
    ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), T, O.WIRE, sleep=bool(O.SLEEP)); ok = ok[None]
else:
    import importlib; Bd = importlib.import_module({'cells': 'cells', 'ears': 'ears'}.get(who, 'broad')); FROM, n = os.environ.get('FROM', who), int(os.environ.get('N', 16))
    load = lambda s: (lambda q: Bd.adopt({k: v.cpu() for k, v in q.items()}, int(s)) if FROM != who else q)(torch.load(f'out/inffull{FROM}-{FROM}_U_{s}.pt', weights_only=True, map_location=DEV)); sd = [load(s) for s in seeds]; p = {k: torch.stack([q[k].float().to(DEV) for q in sd]) for k in sd[0] if k != 'eye'}
    ok = Bd.live(who, p, [{'x': n}] * len(seeds), torch.Generator(device=DEV).manual_seed(4242), False, beats=T, worlds=Long)[9].mean(2)
m = lambda a, b: ok[:, a:b].mean(1); at = lambda b: R * BT + STAY * order.index((back + ['n1', 'n2']).index(b)); part = [(int(R * a), max(int(R * b), int(R * a) + 1)) for a, b in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, .75), (.75, 1))]
print(f'{who} {",".join(seeds)}{" in brains of " + os.environ["FROM"] if os.environ.get("FROM") else ""} | kind {os.environ.get("KIND1", "all four")} | {R} rooms of {BT} beats | cells {os.environ.get("C", os.environ.get("MC", 128))} span {os.environ.get("SPAN", "own")} {os.environ.get("ORG", "")} call {os.environ.get("CALL", "-")} in {os.environ.get("CALLIN", "-")} | {time.time() - t0:.0f} s')
print('   a new room, first 24 beats: ' + ' | '.join(f'rooms {a + 1}-{b} {f2(torch.stack([m(r * BT, r * BT + 24) for r in range(a, b)]).mean(0))}' for a, b in part)); print('   the same, last quarter:     ' + ' | '.join(f'rooms {a + 1}-{b} {f2(torch.stack([m(r * BT + BT * 3 // 4, r * BT + BT) for r in range(a, b)]).mean(0))}' for a, b in part))
for a, b, z in ((0, 8, 'beats 1-8 '), (8, STAY, f'beats 9-{STAY}')): nv = (m(at('n1') + a, at('n1') + b) + m(at('n2') + a, at('n2') + b)) / 2; print(f'   BACK IN A ROOM, {z}: never seen {f2(nv)} | ' + ' | '.join(f'{k} rooms ago {f2(m(at(k) + a, at(k) + b))}' for k in back), flush=True)
if HOW != '0': print('   put back by hand (1: the old loudness and the share of it still there; 2: the right guess, told by me, and how often such a sheet exists):', sorted(st['found']), flush=True)
