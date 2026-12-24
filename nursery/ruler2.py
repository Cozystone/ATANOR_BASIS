"""ruler2.py = we_ruler.py for organs whose word is called V or word. - the doubting ruler (12-24 21:45). Same life as recall.py (R rooms x 256 beats, then every room again 16 beats, with rooms never seen in between), but it writes down, beat by beat:
  names by the first number (the good/bad label the designer hands over), names by the third number (what was felt), what it does, how often the waking rule fired and how many cells had their word changed by the comeback.
  env OFF    beats by which the first room is longer, so that nights (every 256 beats) no longer fall on the change of rooms
      JIT    1: every room lasts a random 128..384 beats
      WSEED  seed of the worlds (recall.py: 7)   OSEED seed of the order of visits (recall.py: 3)   NEVER rooms never seen (recall.py: 4)
      TURNS  2: the rule of every room keeps turning while the being is in it (1 beat in 16)   KK new|lived|hunger|look
python we_ruler.py WIRE R   env ORG and the organ's own"""
import os, sys, time; wire, R = sys.argv[1], int(sys.argv[2]); BT, STAY = 256, 16; sys.argv = ['x', wire, 'life']; t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d)); OFF, JIT, WSEED, OSEED, NEVER, TURNS, KK = E('OFF', 0), E('JIT', 0), E('WSEED', 7), E('OSEED', 3), E('NEVER', 8), E('TURNS', 0), E('KK', 'new')
import torch; O = __import__(os.environ.get('ORG', 'organ37')); import laws as Lw, infant2 as I, day; from infant2 import DEV
torch.manual_seed(1000 + int(wire))      # ties are broken by the same tosses every time (24 December, 22:55)
if KK == 'lived': day.KIND = day.OLDK
if KK == 'hunger': day.KIND = [dict(when=Lw.HUNGER, att=Lw.LOOK), dict(when=Lw.HUNGER, att=Lw.PLACE)] * 2
if KK == 'look': day.KIND = [dict(when=Lw.NONE, att=Lw.LOOK), dict(when=Lw.LAMP, att=Lw.LOOK), dict(when=Lw.SOUND, att=Lw.LOOK), dict(when=Lw.NONE, att=Lw.LOOK)]
gen = torch.Generator().manual_seed(OSEED); order = torch.randperm(R + NEVER, generator=gen).tolist()
lens = [BT + OFF] + [BT] * (R - 1)
if JIT: lens = (128 + torch.randint(0, 257, (R,), generator=gen)).tolist()
seg = []; a = 0      # (start, room, what, length)
for r in range(R): seg.append((a, r, 'live', lens[r])); a += lens[r]
for x in order: seg.append((a, x, 'old' if x < R else 'never', STAY)); a += STAY
T = a; rec = dict(n0=[], n2=[], n05=[], elim=[], fire=[], back=[], c=[], store=[], slept=[]); st = dict(w=None)
class Long(day.Day):
    def __init__(s, n, g, hid):
        day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); st['w'] = s; s.plan = [s.rooms[x] for (_, x, _, l) in seg for _ in range(l)] + [s.rooms[0]]; s.w = s.plan[0]
        if TURNS:
            for w in s.rooms: w.turn = torch.full_like(w.turn, TURNS)
Mem = O.Pool if getattr(O, 'POOL', 0) else O.Memory; ask0 = Mem.ask; takes_t = 't' in ask0.__code__.co_varnames[:ask0.__code__.co_argcount]
def ask(s, u, t=None):
    if u.shape[1] != 3 or t is None: return ask0(s, u, t) if takes_t else ask0(s, u)
    V_ = 'V' if hasattr(s, 'V') else 'word'; V0, W0 = getattr(s, V_).clone(), (s.W.clone() if hasattr(s, 'W') else None); q = ask0(s, u, t); good = st['w'].w.v.argmax(1); tie = 1e-6 * torch.rand(q[..., 0].shape)
    rec['n0'].append(((q[..., 0] + tie).argmax(1) == good).float()); rec['n2'].append(((q[..., 2] + tie).argmax(1) == good).float()); v_, w_ = (q[..., 0] + tie).max(1); rec['n05'].append(((q[..., 0] + .05 * torch.rand(q[..., 0].shape)).argmax(1) == good).float()); rec['elim'].append(((w_ == good) & (v_ <= .02)).float()); rec['fire'].append(s.back.float() if hasattr(s, 'back') else torch.zeros(s.B))
    rec['back'].append(((getattr(s, V_) - V0).abs().amax(-1) > .1).float().flatten(1).sum(1)); rec['c'].append((st['w'].w.c == 1).float()); rec['store'].append(st['w'].store.clone())
    if W0 is not None and s.sim.dim() == 4: sm, bc = s.sim.max(2); rec['slept'].append(((sm >= O.TH).float() * (t - W0.gather(2, bc) > getattr(O, 'REST', 64.))).mean((1, 2)))
    return q
Mem.ask = ask; I.Base.floor = .2; ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(WSEED), False), T, O.WIRE, sleep=bool(O.SLEEP)); X = {k: torch.stack(v) for k, v in rec.items() if v}; X['ok'] = ok[:, None].expand(-1, O.n) if ok.dim() == 1 else ok
def m(k, what, a, b, skip=0): v = [X[k][s + a:s + b].mean().item() for i, (s, x, w, l) in enumerate(seg) if w == what and i >= skip]; return sum(v) / max(1, len(v))
tag = ' '.join(f'{k}={v}' for k, v in os.environ.items() if k in ('ORG', 'WAKE', 'REST', 'REV', 'TR', 'DAWN', 'NIGHT', 'NOISE', 'POOL', 'SPLIT', 'OFF', 'JIT', 'WSEED', 'OSEED', 'NEVER', 'TURNS', 'KK', 'NOV', 'SPAN', 'C', 'BG'))
print(f'{tag} wire {wire} R {R} N {O.n} | {time.time() - t0:.0f} s')
print(f"  OLD   names beat 1 {m('n0', 'old', 0, 1):.3f} | 2-8 {m('n0', 'old', 1, 8):.3f} | 1-8 {m('n0', 'old', 0, 8):.3f} | by feeling: beat 1 {m('n2', 'old', 0, 1):.3f}, 1-8 {m('n2', 'old', 0, 8):.3f} | does 1-8 {m('ok', 'old', 0, 8):.3f} 1-16 {m('ok', 'old', 0, 16):.3f} | fired beat 1 {m('fire', 'old', 0, 1):.2f}, a beat in 2-16 {m('fire', 'old', 1, 16):.3f} | words brought back at beat 1 {m('back', 'old', 0, 1):.0f}, a beat in 2-16 {m('back', 'old', 1, 16):.1f}" + (f" | slept share beat 1 {m('slept', 'old', 0, 1):.2f}" if 'slept' in X else ''))
print(f"  NEVER names beat 1 {m('n0', 'never', 0, 1):.3f} | 2-8 {m('n0', 'never', 1, 8):.3f} | 1-8 {m('n0', 'never', 0, 8):.3f} | by feeling: beat 1 {m('n2', 'never', 0, 1):.3f}, 1-8 {m('n2', 'never', 0, 8):.3f} | does 1-8 {m('ok', 'never', 0, 8):.3f} 1-16 {m('ok', 'never', 0, 16):.3f} | fired beat 1 {m('fire', 'never', 0, 1):.2f}, a beat in 2-16 {m('fire', 'never', 1, 16):.3f} | curve " + ' '.join(f"{m('n0', 'never', b, b + 1):.2f}" for b in range(8)) + (f" | slept share beat 1 {m('slept', 'never', 0, 1):.2f}" if 'slept' in X else ''))
print(f"  names again: with a noise floor of .05 OLD beat 1 {m('n05', 'old', 0, 1):.3f} 1-8 {m('n05', 'old', 0, 8):.3f} | right only by elimination (nothing good is said of it) OLD beat 1 {m('elim', 'old', 0, 1):.3f} 1-8 {m('elim', 'old', 0, 8):.3f}, NEVER 1-8 {m('elim', 'never', 0, 8):.3f}")
print(f"  LIVE  a new room: names beat 1 {m('n0', 'live', 0, 1, 1):.3f} 1-8 {m('n0', 'live', 0, 8, 1):.3f} | does first 24 {m('ok', 'live', 0, 24, 1):.3f} | last 64 {sum(X['ok'][s + l - 64:s + l].mean().item() for s, x, w, l in seg if w == 'live') / R:.3f} | fired beat 1 {m('fire', 'live', 0, 1, 1):.2f}, a beat in 2-128 {m('fire', 'live', 1, 128):.4f} | words brought back at beat 1 {m('back', 'live', 0, 1, 1):.0f}, a beat in 2-128 {m('back', 'live', 1, 128):.2f}" + (f" | slept share beat 1 {m('slept', 'live', 0, 1, 1):.2f}" if 'slept' in X else ''))
if OFF or JIT or TURNS or R * BT > 256:      # what a night in the middle of a room does: 16 beats before it and the 1st, 2-8, 9-24 after it
    inn = [t for t in range(O.NIGHT, seg[R - 1][0] + seg[R - 1][3], O.NIGHT) if any(w == 'live' and s + 32 <= t <= s + l - 24 for s, x, w, l in seg)]
    if inn: f = lambda k, a, b: sum(X[k][t + a:t + b].mean().item() for t in inn) / len(inn); print(f"  NIGHTS INSIDE A ROOM ({len(inn)}): names 16 before {f('n0', -16, 0):.3f} | beat 1 after {f('n0', 0, 1):.3f} | 2-8 {f('n0', 1, 8):.3f} | 9-24 {f('n0', 8, 24):.3f} || does 16 before {f('ok', -16, 0):.3f} | beat 1 {f('ok', 0, 1):.3f} | 2-8 {f('ok', 1, 8):.3f} | 9-24 {f('ok', 8, 24):.3f} | fired beat 1 {f('fire', 0, 1):.2f} | words brought back beat 1 {f('back', 0, 1):.0f}, a beat in 2-24 {f('back', 1, 24):.1f}")
liv = [t for s, x, w, l in seg if w == 'live' for t in range(s + 24, s + l)]; print(f"  state 1 holds in {X['c'][liv].mean().item():.3f} of beats (after beat 24 of a room) | store below .5 in {(X['store'][liv] < .5).float().mean().item():.3f}, store at .9 or more in {(X['store'][liv] >= .9).float().mean().item():.3f}", flush=True)
torch.save(dict(X={k: v.half() if k not in ('store',) else v for k, v in X.items()}, seg=seg, tag=tag), f"tmp/f2/ruler_{os.environ.get('OUTN', 'x')}.pt")
