"""The three pieces every kind of room is made of, measured, not read off its name (12-30 07:30, seat na; the lead's word of 07:02).  Written BEFORE the draw for every kind there is; the judge looks up the two drawn ones only after it has judged.
   CPU=1 .. python ../na_check/pieces.py [LIVES]      (from nursery)  -> na_check/pieces.json
   by      what sets the value of a thing: the smallest set of clues from which a table (past looks where all of them were the same) knows it as well as from any other set, within .02
   turns   does what was true early in a life stop being true: is a table that forgets (.85 a look) better by more than .03 than one that keeps all
   hand    straight | crossed: in how many of the lives a wish for a thing lands on another thing ; turned: in how many the crossing changes during the life"""
import sys, os, math, time, json; N = int(sys.argv[1]) if len(sys.argv) > 1 else 48; ONLY = sys.argv[2] if len(sys.argv) > 2 else None; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check', 'night/live', 'night/strict']; sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO, three_clues; torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get('TH', 3))); DEV, A = I.DEV, I.A; NAMES = ('shape', 'colour', 'whole look', 'place', 'lamp', 'sound', 'sound before', 'how unlike the others'); LIVED = 'yIL892ADGHKNPRJm'; CLUE = dict(zip((RL.S, RL.C, RL.P, RL.L_, RL.N_, RL.B_), ('shape', 'colour', 'place', 'lamp', 'sound', 'sound before'))); THREE = {**three_clues.PRACTICE3, **three_clues.CLOSED3, **three_clues.SOFT3, **three_clues.SHUT3}; fl = lambda a, n: a.float() if torch.is_tensor(a) else torch.zeros(n, device=DEV)
def pieces(k, n):
    g = torch.Generator(device=DEV).manual_seed(77001 + ord(k)); w = I.WORLDS[k](n, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, n; F, val, B, P_, WI = [], [], [], [], []; prev = torch.zeros(n, 8, device=DEV)
    for t in range(64):
        w.sense(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8, device=DEV); lamp = fl(w.lamp, n); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((n,), 3, device=DEV); v = w.v.float().clone() if torch.is_tensor(getattr(w, 'v', None)) and w.v.shape == (n, 3) else torch.nn.functional.one_hot(best.clamp(max=3), 4)[:, :3].float(); u = look / look.norm(dim=-1, keepdim=True).clamp(min=1e-6); rel = (torch.bmm(u, u.mT).sum(2) - 1)[..., None]; WI.append((w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(n, A)).clone())
        F.append((look, prev[:, None].expand(n, 3, 8), snd[:, None].expand(n, 3, 8), lamp[:, None, None].expand(n, 3, 1), torch.eye(3, device=DEV).expand(n, 3, 3), rel)); val.append(v); B.append(best); *_, pr, _ = w.step(best.clamp(max=3)); P_.append(pr.float()); prev = snd
    L, E, S, H, W, Rl = (torch.stack(x, 1).flatten(1, 2) for x in zip(*F)); val = torch.stack(val, 1).flatten(1); T = 64; near = lambda x, h: (-(torch.cdist(x, x) ** 2) / h).exp(); K_ = [near(L[..., :4], .05), near(L[..., 4:], .05), near(L, .05), (W @ W.mT), near(H, .05), near(S, .1), near(E, .1), near(Rl, .05)]; tt = torch.arange(T, device=DEV).repeat_interleave(3); past = (tt[:, None] > tt[None]).float(); B, P_ = torch.stack(B, 1), torch.stack(P_, 1); on = P_ * (B < 3).float(); got = {}
    for fade in (1., .85):
        base = past * fade ** (tt[:, None] - tt[None]).clamp(min=0).float()
        for z in range(1, 256):
            if (z & 4 and z & 3) or bin(z).count('1') > 3: continue
            K = base.expand(n, -1, -1)
            for j in range(8):
                if z >> j & 1: K = K * K_[j]
            say = (torch.bmm(K, val[..., None])[..., 0] / (K.sum(2) + 1e-3)).view(n, T, 3); got[z, fade] = float((((say.argmax(2) == B).float()) * on).sum() / on.sum().clamp(min=1))
    top = max(got.values()); keep, lose = max(v for (z, f), v in got.items() if f == 1), max(v for (z, f), v in got.items() if f < 1); size = lambda z: bin(z).count('1') + bin(z & 4).count('1') * .5; z = min((z for (z, f), v in got.items() if v >= top - .02), key=lambda z: (size(z), -max(got[z, 1.], got[z, .85]))); WI = torch.stack(WI, 1); straight = (WI == torch.arange(A, device=DEV)).all(2)
    return dict(by=[NAMES[j] for j in range(8) if z >> j & 1], best=round(top, 2), keeps_all=round(keep, 2), forgets=round(lose, 2), turns=lose > keep + .03, crossed=round(float((~straight).any(1).float().mean()), 2), turned=round(float((WI != WI[:, :1]).any(2).any(1).float().mean()), 2), asked=round(float(on.sum() / n), 0), lived=k in LIVED)
out = {}; t0 = time.time()
for k in (ONLY or [k for k in I.WORLDS if (ord(k) < 0x2000 or k in THREE) and k != '~']):
    try:
        out[k] = pieces(k, N)
        if k in THREE: out[k]['by'] = [CLUE[c] for c in I.WORLDS[k].three]      # here it is known from how the room is made: a table of three clues fills too slowly to be told from a table of two
    except Exception as x: out[k] = dict(broke=f'{type(x).__name__} {str(x)[:80]}', lived=k in LIVED)
    out[k]['is'] = f'{I.WORLDS[k].__module__}.{getattr(I.WORLDS[k], "__qualname__", "?")}'
    if k in LIVED or ONLY: print(k, {a: b for a, b in out[k].items() if a not in ('is', 'lived')}, flush=True)      # childhood aloud, the others only into the file
here = os.path.dirname(os.path.abspath(__file__)); ONLY or json.dump(out, open(f'{here}/pieces.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('kinds', len(out), 'broke', sum('broke' in v for v in out.values()), '%.0f s' % (time.time() - t0))
