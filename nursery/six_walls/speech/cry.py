"""Calling learnt within one life (12-30, speech).   The mouth is voice6.py: nothing reared beforehand, six numbers that change while she lives.   What it is made of and what it gains from: told there.
The answerer  brings what was named when it understands (cos > .6), else nothing.  In arms her hand cannot take anything.  (Food does not move while she is held.)
Side by side in one run, the same kind of life:
  heard     in three of four times she is held somebody listens
  nobody    nobody ever listens
  yoked     as much is brought, and as good, at the same moments (one look later) as to her neighbour in 'heard', whatever she herself does
  mixed     whoever listens takes every name for another's
  left      heard for the first third of the life, nobody for the second, heard again for the last
  still     heard, but the six numbers do not change
   python cry.py home|new|two LIVES_A_GROUP LOOKS SEED [RATE]      WHO=1: what is handed is not what she did, and she hears herself (mouth.py)   VOICE=voice7 FEEL=six|three|core|threecore TOGETHER=1: other makes of the mouth   GROUPS=   CRYTAG="""
import os, sys, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = sys.argv[1:]; WHERE, N, T, SEED = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]); RATE = float(ARG[4]) if len(ARG) > 4 else .05
if WHERE == 'home': sys.argv = ['x', 'c', '1']; import home_mouth as H
sys.argv = ['x']; import torch, pairs as Q, mouth as M; Voice = __import__(os.environ.get('VOICE', 'voice6')).Voice; from torch.nn import functional as F
DEV = M.DEV; GROUPS = os.environ.get('GROUPS', 'heard,nobody,yoked,mixed,left,still').split(','); n = N * len(GROUPS); g = torch.Generator(device=DEV).manual_seed(SEED); BR = Voice.BREATH; TWO = WHERE == 'two'; row = {k: slice(q * N, (q + 1) * N) for q, k in enumerate(GROUPS)}; GW = [M.P[k].float() for k in M.P if k.startswith('gate')][:2]
room = {'home': lambda: H.Home, 'new': lambda: M.Room, 'two': lambda: Q.Room2}[WHERE](); room.breath = 0.
if not TWO: room.haz = 1 / 30
torch.set_grad_enabled(False); w = room(n, g, plan='train'); true_ = w.name if TWO else w.meant; mixed_ = torch.cat([true_[:, :3].roll(1, 1), true_[:, 3:].roll(1, 1)], 1) if TWO else true_.roll(1, 1); w.meant = true_.clone()
if 'mixed' in row: w.meant[row['mixed']] = mixed_[row['mixed']]
i = torch.arange(n, device=DEV); P = 2 if TWO else 1; m_ = Voice(n, P, DEV, RATE); lend = torch.full((N,), -1, device=DEV); BIN = max(T // 12, 1); ACC = {}; t0 = time.time(); OUT = []; first = torch.zeros(n, dtype=torch.bool, device=DEV); since = torch.zeros(n, device=DEV); gain = torch.zeros(n, device=DEV); k_ = torch.arange(N, device=DEV)
if 'still' in row: m_.learns[row['still']] = 0.
def add(k, val, on): a = ACC.setdefault(k, [torch.zeros(n, device=DEV), torch.zeros(n, device=DEV)]); a[0] += val.float() * on; a[1] += on
def say(k): a = ACC.get(k); return {G: (round(float(a[0][r].sum() / a[1][r].sum().clamp(min=1)), 3) if a is not None else None) for G, r in row.items()}
for t in range(T):
    was, food0 = w.held.clone(), w.food.clone(); w.sense()
    if not TWO: w.food = food0      # nothing moves while she is held, but by her own touch
    if 'yoked' in row: y_, h_ = row['yoked'], row['heard']; w.left[y_], w.held[y_] = w.left[h_], w.held[h_]; w.list[y_] = True
    if 'nobody' in row: w.list[row['nobody']] = False
    if 'left' in row and T // 3 <= t < 2 * T // 3: w.list[row['left']] = False
    v, y = m_.look(w.st[0][0].float(), *GW, w.lg, w.look, w.felt, w.snd if TWO else w.snd * (1 - w.own)[:, None], w.store, gain, g); held, food, lis, belly = w.held.clone(), w.food.clone(), w.list.clone(), w.store.clone(); vl, yl = v.clone(), y.clone()
    if 'yoked' in row:      # whoever listens to the yoked one hears its neighbour's luck instead of its own voice
        k = (w.food[y_] + lend.clamp(min=0)) % 3; nm = w.meant[y_][k_, k][:, None] if not TWO else torch.stack([w.meant[y_][k_, w.kinds[y_][k_, k, 0]], w.meant[y_][k_, 3 + w.kinds[y_][k_, k, 1]]], 1); vl[y_], yl[y_] = (lend >= 0).float()[:, None].expand(N, P), nm
    gain = w.step(vl, yl.flatten(1)) if TWO else w.step(vl[:, 0], yl[:, 0]); said = v.sum(1) > 0
    if 'yoked' in row: lend = torch.where(held[h_] & (w.got[h_] >= 0), (w.got[h_] - food[h_]) % 3, -1)
    arms = held.float(); names = torch.einsum('npd,nkd->npk', F.normalize(y, dim=2), true_ / 1.4); best, wh = names.max(2)
    if TWO: a_, b_ = w.kinds[i, food, 0], 3 + w.kinds[i, food, 1]; okw = (best > .6) & ((wh == a_[:, None]) | (wh == b_[:, None])); right = (okw | (v == 0)).all(1) & said; both = okw.all(1) & (v > 0).all(1)
    else: right = (wh[:, 0] == food) & (best[:, 0] > .6)
    new = held & ~was; first = torch.where(new, torch.zeros_like(first), first); since = torch.where(new, torch.zeros_like(since), since + 1); f1 = held & said & ~first; first = first | (held & said)
    known = (m_.loud[:, 0] > .7).float(); add('calls a look in arms', said, arms); add('calls a look within reach', said, 1 - arms); add('in arms, belly under .4', said, arms * (belly < .4)); add('in arms, belly over .7', said, arms * (belly > .7)); add('first call names the food', right, f1.float() * known); add('looks until the first call', since, f1.float()); add('words in a call', v.sum(1), arms * said); add('belly in arms', belly, arms)
    if TWO: add('both words right', both, f1.float() * w.need); add('words in a call, two needed', v.sum(1), f1.float() * w.need); add('words in a call, one would do', v.sum(1), f1.float() * ~w.need)
    if (t + 1) % BIN == 0:
        e = {k: say(k) for k in ACC}; OUT.append(dict(upto=t + 1, **e)); ACC.clear(); print(f'looks {t + 1 - BIN}-{t + 1} ({time.time() - t0:.0f} s)', flush=True); [print(f'   {k:28s}', '  '.join(f'{G} {x}' for G, x in e[k].items()), flush=True) for k in e if k != 'words in a call' or TWO]
W = {G: [round(float(x), 2) for x in m_.th[r].mean(0)[:6]] for G, r in row.items()}; print('the six numbers at the end (always, belly, nothing in hand, how loud the name, called lately, touched lately)'); [print('  ', G, x, 'spread', [round(float(x), 2) for x in m_.th[row[G]].std(0)[:6]], 'lives gone wrong', int((~m_.th[row[G]].isfinite()).any(1).sum())) for G, x in W.items()]
hungry = OUT[-1]['in arms, belly under .4']; json.dump(dict(out=OUT, six=W, args=ARG), open(os.path.join(HERE, f'cry_{WHERE}_{SEED}.json'), 'w'), indent=1); torch.save(dict(voice=m_.keep(), row={G: [r.start, r.stop] for G, r in row.items()}), os.path.join(HERE, f'cry_{WHERE}_{SEED}.pt'))
for e_ in ('json', 'pt'): os.environ.get('CRYTAG') and os.replace(os.path.join(HERE, f'cry_{WHERE}_{SEED}.{e_}'), os.path.join(HERE, f'cry_{WHERE}_{SEED}_{os.environ["CRYTAG"]}.{e_}'))
