"""The judge of the strict run s1, written 12-30 04:50 (seat na, who owns the line) before any score of it was seen by its writer.  The line: core/next/papers/table/3_line.md, as it stood at 04:12.
   python ../na_check/judge_s1.py test        made-up curves, does every verdict come out where it should
   python ../na_check/judge_s1.py read        (from nursery, on the card, only after the run has ended) the last reading: sheet 610002, 2000 lives a room, empty memory -> na_check/s1_last.pt
   python ../na_check/judge_s1.py judge       z first, then l, then the old rooms, then the verdicts
How I read my own line where it can be read two ways, fixed now:
 1. ONE, does it change: a kind is judged in the eight copies that met it FIRST, after their two days (d64), against the brain at birth on the same lives of sheet 610002.  Mean of the eight >= .10 and seven of eight >= .05, in both kinds.  The old rooms: the sixteen copies that lived both kinds, on the fourth night (d128), sheet 610002: mean loss over rooms and copies <= .03, and at least fourteen copies lose nowhere more than .15.
    'No': both kinds under .05, or the old rooms lose more than that.  Between: 'not known'.  If the brain whose memory is wiped at every look gains more than half as much, only 'it has taken on a habit'.
 2. TWO, is the second faster: from the seven points 1/32 .. 2 days, sheet 610001, 1000 lives.  Pairs are counted over both kinds together (104 of 128), against the twins kind by kind (26 of 32 each).  One step is the first eight's (last - first) / 6; the twins are measured with the same step.
    The head start counts if it is over half of the lead in EITHER kind.  Too short a ruler (three quarters of the rise already at the first point, in either kind) comes before every other verdict.  If the first eight rose by less than .02 in a kind there is nothing to be faster at: 'not known'.
 3. z is read first; if z does not stand, l standing is not a pass."""
import sys, os, json, torch; HOW = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(HERE, '..', 'nursery', 'night', 'strict'); BIRTH = 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; CH = 'yIL892ADGHKNPRJm'; P1, P2 = [1, 2, 4, 8, 16, 32, 64], [65, 66, 68, 72, 80, 96, 128]; f = lambda x: ' '.join('%.3f' % float(v) for v in torch.as_tensor(x).flatten()); s = lambda x: '%+.3f' % float(x)
def arms(line): k = [a.split('/')[0] for a in line.strip().split(';')]; return {n: [i for i, x in enumerate(k) if x == n] for n in ('zl', 'lz', '-z', '-l')}
def judge(X, last, who, say=print):
    """X: {part: {kind: scores of the 24 copies}};  last: birth {room: score}, half / end {room: 24 scores}, wiped birth and wiped half for z and l"""
    out = {}; first, second, twin = {'z': who['zl'], 'l': who['lz']}, {'z': who['lz'], 'l': who['zl']}, {'z': who['-z'], 'l': who['-l']}; assert len(first['z']) == len(first['l']) == 8 and len(twin['z']) == len(twin['l']) == 4
    for k in 'zl': assert float((X[0][k] - X[0][k][0]).abs().max()) < 1e-6, 'the copies are not alike on day 0: broken'
    say('ONE. Does it change?  (last sheet, eight copies that met the kind first, after two days, against birth)'); ok1 = {}; g1 = {}
    for k in 'zl':
        g = last['half'][k][first[k]] - last['birth'][k]; w = last['wiped half'][k][first[k]] - last['wiped birth'][k]; ok1[k] = bool(g.mean() >= .10 and (g >= .05).sum() >= 7); g1[k] = float(g.mean()); habit = bool(ok1[k] and w.mean() > g.mean() / 2); out[f'one {k}'] = dict(gain=g1[k], over05=int((g >= .05).sum()), stands=ok1[k], habit=habit)
        say(f'  {k}: at birth {float(last["birth"][k]):.3f} -> {float(last["half"][k][first[k]].mean()):.3f}, gain {s(g.mean())} (copies {f(g)}), {int((g >= .05).sum())} of 8 by .05 | with memory wiped at every look gain {s(w.mean())} | night sheet {float(X[0][k][0]):.3f} -> {float(X[64][k][first[k]].mean()):.3f} | {"stands" if ok1[k] else "does not stand"}{", but only a habit" if habit else ""}'); e = last['end'][k][second[k]] - last['birth'][k]; say(f'     beside: the eight that met {k} second, after their two days {s(e.mean())}; what the first eight still have of it on the fourth night {s((last["end"][k][first[k]] - last["birth"][k]).mean())}')
    both = who['zl'] + who['lz']; L = torch.stack([last['birth'][c] - last['end'][c][both] for c in CH]); fine = int((L.max(0).values <= .15).sum()); old = bool(L.mean() <= .03 and fine >= 14); w_ = L.max(0); say(f'  old rooms on the fourth night: mean loss {s(L.mean())} (copies {f(L.mean(0))}), copies that lose nowhere more than .15: {fine} of 16, worst of each ' + ' '.join(f'{CH[int(i)]}{-float(v):+.2f}' for v, i in zip(w_.values, w_.indices)) + f' | {"kept" if old else "NOT kept"}')
    v1 = 'YES' if ok1['z'] and ok1['l'] and old else 'NO' if (g1['z'] < .05 and g1['l'] < .05) or not old else 'NOT KNOWN'; v1 = 'ONLY A HABIT' if v1 == 'YES' and (out['one z']['habit'] or out['one l']['habit']) else v1; out['ONE'] = v1; say(f'  ONE: {v1}' + ('' if ok1['z'] else '   (z does not stand, so l is not looked at for a pass)'))
    say('TWO. Is the second kind learnt faster?  (night sheet, seven points)'); lead, step, half, short, none, late, pairs, tw, pt = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for k in 'zl':
        A, B, C = (torch.stack([X[p][k][ix] for p in ps], 1) for ps, ix in ((P1, first[k]), (P2, second[k]), (P2, twin[k]))); z0 = X[0][k][0]; step[k] = float((A[:, -1] - A[:, 0]).mean() / 6); lead[k] = float(B.mean() - A.mean()); rise = float(A[:, -1].mean() - z0); none[k] = rise < .02; short[k] = not none[k] and float(A[:, 0].mean() - z0) >= .75 * rise; late[k] = float((X[64][k][second[k]] - z0).mean()); a, b, c = A.mean(1), B.mean(1), C.mean(1); pairs[k] = int((b[:, None] > a[None]).sum()); tw[k] = float(b.mean() - c.mean()); pt[k] = int((b[:, None] > c[None]).sum())
        say(f'  {k}: first {f(A.mean(0))} | second {f(B.mean(0))} | twins {f(C.mean(0))} | one step {step[k]:+.4f}, lead {lead[k]:+.4f} = {lead[k] / step[k] if abs(step[k]) > 1e-9 else float("nan"):+.2f} steps, pairs {pairs[k]} of 64 | head start before living it {late[k]:+.4f} | against the twins {tw[k]:+.4f}, pairs {pt[k]} of 32' + (' | nothing learnt' if none[k] else '') + (' | ruler too short' if short[k] else ''))
    big = lambda x, k: x[k] >= .5 * step[k] and x[k] >= .01; fast = all(big(lead, k) for k in 'zl') and pairs['z'] + pairs['l'] >= 104; slow = all(lead[k] < .2 * step[k] for k in 'zl')
    v2 = 'NOT KNOWN (nothing learnt to be faster at)' if none['z'] or none['l'] else 'NOT KNOWN (ruler too short)' if short['z'] or short['l'] else 'NO' if slow else 'NOT KNOWN' if not fast else 'IT KNEW A LITTLE BEFORE IT BEGAN' if any(late[k] > lead[k] / 2 for k in 'zl') else 'ONLY AGE' if not all(big(tw, k) and pt[k] >= 26 for k in 'zl') else 'FASTER'
    out.update(TWO=v2, step=step, lead=lead, pairs=pairs, head_start=late, twins=tw, twin_pairs=pt); say(f'  pairs together {pairs["z"] + pairs["l"]} of 128 (line 104)'); say(f'  TWO: {v2}'); return out
if HOW == 'test':
    who = arms(';'.join(['zl/', 'lz/'] * 8 + ['-z/', '-l/'] * 4)); t = [0] + P1 + P2; g = torch.Generator().manual_seed(1)
    def made(tau=.6, rise=.15, quick=1., head=0., age=1., loss=.0, hurt=0, habit=.0, sd=.012, eager=0.):
        X = {}; up = lambda d, r, q=1.: r * (1 - torch.exp(torch.tensor(-d * q / tau))) + (eager if d else 0); own = sd * torch.randn(24, generator=g)
        for p in t:
            X[p] = {}
            for k, base in (('z', .70), ('l', .68)):
                y = torch.full((24,), base); d1, d2 = min(p, 64) / 32, max(p - 64, 0) / 32      # how long the first eight, and the second eight and the twins, have lived this kind
                for ix, q, d in ((who['zl' if k == 'z' else 'lz'], 1., d1), (who['lz' if k == 'z' else 'zl'], quick, d2), (who['-' + k], age, d2)): y[ix] += float(up(d, rise, q))
                if p >= 64: y[who['lz' if k == 'z' else 'zl']] += head
                X[p][k] = y + (own + .004 * torch.randn(24, generator=g) if p else 0)
        b = {k: X[0][k][0] for k in 'zl'}; B = {**b, **{c: torch.tensor(.75) for c in CH}}; end = {**X[128], **{c: .75 - loss - hurt * (torch.arange(24) < 4) * (c == 'K') + .01 * torch.randn(24, generator=g) for c in CH}}; return X, {'birth': B, 'half': X[64], 'end': end, 'wiped birth': {k: torch.tensor(.4) for k in 'zl'}, 'wiped half': {k: .4 + habit * torch.ones(24) for k in 'zl'}}, who
    for nm, want, kw in (('nothing changes', ('NO', 'NOT KNOWN (nothing'), dict(rise=0.)), ('learns, no faster', ('YES', 'NO'), {}), ('learns, twice as fast', ('YES', 'FASTER'), dict(quick=2.5)), ('faster, but so are the twins', ('YES', 'ONLY AGE'), dict(quick=2.5, age=2.5)), ('it knew a little', ('YES', 'IT KNEW'), dict(head=.05)), ('full at the first point', ('YES', 'NOT KNOWN (ruler'), dict(tau=.01)), ('learns, loses the old', ('NO', ''), dict(loss=.05)), ('one old room badly hurt in four copies', ('NO', ''), dict(hurt=.3)), ('a little', ('NOT KNOWN', ''), dict(rise=.08)), ('a habit', ('ONLY A HABIT', ''), dict(habit=.12))):
        r = [judge(*made(**kw), say=lambda *_: None) for _ in range(40)]; good = sum(x['ONE'] == want[0] and x['TWO'].startswith(want[1]) for x in r); print(f'{nm:42s} wanted {want} | {good} of 40 | ' + ' '.join(f'{k}:{sum((x["ONE"], x["TWO"]) == k for x in r)}' for k in sorted({(x['ONE'], x['TWO']) for x in r})))
if HOW == 'judge':
    who = arms(open(f'{S}/s1_frozen.txt', encoding='utf-8').read().split('\n')[1]); X = {p: torch.load(f'{S}/s1/x{p}.pt', map_location='cpu')[1] for p in [0] + P1 + P2}; last = torch.load(f'{HERE}/s1_last.pt', map_location='cpu'); out = judge(X, last, who); json.dump(out, open(f'{HERE}/s1_verdict.json', 'w'), indent=1); print('beside: minds without a mind: z, always the odd one out .69; l, a table of eight cells 1.00.  Four copies reared 5000 pushes on that room alone: z .84, l .97 (12-27).  l was opened once before in another brain (sib1, maker, 03:46), and z and l were in my own table of frozen brains on their first day.')
if HOW == 'read':
    assert 'END s1' in open(f'{S}/s1.txt', encoding='utf-8', errors='ignore').read()[-400:], 'the run has not ended: the reserved sheet stays shut'; assert not os.path.exists(f'{HERE}/s1_last.pt'), 'read once already'
    sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; import torch, anyroom as Y, time; E, J, DEV = Y.E, Y.J, Y.DEV; torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); OP, N, SH, t0 = 1901858568, 2000, 610002, time.time(); who = arms(open(f'{S}/s1_frozen.txt', encoding='utf-8').read().split('\n')[1])
    def flat(z):
        th = torch.zeros(len(z), E.load([BIRTH]).shape[1], device=DEV)
        for m, d in enumerate(z):
            for k, (a, b, _) in E.OFF.items(): th[m, a:b] = d[k].flatten().to(DEV)
        return th
    B, H, D = E.load([BIRTH]), flat(torch.load(f'{S}/s1/d64.pt', map_location='cpu')), flat(torch.load(f'{S}/s1/d128.pt', map_location='cpu')); assert len(H) == len(D) == 24
    def one(th, rooms, wipe=False, only=None):      # every brain by itself, so that all of them live the very same lives; copies not asked stay nan
        out = {k: torch.full((len(th),), float('nan')) for k in rooms}
        for m in only if only is not None else range(len(th)):
            for k, x in Y.lives(E.named(th[m:m + 1]), [(k, N) for k in rooms], OP, SH, True, reset=wipe, floors=(.2,)).items(): out[k][m] = float(x[0][0])
        return out
    BOTH = who['zl'] + who['lz']
    out = {'birth': {k: v[0] for k, v in one(B, 'zl').items()}, 'wiped birth': {k: v[0] for k, v in one(B, 'zl', True).items()}, 'half': one(H, 'zl', only=BOTH), 'wiped half': one(H, 'zl', True, BOTH), 'end': one(D, 'zl')}; print('new kinds read, %.0f s' % (time.time() - t0), flush=True)
    for i in range(0, 16, 4): r = CH[i:i + 4]; out['birth'].update({k: v[0] for k, v in one(B, r).items()}); out['end'].update(one(D, r, only=BOTH)); print('old rooms', r, 'read, %.0f s' % (time.time() - t0), flush=True)
    torch.save(out, f'{HERE}/s1_last.pt'); print('kept in s1_last.pt; now: judge')
