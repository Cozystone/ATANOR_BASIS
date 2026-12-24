"""Rearing many infants side by side in the fast nursery.
   python fast/rear.py RUN        reads fast/runs/RUN.txt: first line  key=value ..  for all (ups every lives care), then one birth a line:  TAG SEED ROOMS [key=value ..]
   keys of a birth: gifts (sum of 1 map of own acts, 2 afterimage, 4 gain), own (1: surprises weighed within the life), G (1: richer lists), U (the open house 1: no idle sounds, 2: sounds may matter there too), fed (.5: in half of all lives, of whatever room, somebody keeps the belly from falling under .2, as the exam does), reachK (.01: in the lived room K a reach costs a hundredth of the belly; touching the empty place and resting are the same event there otherwise), reach (the same in all other rooms), con (.25: the afterimage is taken off the scene on its way to the memory), bare (K: rooms whose lived lives are never fed), focus (U.5: half of all lives there), sharp (1 as before, 2: the weak rooms get still more of the lives), hungerD (2), care (.3), cool (.5: over the last half of the run the step of learning falls to a tenth), frm (a brain file to go on from)
Shares, shelter, hunger and exams are flock.py's rules.  Brains go to out/snap/TAG_ROOMS_SEED_uN.pt in the old names, scores to trial/RUN.log, the whole state to out/fast_RUN.pt (so a run can go on where it stopped: python fast/rear.py RUN go)."""
import sys, os, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
RUN = ARG[0]; LOG = open(f'trial/{RUN}.log', 'a')
def say(*x): s = ' '.join(map(str, x)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def kv(t): return {k: (float(v) if v.replace('.', '', 1).replace('-', '', 1).isdigit() else v) for k, v in (x.split('=') for x in t)}
rows = [x.split('#')[0].split() for x in open(HERE / f'runs/{RUN}.txt').read().splitlines() if x.split('#')[0].strip()]; S = dict(ups=1000, every=120, lives=2048, n=1024); S.update(kv(rows[0])); JOBS = [dict(tag=r[0], seed=int(r[1]), rooms=r[2], **{**dict(gifts=0, own=0, G=0, U=0, fed=0, reachK=0, reach=0, con=0, bare='', lampR=0, focus='', sharp=1, hungerD=2, care=.3, cool=0, gam=.95, frm='', lr=5e-4), **kv(r[3:])}) for r in rows[1:]]
M, n, UPS, EVERY = len(JOBS), int(S['lives']), int(S['ups']), int(S['every']); I_ = lambda v: torch.tensor(v, dtype=torch.int32, device=DEV); FL = {'G': .5, 'K': .52, 'N': .69, 'P': .34, 'R': .52, 'A': .61}; assert all(abs(F.FLOOR.get(k, 0) - v) < 1e-9 for k, v in FL.items() if k != 'A'), F.FLOOR
opts = I_([int(j['gifts']) for j in JOBS]); own = torch.tensor([j['own'] > 0 for j in JOBS], device=DEV); form = I_([[int(j['G']), int(j['U']) | sum(1 << KINDS.index(k) for k in str(j['bare'])) << 8, round(16 * float(j['fed'])) | round(100 * float(j['lampR'])) << 8, round(1000 * float(j['reachK'])) | round(1000 * float(j['reach'])) << 8] for j in JOBS]); CON = torch.tensor([float(j['con']) for j in JOBS], device=DEV); hunger = torch.ones(M, 9, device=DEV); hunger[:, KINDS.index('D')] = torch.tensor([float(j['hungerD']) for j in JOBS], device=DEV); LR = torch.tensor([[float(j['lr'])] for j in JOBS], device=DEV); GM = torch.tensor([float(j['gam']) for j in JOBS], device=DEV); COOL = torch.tensor([[float(j['cool'])] for j in JOBS], device=DEV)
def shares(j):
    z = {k: (1 / (.1 + max(0., min(.4, j['gap'].get(k, 0))))) ** float(j['sharp']) for k in j['rooms']}; f = j['focus']
    if f: z[f[0]] = 0.; z[f[0]] = sum(z.values()) * float(f[1:]) / (1 - float(f[1:]))
    t = sum(z.values()); q = {k: int(n * v / t) for k, v in z.items()}; q[j['rooms'][0]] += n - sum(q.values()); return q
def exam(th, n, seed):
    """every infant in all nine rooms, exam form: {room: (right, wiped, gap, alive, misled right)}, tensors over infants.  Scores of the fast code are for steering only; the record's come from plain.py"""
    ks = KINDS; kinds = rooms([{k: n for k in ks}] * M); w = pack(lean(th, CON)); go = lambda flags, fl, kd=kinds: live(th, kd, seed, HID | GREEDY | flags, floor=fl, packed=w, opts=opts)[6].view(M, -1, n, 8).sum(2); r = lambda e: e[..., 0] / e[..., 1].clamp(min=1)
    fed, wiped, free = go(0, .2), go(WIPE, .2), go(0, 0.); h = rooms([{'H': n}] * M); dumb = torch.maximum(r(go(SILENT, 0., h)), r(go(SWAPPED, 0., h)))[:, 0]; out = {}
    for i, k in enumerate(sorted(ks)): a, b = r(fed)[:, i], r(wiped)[:, i]; out[k] = (a, b, a - b.clamp(min=FL.get(k, 0)), free[:, i, 3] / n, fed[:, i, 4] / fed[:, i, 5].clamp(min=1), free[:, i, 6] / n) if k != 'H' else (r(free)[:, i], dumb, r(free)[:, i] - dumb, free[:, i, 3] / n, fed[:, i, 4] * 0, free[:, i, 6] / n)
    many = 8 * n; kg = rooms([{'G': many}] * M); f8, w8 = (live(th, kg, seed + 7, HID | GREEDY | fl, floor=.2, packed=w, opts=opts)[6].view(M, many, 8).sum(1) for fl in (0, WIPE)); a, b = r(f8), r(w8); out['G'] = (a, b, a - b.clamp(min=FL['G']), out['G'][3], f8[:, 4] / f8[:, 5].clamp(min=1), out['G'][5])      # room G asks only once in three lives, so it is asked with eight times the lives (12-25 01:06)
    return {k: torch.stack(v, 1).cpu() for k, v in out.items()}
def name(j): return f"{j['tag']}_{j['rooms']}_{j['seed']}"
if __name__ == '__main__':
    state = OUT / f'fast_{RUN}.pt' if (OUT := Path('out')) else None; th = torch.cat([load([j['frm']]) if j['frm'] else born([j['seed']]) for j in JOBS]); th = lean(th, -CON * torch.tensor([bool(j['frm']) for j in JOBS], device=DEV)); opt = Adam(th); u0, dice = 0, int(S.get('dice', time.time())); torch.manual_seed(dice); g = torch.Generator(device=DEV).manual_seed(dice)
    for j in JOBS: j.update(gap={}, H=[])
    if 'go' in ARG: q = torch.load(state, weights_only=False, map_location=DEV); th, opt.m, opt.v, opt.t, u0 = q['th'], q['m'], q['v'], q['t'], q['u']; g.set_state(q['g'].cpu()); [j.update(gap=a, H=b) for j, a, b in zip(JOBS, q['gap'], q['H'])]
    say(time.strftime('%Y-%m-%d %H:%M'), 'START' if not u0 else f'GOES ON from {u0}', RUN, 'dice', dice, S, 'FIRM', FIRM); [say('  birth', j['tag'], j['seed'], j['rooms'], {k: j[k] for k in ('gifts', 'own', 'G', 'U', 'fed', 'reachK', 'reach', 'con', 'bare', 'lampR', 'focus', 'sharp', 'hungerD', 'care', 'cool', 'gam', 'lr', 'frm')}) for j in JOBS if not u0]; plan = [shares(j) for j in JOBS]; kinds = rooms(plan); t0 = time.time()
    for u in range(u0 + 1, UPS + 1):
        harm = torch.tensor([min(1., u * n / 1e6 / j['care']) if j['care'] else 1. for j in JOBS], device=DEV); Z = live(th, kinds, (dice * 1000003 + u) & 0x7fffffff, harm=harm, hunger=hunger, opts=opts, form=form, con=CON); learn(th, opt, Z, g, opts=opts, own=own if own.any() else None, gam=GM, con=CON, lr=LR * (1 - .9 * ((u / UPS - 1 + COOL) / COOL.clamp(min=1e-6)).clamp(0, 1) * (COOL > 0))); del Z
        if u % EVERY == 0 or u == UPS:
            X_ = exam(th, int(S['n']), 880000 + u); p = named(lean(th, CON)); clock = time.strftime('%H:%M')
            for m, j in enumerate(JOBS):
                j['gap'] = {k: round(float(X_[k][m, 2]), 3) for k in KINDS}; j['H'].append(dict(u=u, **{k: [round(float(x), 3) for x in X_[k][m]] for k in KINDS})); f = f"out/snap/{name(j)}_u{u}.pt"; torch.save({k: v[m].clone().cpu() for k, v in p.items() if not (k == 'after.weight' and not int(j['gifts']) & AFTER or k == 'gain.weight' and not int(j['gifts']) & GAINS)}, f)
                say(clock, name(j), u, f"{u * n / 1e6:.2f}M", *(f"| {k} {X_[k][m, 0]:.2f} {X_[k][m, 2]:+.2f}{'' if k in j['rooms'] else ' (unlived)'}" for k in KINDS), f"| misled {X_['G'][m, 4]:.2f} | open {sum(j['gap'][k] >= .15 for k in 'ADGHKNPR')}")
            torch.save(dict(th=th, m=opt.m, v=opt.v, t=opt.t, u=u, g=g.get_state(), gap=[j['gap'] for j in JOBS], H=[j['H'] for j in JOBS]), state); Path(f'trial/{RUN}.json').write_text(json.dumps([{k: v for k, v in j.items()} for j in JOBS])); plan = [shares(j) for j in JOBS]; kinds = rooms(plan)
            say(clock, f'-- {RUN} {u}/{UPS}, {(u - u0) / (time.time() - t0) * 60:.0f} updates a minute, mean open {sum(sum(j["gap"][k] >= .15 for k in "ADGHKNPR") for j in JOBS) / M:.1f}')
    say(time.strftime('%H:%M'), 'END', RUN)
