"""The eight rooms with NOBODY HOLDING THE BELLY: the belly may reach 0, then the infant is dead, and every beat it would have been asked had it lived counts as a wrong answer.
   python fast3/alone.py N SEED FILE:OPTS [FILE:OPTS ..]          from the nursery folder; OPTS as in fast3/plain_5.py (3 hand map + afterimage, 11 the same with the unsure hand map, 256 a second sheet for what happened, 1024 rest is an episode too)
The net is plain_5's own beat(); the rooms are the original ones (infant2, nursery, rooms4, roomsK, broad); graphics card or processor, whatever torch sees (CUDA_VISIBLE_DEVICES=-1 for the processor).
One line a brain:  room  right / wiped twin / floor  gap  (alive at the end), X where the gap is under .15.   Then one JSON line a brain with everything and standard errors (unit = the life).
What is counted
   A D G H K P R   right answers while alive / all asked beats of the life, whether it lived to see them or not (they do not hang on what the being does)
   N               right answers while alive / beats asked while alive (as the clean judge had it: the questions hang on its meals).  Beside it 'Nall': the same right answers / the questions a flawless being would have been asked in the same life; there the starved are counted wrong
   H               floor = the larger of its own two twins, word silent and word swapped; no table
Floor of the others = the larger of the best memoryless habit found (floors.json beside this file; key FLOORS=told in the environment takes the floors for a being told the exam form's own facts) and the infant's own twin wiped before every beat.
Written by a helper of mine as tmp/g3alone/alone.py for the older wirings (12-25 04:0x), carried over to the wirings with a second sheet 04:40.
Room G asks only .33 times a life: it takes GX (3.5) times as many lives as N says, see LIVES below.   WIPE: share of the lives given to the wiped twin (it is far under the tables, so it needs fewer)."""
import json, math, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; NUR = HERE.parent
os.chdir(NUR); sys.path[:0] = [str(HERE), str(NUR)]
import torch
if os.environ.get('CUDA_VISIBLE_DEVICES') == '-1': torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 5)))
import plain_5 as J
from plain_5 import I, DEV, A, L

LIVES = dict(A=1., D=.5, G=float(os.environ.get('GX', 3.5)), H=.5, K=.75, N=.5, P=.5, R=.5)      # lives of a room in units of N; with N = 8000 the standard error of every gap is under .006
WIPE = float(os.environ.get('WIPE', .5))
ROOMS = os.environ.get('ROOMS', 'ADGHKNPR')
TAUS = {q: sum(1 for t in range(24, L) if t % (q + 1) in (0, q)) for q in (5, 8, 11, 14, 17)}      # room N: how often a flawless being is asked: it eats at beat 0 (ripe at birth), then every q + 1 beats


@torch.no_grad()
def sit(p, room, n, seed, opts, wipe=False, say='true'):
    """M infants, n lives each, one room, exam form, floor 0.  -> right, asked (M x n), alive at the end (M x n), and for N the questions of a flawless being"""
    M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = 0.; I.WH.say = say
    w = I.WORLDS[room](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17, device=DEV); i = torch.arange(N, device=DEV); eye = torch.eye(A, device=DEV)
    hit = torch.zeros(N, device=DEV); ask = torch.zeros(N, device=DEV)
    for _ in range(L):
        w.sense(); st = J.fresh(M, n, opts=opts) if wipe else st; look, al, was = w.look, w.alive.float(), w.alive.clone(); would = w.probe.clone()
        lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a)
        hit += (ok & pr).float(); ask += (would & was if room == 'N' else would).float(); felt = J.felt_of(look, e, a, w.savour if opts & J.TASTE else r, al)
        led = st[3].view(N, A, A); led[i[was], a[was]] = eye[e[was]]
    I.WH.say = 'true'; flawless = torch.tensor([TAUS[int(q)] for q in w.tau.tolist()], device=DEV).float() if room == 'N' else ask
    return [x.view(M, n).double().cpu() for x in (hit, ask, w.alive.float(), flawless)]


def many(p, room, n, seed, opts, **k):
    """in portions, so that memory holds"""
    M = len(p['where']); most = max(1, (int(os.environ.get('PORTION', 4000 if DEV == 'cpu' else 65536)) // M)); out = []
    for c, a in enumerate(range(0, n, most)): out.append(sit(p, room, min(most, n - a), seed * 1000 + ord(room) * 7 + c * 100003 + 13 * bool(k.get('wipe')), opts, **k))
    return [torch.cat(z, 1) for z in zip(*out)]


def share(h, k):
    q = h.sum(1) / k.sum(1).clamp(min=1); return q, ((h - q[:, None] * k) ** 2).sum(1).sqrt() / k.sum(1).clamp(min=1)


def floors():
    f = HERE / 'floors.json'
    if not f.exists(): return {}
    d = json.loads(f.read_text(encoding='utf8')); return d[os.environ.get('FLOORS', 'floor')]


def score(files, n, seed, opts, rooms=ROOMS):
    """-> one dict a file: room -> right, se, alive, wiped, wiped_se, lives (H: silent, swapped)"""
    p = J.load(files); out = [dict() for _ in files]
    for k in rooms:
        m = max(200, int(round(n * LIVES[k]))); h, q, al, fl = many(p, k, m, seed, opts); r, se = share(h, q)
        if k == 'H': twins = [(w,) + tuple(share(*many(p, k, m, seed, opts, say=w)[:2])) for w in ('silent', 'swapped')]
        else: hw, qw, alw, flw = many(p, k, max(200, int(m * WIPE)), seed, opts, wipe=True); rw, sw = share(hw, qw)
        for b in range(len(files)):
            d = dict(right=float(r[b]), se=float(se[b]), alive=float(al[b].mean()), lives=m, asked=float(q[b].mean()))
            if k == 'H':
                for w, x, s in twins: d[w], d[w + '_se'] = float(x[b]), float(s[b])
                t = max(twins, key=lambda z: float(z[1][b])); d['wiped'], d['wiped_se'] = float(t[1][b]), float(t[2][b])
            else: d['wiped'], d['wiped_se'], d['wiped_alive'] = float(rw[b]), float(sw[b]), float(alw[b].mean())
            out[b][k] = d
            if k == 'N':
                x, s = share(h, fl); y, z = share(hw, flw); out[b]['Nall'] = dict(right=float(x[b]), se=float(s[b]), alive=d['alive'], lives=m, asked=float(fl[b].mean()), wiped=float(y[b]), wiped_se=float(z[b]))
    return out


def judge(o, F):
    for k, d in o.items():
        f = F.get(k, 0.) if k != 'H' else 0.; own = d['wiped'] > f; d['floor'] = d['wiped'] if own else f; d['floor_from'] = ('its own silent or swapped twin' if k == 'H' else 'its own wiped twin') if own else 'table'
        d['gap'] = d['right'] - d['floor']; d['gap_se'] = math.hypot(d['se'], d['wiped_se']) if own else d['se']
    return o


def line(name, o): return name + ' | ' + ' | '.join(f"{k} {d['right']:.3f}/{d['wiped']:.2f}/{d['floor']:.3f} {d['gap']:+.3f}{'' if d['gap'] >= .15 else ' X'} (alive {d['alive']:.2f})" for k, d in o.items())


if __name__ == '__main__':
    n, seed, files = int(sys.argv[1]), int(sys.argv[2]), [x.rsplit(':', 1) for x in sys.argv[3:]]; F = floors(); t0 = time.time(); side = int(os.environ.get('SIDE', 1 if DEV == 'cpu' else 4))
    for opts, fs in [(int(o), [f for f, q in files if q == o][i:i + side]) for o in dict.fromkeys(q for _, q in files) for i in range(0, sum(q == o for _, q in files), side)]:
        for f, o in zip(fs, score(fs, n, seed, opts)):
            o = judge(o, F); name = os.path.basename(f)[:-3]; print(line(name, o), flush=True)
            print('JSON ' + json.dumps(dict(file=name, n=n, seed=seed, opts=opts, floors=os.environ.get('FLOORS', 'floor'), sec=round(time.time() - t0), rooms={k: {a: round(b, 5) if isinstance(b, float) else b for a, b in d.items()} for k, d in o.items()})), flush=True)
